#ifndef EXPERIMENTAL_LIGHTWAM_GROUPS_DIT_BLOCK_H
#define EXPERIMENTAL_LIGHTWAM_GROUPS_DIT_BLOCK_H

#include "vai/nodes/attention.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/rms-norm.h"
#include "vai/nodes/rope.h"

namespace model::experimental::lightwam::group {


struct DitConfig
{
    uint32_t embedDim;   // D
    uint32_t numHeads;   // H
    uint32_t headDim;    // Dh, D = H Dh
    uint32_t ffnDim;
    float eps;           // the LayerNorms' and the q / k RMSNorms'
    vai::RopeConfig rope;
};


/////////////////////////////////////////////////////////////////////////////////////////
// SelfAttention - Wan's self-attention over the latent's tokens, with 3D RoPE
// Input: in0      [T, D]   the normalized tokens
//        shift    [T, D]   the residual stream
// Output: out0    [T, D] = o(attention) + shift
//
// q and k each take an RMSNorm over all D values ahead of the head split, as Wan
// does. RoPE runs on Grid2D: the converter put Wan's h and w pairs in its row and
// column slots and its frame pairs at frequency 0, and the loader writes Wan's angles
// into both freqs slots. attn turns Q itself; K is turned head-major by ropeK. Every
// token sees every token (one frame: Wan's first-frame-causal mask is all true).
/////////////////////////////////////////////////////////////////////////////////////////
struct SelfAttention : public vai::NodeGroup
{
    vai::node::Identity input;          // fans in0 out to q, k, v
    vai::node::Linear q, k, v;          // [T, D] -> [T, D]
    vai::node::RmsNorm normQ, normK;    //        in place
    vai::node::Reshape headsQ;          //        -> [T, H, Dh]
    vai::node::Reshape headsK, headsV;  //        -> [T, H, Dh]
    vai::node::Permute majorK, majorV;  //        -> [H, T, Dh]
    vai::node::Rope ropeK;
    vai::node::Attention attn;          //        -> [T, H, Dh]
    vai::node::Reshape merge;           //        -> [T, D]
    vai::node::Linear o;                //        -> [T, D], gate_msa folded in

    SelfAttention(const DitConfig& c)
    : q({ .inDim = c.embedDim, .outDim = c.embedDim })
    , k({ .inDim = c.embedDim, .outDim = c.embedDim })
    , v({ .inDim = c.embedDim, .outDim = c.embedDim })
    , normQ({ .eps = c.eps, .inPlace = true })
    , normK({ .eps = c.eps, .inPlace = true })
    , headsQ({ c.numHeads, c.headDim }, 1)
    , headsK({ c.numHeads, c.headDim }, 1)
    , headsV({ c.numHeads, c.headDim }, 1)
    , majorK({ 1, 0, 2 })
    , majorV({ 1, 0, 2 })
    , ropeK({ .cfg = c.rope, .headDim = c.headDim })
    , attn({ .headDim = c.headDim, .numQHeads = c.numHeads, .ropeCfg = c.rope })
    , merge({ int64_t(c.embedDim) }, 2)
    , o({ .inDim = c.embedDim, .outDim = c.embedDim })
    {
        // clang-format off
        input - q - normQ - headsQ                  - "Q"/attn;
        input - k - normK - headsK - majorK - ropeK - "K"/attn;
        input - v         - headsV - majorV         - "V"/attn - merge - o;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("shift", o.slot("shift"));
        defineSlot("out0", o.slot("out0"));
    }

    void setGridWidth(uint32_t width)
    {
        ropeK.setGridWidth(width);
        attn.setGridWidth(width);
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// CrossAttention - the tokens attend to the context (the text and the state token)
// Input: in0      [T, D]   the normalized tokens (norm3's affine folded into q)
//        context  [L, D]
//        shift    [T, D]   the residual stream
// Output: out0    [T, D] = o(attention) + shift
//
// No RoPE and no gate; every context row is a key (the all-ones mask).
/////////////////////////////////////////////////////////////////////////////////////////
struct CrossAttention : public vai::NodeGroup
{
    vai::node::Identity context;        // fans the context out to k, v
    vai::node::Linear q;                // [T, D] -> [T, D]
    vai::node::Linear k, v;             // [L, D] -> [L, D]
    vai::node::RmsNorm normQ, normK;    //        in place
    vai::node::Reshape headsQ;          // -> [T, H, Dh]
    vai::node::Reshape headsK, headsV;  // -> [L, H, Dh], token-major
    vai::node::Attention attn;          // -> [T, H, Dh]
    vai::node::Reshape merge;           // -> [T, D]
    vai::node::Linear o;                // -> [T, D]

    CrossAttention(const DitConfig& c)
    : q({ .inDim = c.embedDim, .outDim = c.embedDim })
    , k({ .inDim = c.embedDim, .outDim = c.embedDim })
    , v({ .inDim = c.embedDim, .outDim = c.embedDim })
    , normQ({ .eps = c.eps, .inPlace = true })
    , normK({ .eps = c.eps, .inPlace = true })
    , headsQ({ c.numHeads, c.headDim }, 1)
    , headsK({ c.numHeads, c.headDim }, 1)
    , headsV({ c.numHeads, c.headDim }, 1)
    , attn({ .headDim = c.headDim, .numQHeads = c.numHeads, .kvHeadFirst = false })
    , merge({ int64_t(c.embedDim) }, 2)
    , o({ .inDim = c.embedDim, .outDim = c.embedDim })
    {
        // clang-format off
                  q - normQ - headsQ - "Q"/attn;
        context - k - normK - headsK - "K"/attn;
        context - v         - headsV - "V"/attn - merge - o;
        // clang-format on

        defineSlot("in0", q.slot("in0"));
        defineSlot("context", context.slot("in0"));
        defineSlot("shift", o.slot("shift"));
        defineSlot("out0", o.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// DitBlock - one Wan2.1 block at timestep 0, its AdaLN folded into the Linears
// Input: in0     [T, D]
//        context [L, D]
// Output: out0   [T, D]
//
// x1  = x  + gate_msa * SA(LN1(x) (1 + scale_msa) + shift_msa)
// x2  = x1 + CA(LN3(x1), context)
// out = x2 + gate_mlp * FFN(LN2(x2) (1 + scale_mlp) + shift_mlp)
//
// The timestep is always 0, so the converter folded every (shift, scale, gate) and
// norm3's affine into the Linears; the three LayerNorms here are plain (scale 1, no
// shift), and each residual add rides the "shift" of the Linear that closes its branch.
/////////////////////////////////////////////////////////////////////////////////////////
struct DitBlock : public vai::NodeGroup
{
    vai::node::Identity input;   // fans in0 out to norm1 and the residual
    vai::node::LayerNorm norm1;
    SelfAttention selfAttn;
    vai::node::LayerNorm norm3;
    CrossAttention crossAttn;
    vai::node::LayerNorm norm2;
    vai::node::Linear ffn0;   // [T, D] -> [T, ffnDim], gelu_tanh
    vai::node::Linear ffn2;   //        -> [T, D], gate_mlp folded in, + x2

    DitBlock(const DitConfig& c)
    : norm1({ .eps = c.eps })
    , selfAttn(c)
    , norm3({ .eps = c.eps })
    , crossAttn(c)
    , norm2({ .eps = c.eps })
    , ffn0({ .inDim = c.embedDim, .outDim = c.ffnDim, .actType = vai::ActType::GeluTanh })
    , ffn2({ .inDim = c.ffnDim, .outDim = c.embedDim })
    {
        // clang-format off
        input - norm1 - selfAttn;
        input - "shift"/selfAttn;
        selfAttn - norm3 - crossAttn;
        selfAttn - "shift"/crossAttn;
        crossAttn - norm2 - ffn0 - ffn2;
        crossAttn - "shift"/ffn2;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("context", crossAttn.slot("context"));
        defineSlot("out0", ffn2.slot("out0"));
    }

    void setGridWidth(uint32_t width) { selfAttn.setGridWidth(width); }
};


}   // namespace model::experimental::lightwam::group

#endif   // EXPERIMENTAL_LIGHTWAM_GROUPS_DIT_BLOCK_H
