/*=============================================================================
  Written by   hrchung
  Checkpoint   Each variant reads data/ckpts/lightwam/l1ziang/<ModelConfig::variant>/model.safetensors.
               The Light-WAM authors ship PyTorch checkpoints:
                 download   huggingface.co/l1ziang/lightwam-checkpoints
                              -> <run>/checkpoints/weights/step_*.pt, <run>/config.yaml
                 convert    tools/convert_weights.py --run-dir <run>
                              -> data/ckpts/lightwam/l1ziang/<variant>/model.safetensors
               The converter merges the LoRA, folds AdaLN and the LayerNorm affines
               into the Linears, and lays RoPE out for vAi's Grid2D.
=============================================================================*/

#ifndef EXPERIMENTAL_LIGHTWAM_L1ZIANG_WEIGHTS_H
#define EXPERIMENTAL_LIGHTWAM_L1ZIANG_WEIGHTS_H

#include "net.h"
#include "policy-net.h"
#include "vai/engine/weights.h"
#include <string>
#include <vector>


namespace model::experimental::lightwam::l1ziang {

inline void loadLinear(vai::node::Linear& lin, const vai::Checkpoint& ckpt, const std::string& key, vai::Dtype dtype)
{
    lin["weight"] = vai::Tensor(ckpt[key + ".weight"], dtype);
    lin["bias"] = vai::Tensor(ckpt[key + ".bias"], dtype);
}

inline void loadContext(group::ContextEncoder& context, const vai::Checkpoint& ckpt, vai::Dtype dtype)
{
    loadLinear(context.proprio, ckpt, "context.proprio", dtype);
    loadLinear(context.embed1, ckpt, "context.text_embedding.0", dtype);
    loadLinear(context.embed2, ckpt, "context.text_embedding.2", dtype);
}

inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    loadContext(net.context, ckpt, net.config().wDefaultDtype);
}

// The converter folded every LayerNorm's affine into the Linear after it: scale 1, no shift.
inline void loadPlainNorm(vai::node::LayerNorm& norm, uint32_t dim, vai::Dtype dtype)
{
    norm["scale"] = vai::Tensor({ dim }, dtype).setFloats(std::vector<float>(dim, 1.0f));
}

// RoPE's angles as the converter laid Wan's pairs into Grid2D's slots (frame pairs at 0).
inline void loadDitBlock(
    group::DitBlock& b, const vai::Checkpoint& ckpt, const std::string& key, const vai::Tensor& freqs, uint32_t dim,
    vai::Dtype dtype)
{
    loadPlainNorm(b.norm1, dim, dtype);
    loadPlainNorm(b.norm2, dim, dtype);
    loadPlainNorm(b.norm3, dim, dtype);

    auto& sa = b.selfAttn;
    loadLinear(sa.q, ckpt, key + ".self_attn.q", dtype);
    loadLinear(sa.k, ckpt, key + ".self_attn.k", dtype);
    loadLinear(sa.v, ckpt, key + ".self_attn.v", dtype);
    loadLinear(sa.o, ckpt, key + ".self_attn.o", dtype);
    sa.normQ["scale"] = vai::Tensor(ckpt[key + ".self_attn.norm_q"], dtype);
    sa.normK["scale"] = vai::Tensor(ckpt[key + ".self_attn.norm_k"], dtype);
    sa.ropeK["freqs"] = freqs;
    sa.attn["freqs"] = freqs;

    auto& ca = b.crossAttn;
    loadLinear(ca.q, ckpt, key + ".cross_attn.q", dtype);
    loadLinear(ca.k, ckpt, key + ".cross_attn.k", dtype);
    loadLinear(ca.v, ckpt, key + ".cross_attn.v", dtype);
    loadLinear(ca.o, ckpt, key + ".cross_attn.o", dtype);
    ca.normQ["scale"] = vai::Tensor(ckpt[key + ".cross_attn.norm_q"], dtype);
    ca.normK["scale"] = vai::Tensor(ckpt[key + ".cross_attn.norm_k"], dtype);

    loadLinear(b.ffn0, ckpt, key + ".ffn.0", dtype);
    loadLinear(b.ffn2, ckpt, key + ".ffn.2", dtype);
}

// PolicyNet's stages as far as they are built; the placeholder head gets zeros until the
// action head replaces it.
inline void loadWeights(PolicyNet& net, const vai::Checkpoint& ckpt)
{
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const ModelConfig& m = net.modelCfg;
    loadContext(net.context, ckpt, wDt);

    // Conv3d (1, 2, 2) on one frame: [D, C, 2, 2] is the patch Linear's [D, 4C]
    auto& patch = net.patchEmbed.proj;
    patch["weight"] = vai::Tensor(ckpt["patch_embed.weight"], wDt).reshape({ m.embedDim, m.latentDim * 4 });
    patch["bias"] = vai::Tensor(ckpt["patch_embed.bias"], wDt);

    const vai::Tensor freqs(ckpt["rope.freqs"], vai::Dtype::Fp32);
    for (uint32_t i = 0; i < net.blocks.size(); ++i)
        loadDitBlock(net.blocks[i], ckpt, "blocks." + std::to_string(i), freqs, m.embedDim, wDt);

    for (size_t j = 0; j < net.adapters.size(); ++j)
    {
        auto& a = net.adapters[j];
        const std::string key = "adapters." + std::to_string(m.adapterAfter[j]);
        loadPlainNorm(a.norm, m.embedDim, wDt);
        loadLinear(a.down, ckpt, key + ".down", wDt);
        loadLinear(a.up, ckpt, key + ".up", wDt);
    }

    const uint32_t in = net.head.config_.inDim, out = net.head.config_.outDim;
    net.head["weight"] = vai::Tensor({ out, in }, wDt).setFloats(std::vector<float>(size_t(out) * in, 0.0f));
    net.head["bias"] = vai::Tensor({ out }, wDt).setFloats(std::vector<float>(out, 0.0f));
}

}   // namespace model::experimental::lightwam::l1ziang


// loadWeights<"l1ziang">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"l1ziang", model::experimental::lightwam::Net>(model::experimental::lightwam::Net& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/lightwam/l1ziang/") + net.modelCfg.variant;
    model::experimental::lightwam::l1ziang::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_LIGHTWAM_L1ZIANG_WEIGHTS_H
