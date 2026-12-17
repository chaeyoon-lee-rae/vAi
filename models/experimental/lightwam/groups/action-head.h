#ifndef EXPERIMENTAL_LIGHTWAM_GROUPS_ACTION_HEAD_H
#define EXPERIMENTAL_LIGHTWAM_GROUPS_ACTION_HEAD_H

#include "vai/nodes/attention.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/ele-affine.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include <vector>

namespace model::experimental::lightwam::group {


struct ActionHeadConfig
{
    uint32_t embedDim;      // the backbone's D, 1536
    uint32_t numTokens;     // T, 392
    uint32_t numQueries;    // the pooler's learned queries, 16
    uint32_t poolHeads;     // 8 (head dim D / 8 = 192)
    uint32_t layerDim;      // a compressor's output, 4608
    uint32_t trunkDim;      // 6144
    uint32_t numLayers;     // the adapters the head reads, 3
    uint32_t horizon;       // action steps, 32
    uint32_t actionDim;     // 7
    float eps = 1e-5f;      // every LayerNorm here keeps PyTorch's default
};


/////////////////////////////////////////////////////////////////////////////////////////
// LayerPooler - one adapter's tokens to one feature: learned-query attention pooling,
// then the layer's compressor
// Input: in0   [T, D]   an adapter's output
// Output: out0 [1, layerDim]
//
// pooled = out_norm(o(sum_q merge_q attention(query_q, K, V)))
// out0   = fc2(gelu_tanh(fc1(LN(pooled))))
//
// token_norm's and the compressor norm's affines are folded into k, v and fc1. The
// queries and their projection are constants ([Q, D]); attn takes them as Q, made by
// queryConst as 0 * (Q of the normalized tokens) + query, since no node emits a
// constant. merge (softmax of the merge logits, summing to 1) runs ahead of o, which
// is exact bias and all: a Linear(Q -> 1) over the pooled heads, laid feature-major.
/////////////////////////////////////////////////////////////////////////////////////////
struct LayerPooler : public vai::NodeGroup
{
    vai::node::LayerNorm tokenNorm;   // [T, D]
    vai::node::Linear k, v;           //        -> [T, D]
    vai::node::Reshape headsK, headsV;//        -> [T, h, D / h], token-major
    vai::node::Slice queryRows;       // [T, D] -> [Q, D], any Q rows: only their shape is read
    vai::node::EleAffine queryConst;  //        -> [Q, D] = query (scale 0, shift query)
    vai::node::Reshape headsQ;        //        -> [Q, h, D / h]
    vai::node::Attention attn;        //        -> [Q, h, D / h]
    vai::node::Reshape mergeIn;       //        -> [Q, D]
    vai::node::Permute featureMajor;  //        -> [D, Q]
    vai::node::Linear merge;          //        -> [D, 1], weight softmax(merge logits), no bias
    vai::node::Reshape pooledRow;     //        -> [1, D]
    vai::node::Linear o;              //        -> [1, D]
    vai::node::LayerNorm outNorm;     //        affine kept: a LayerNorm reads it next
    vai::node::LayerNorm compressNorm;
    vai::node::Linear fc1;            //        -> [1, layerDim], gelu_tanh
    vai::node::Linear fc2;            //        -> [1, layerDim]

    LayerPooler(const ActionHeadConfig& c)
    : tokenNorm({ .eps = c.eps })
    , k({ .inDim = c.embedDim, .outDim = c.embedDim })
    , v({ .inDim = c.embedDim, .outDim = c.embedDim })
    , headsK({ c.poolHeads, c.embedDim / c.poolHeads }, 1)
    , headsV({ c.poolHeads, c.embedDim / c.poolHeads }, 1)
    , queryRows({ .axis = 0, .start = 0, .count = c.numQueries })
    , headsQ({ c.poolHeads, c.embedDim / c.poolHeads }, 1)
    , attn({ .headDim = c.embedDim / c.poolHeads, .numQHeads = c.poolHeads, .kvHeadFirst = false })
    , mergeIn({ int64_t(c.embedDim) }, 2)
    , featureMajor({ 1, 0 })
    , merge({ .inDim = c.numQueries, .outDim = 1 })
    , pooledRow({ 1, int64_t(c.embedDim) })
    , o({ .inDim = c.embedDim, .outDim = c.embedDim })
    , outNorm({ .eps = c.eps })
    , compressNorm({ .eps = c.eps })
    , fc1({ .inDim = c.embedDim, .outDim = c.layerDim, .actType = vai::ActType::GeluTanh })
    , fc2({ .inDim = c.layerDim, .outDim = c.layerDim })
    {
        // clang-format off
        tokenNorm - k - headsK                                - "K"/attn;
        tokenNorm - v - headsV                                - "V"/attn;
        tokenNorm - queryRows - queryConst - headsQ           - "Q"/attn;
        attn - mergeIn - featureMajor - merge - pooledRow - o - outNorm - compressNorm - fc1 - fc2;
        // clang-format on

        defineSlot("in0", tokenNorm.slot("in0"));
        defineSlot("pooled", outNorm.slot("out0"));
        defineSlot("out0", fc2.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ActionHead - Light-WAM's state-fusion action expert, from the adapters' tokens
// Input: in0 .. in{numLayers - 1}   [T, D]   the adapters' outputs, in block order
// Output: out0   [1, horizon, actionDim]     normalized actions (Net-side post-processing
//                                            denormalizes them)
//         fused  [1, trunkDim]               fused_proj's output
//         trunk  [1, trunkDim]               the residual MLP's
//
// h     = trunk(fused_proj(LN([layer_0 ; layer_1 ; layer_2])))
// steps = h + step_table                        [horizon, trunkDim], a constant table
// out0  = output.2(gelu_tanh(output.0(LN(steps))))
//
// output.2 runs on slabRows steps at a time. Its gripper row sums 6144 terms that cancel
// to about a twelfth of their magnitude, so fp16 operands leave errors of 1e-3 in it; the
// slab kernel that takes Linears of up to 8 rows reads fp32 operands as fp32, where the
// tile kernels (NVIDIA's coopmat ones) stage them in fp16.
/////////////////////////////////////////////////////////////////////////////////////////
struct ActionHead : public vai::NodeGroup
{
    std::vector<LayerPooler> layers;
    vai::node::Concat features;        // -> [1, numLayers * layerDim]
    vai::node::LayerNorm fusedNorm;
    vai::node::Linear fusedProj;       // -> [1, trunkDim]
    vai::node::Identity trunkIn;       // fans out to the trunk's norm and residual
    vai::node::LayerNorm trunkNorm;
    vai::node::Linear trunkFc1;        // gelu_tanh
    vai::node::Linear trunkFc2;        // + trunkIn
    vai::node::Concat repeat;          // [1, trunkDim] x horizon -> [horizon, trunkDim]
    vai::node::EleAffine addSteps;     // + step_table
    vai::node::LayerNorm outNorm;
    vai::node::Linear out0;            // gelu_tanh
    std::vector<vai::node::Slice> stepRows;   // -> [slabRows, trunkDim] each
    std::vector<vai::node::Linear> out2;      // -> [slabRows, actionDim] each, one weight
    vai::node::Concat steps;           // -> [horizon, actionDim]
    vai::node::Reshape actions;        // -> [1, horizon, actionDim]

    static constexpr uint32_t slabRows = 8;   // Linear's slab kernel takes up to 8 rows

    ActionHead(const ActionHeadConfig& c)
    : features({ .axis = -1, .inputCount = c.numLayers })
    , fusedNorm({ .eps = c.eps })
    , fusedProj({ .inDim = c.numLayers * c.layerDim, .outDim = c.trunkDim })
    , trunkNorm({ .eps = c.eps })
    , trunkFc1({ .inDim = c.trunkDim, .outDim = c.trunkDim, .actType = vai::ActType::GeluTanh })
    , trunkFc2({ .inDim = c.trunkDim, .outDim = c.trunkDim })
    , repeat({ .axis = 0, .inputCount = c.horizon })
    , outNorm({ .eps = c.eps })
    , out0({ .inDim = c.trunkDim, .outDim = c.trunkDim, .actType = vai::ActType::GeluTanh })
    , steps({ .axis = 0, .inputCount = c.horizon / slabRows })
    , actions({ 1, int64_t(c.horizon), int64_t(c.actionDim) })
    {
        layers.reserve(c.numLayers);   // built in place: the slots point back at them
        for (uint32_t l = 0; l < c.numLayers; ++l)
        {
            layers.emplace_back(c);
            layers[l] - ("in" + std::to_string(l)) / features;
        }

        // clang-format off
        features - fusedNorm - fusedProj - trunkIn - trunkNorm - trunkFc1 - trunkFc2;
                                           trunkIn - "shift"/trunkFc2;
        // clang-format on
        for (uint32_t s = 0; s < c.horizon; ++s)
            trunkFc2 - ("in" + std::to_string(s)) / repeat;
        // clang-format off
        repeat - addSteps - outNorm - out0;
        // clang-format on
        VAI_ASSERT(c.horizon % slabRows == 0);
        const uint32_t chunks = c.horizon / slabRows;
        stepRows.reserve(chunks);
        out2.reserve(chunks);
        for (uint32_t i = 0; i < chunks; ++i)
        {
            stepRows.emplace_back(vai::node::Slice::Config{ .axis = 0, .start = int64_t(i) * slabRows, .count = slabRows });
            out2.emplace_back(vai::node::Linear::Config{ .inDim = c.trunkDim, .outDim = c.actionDim });
            out0 - stepRows[i] - out2[i] - ("in" + std::to_string(i)) / steps;
        }
        steps - actions;

        for (uint32_t l = 0; l < c.numLayers; ++l)
            defineSlot("in" + std::to_string(l), layers[l].slot("in0"));
        defineSlot("fused", fusedProj.slot("out0"));
        defineSlot("trunk", trunkFc2.slot("out0"));
        defineSlot("out0", actions.slot("out0"));
    }
};


}   // namespace model::experimental::lightwam::group

#endif   // EXPERIMENTAL_LIGHTWAM_GROUPS_ACTION_HEAD_H
