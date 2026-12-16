#ifndef EXPERIMENTAL_LIGHTWAM_GROUPS_CONTEXT_ENCODER_H
#define EXPERIMENTAL_LIGHTWAM_GROUPS_CONTEXT_ENCODER_H

#include "vai/nodes/concat.h"
#include "vai/nodes/linear.h"

namespace model::experimental::lightwam::group {


/////////////////////////////////////////////////////////////////////////////////////////
// ContextEncoder - the cross-attention context: the task's text and the robot's state
// Input: text   [L, textDim]     umT5 tokens, zero past the prompt's length
//        state  [1, stateDim]    the min / max normalised proprio
// Output: out0  [L + 1, embedDim]
//
// out0 = W2 gelu_tanh(W1 [text ; P state])
//
// The state rides as one more text token after the padding (LightWAM's
// proprio_encoder), so every block attends to it through the same keys. Every
// one of the L + 1 rows is a key: the model trains and runs with an all-ones mask.
/////////////////////////////////////////////////////////////////////////////////////////
struct ContextEncoder : public vai::NodeGroup
{
    vai::node::Linear proprio;   // [1, stateDim] -> [1, textDim]
    vai::node::Concat tokens;    // text then the state token -> [L + 1, textDim]
    vai::node::Linear embed1;    //                             -> [L + 1, embedDim], gelu_tanh
    vai::node::Linear embed2;    //                             -> [L + 1, embedDim]

    struct Config
    {
        uint32_t stateDim;
        uint32_t textDim;
        uint32_t embedDim;
    };

    ContextEncoder(Config config)
    : proprio({ .inDim = config.stateDim, .outDim = config.textDim })
    , tokens({ .axis = 0, .inputCount = 2 })
    , embed1({ .inDim = config.textDim, .outDim = config.embedDim, .actType = vai::ActType::GeluTanh })
    // TEMP: K in three splits. Unsplit, this shape (129 x 1536 -> 1536) crashes NVIDIA's shader
    // compiler on SM 12.0 since the Linear changes after 4261cb8; remove once vAi fixes it.
    , embed2({ .inDim = config.embedDim, .outDim = config.embedDim, .splitSize = 512 })
    {
        // clang-format off
        proprio - "in1"/tokens;
        tokens - embed1 - embed2;
        // clang-format on

        defineSlot("text", tokens.slot("in0"));
        defineSlot("state", proprio.slot("in0"));
        defineSlot("out0", embed2.slot("out0"));
    }
};


}   // namespace model::experimental::lightwam::group

#endif   // EXPERIMENTAL_LIGHTWAM_GROUPS_CONTEXT_ENCODER_H
