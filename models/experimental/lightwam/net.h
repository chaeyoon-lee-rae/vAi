/*=============================================================================
  Written by   hrchung
  Model        Light-WAM (a world action model: Wan2.1-T2V-1.3B with LoRA and
               adapters, and a state-fusion action head) — LIBERO checkpoints
=============================================================================*/

#ifndef EXPERIMENTAL_LIGHTWAM_NET_H
#define EXPERIMENTAL_LIGHTWAM_NET_H

#include "groups/context-encoder.h"


namespace model::experimental::lightwam {


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - Light-WAM on Wan2.1-T2V-1.3B
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;            // checkpoint folder under data/ckpts/lightwam/l1ziang/
    uint32_t embedDim = 1536;       // the DiT's width
    uint32_t textDim = 4096;        // umT5-XXL's width
    uint32_t textLen = 128;         // umT5 tokens, zero-padded
    uint32_t stateDim = 8;          // eef position, axis-angle, two gripper joints
    uint32_t imageHeight = 224;
    uint32_t imageWidth = 448;
    uint32_t vaeDim = 96;   // the VAE encoder's first width
    uint32_t latentDim = 16;
    uint32_t actionHorizon = 32;
    uint32_t actionDim = 7;

    static constexpr ModelConfig get(const char* variant) { return { .variant = variant }; }

    constexpr uint32_t contextLen() const { return textLen + 1; }   // the state rides as one more token
    constexpr uint32_t latentHeight() const { return imageHeight / 8; }
    constexpr uint32_t latentWidth() const { return imageWidth / 8; }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Net - the observation to an action chunk; built up stage by stage
// Input: inText  [textLen, textDim]   the prompt's umT5 tokens
//        inState [1, stateDim]        the normalised proprio
// Output: outContext [contextLen, embedDim]
/////////////////////////////////////////////////////////////////////////////////////////
struct Net : public vai::NeuralNet
{
    const ModelConfig modelCfg;

    group::ContextEncoder context;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg)
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , context({ .stateDim = modelCfg.stateDim, .textDim = modelCfg.textDim, .embedDim = modelCfg.embedDim })
    {
        // clang-format off
        input("inText")  - "text"/context;
        input("inState") - "state"/context;
        context - output("outContext");
        // clang-format on
    }
};


}   // namespace model::experimental::lightwam

#endif   // EXPERIMENTAL_LIGHTWAM_NET_H
