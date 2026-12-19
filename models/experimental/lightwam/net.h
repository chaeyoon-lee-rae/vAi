/*=============================================================================
  Written by   hrchung
  Model        Light-WAM (a world action model: Wan2.1-T2V-1.3B with LoRA and
               adapters, and a state-fusion action head) — LIBERO checkpoints
=============================================================================*/

#ifndef EXPERIMENTAL_LIGHTWAM_NET_H
#define EXPERIMENTAL_LIGHTWAM_NET_H

#include "groups/context-encoder.h"
#include <array>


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

    // Wan2.1-T2V-1.3B's DiT: blocks 0-24 only, the action reads nothing past the last adapter
    uint32_t numBlocks = 25;
    uint32_t numHeads = 12;
    uint32_t headDim = 128;
    uint32_t ffnDim = 8960;
    float ditEps = 1e-6f;
    float ropeTheta = 10000.0f;   // the loader overwrites the freqs with the converter's layout
    std::array<uint32_t, 3> adapterAfter = { 8, 16, 24 };   // blocks the adapters follow
    uint32_t adapterDim = 256;

    // the state-fusion action head
    uint32_t poolQueries = 16;
    uint32_t poolHeads = 8;
    uint32_t layerDim = 4608;
    uint32_t trunkDim = 6144;

    static constexpr ModelConfig get(const char* variant) { return { .variant = variant }; }

    constexpr uint32_t contextLen() const { return textLen + 1; }   // the state rides as one more token
    constexpr uint32_t latentHeight() const { return imageHeight / 8; }
    constexpr uint32_t latentWidth() const { return imageWidth / 8; }
    constexpr uint32_t gridHeight() const { return latentHeight() / 2; }   // 2 x 2 patches
    constexpr uint32_t gridWidth() const { return latentWidth() / 2; }
    constexpr uint32_t numTokens() const { return gridHeight() * gridWidth(); }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Net - the observation to an action chunk; built up stage by stage
// Input: inContext [textLen, textDim]   the prompt's umT5 tokens
//        inState   [1, stateDim]        the normalised proprio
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
        input("inContext") - "text"/context;
        input("inState")   - "state"/context;
        context - output("outContext");
        // clang-format on

        selectDtypes<"base">();
    }

    // One specialization per dtype name, "base" below; selectDtypes<Name>() picks it.
    template <vai::FixedString Name>
    void tuneDtypes(vai::DtypeTuner& tune) = delete;
};


// The constructor picks it: every Linear accumulates in fp32, as the FP16 preview
// (tools/verify_converted.py) that set the error budget did. In fp16 the context alone
// drifts three times as far from the reference (rel 1.9e-3 against 6.1e-4).
template <>
inline void Net::tuneDtypes<"base">(vai::DtypeTuner& tune)
{
    for (vai::node::Linear* lin : { &context.proprio, &context.embed1, &context.embed2 })
        tune(lin->accDtype(), vai::Dtype::Fp32);
}


}   // namespace model::experimental::lightwam

#endif   // EXPERIMENTAL_LIGHTWAM_NET_H
