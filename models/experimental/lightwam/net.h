/*=============================================================================
  Written by   hrchung
  Model        Light-WAM (a world action model: Wan2.1-T2V-1.3B with LoRA and
               adapters, and a state-fusion action head) — LIBERO checkpoints
=============================================================================*/

#ifndef EXPERIMENTAL_LIGHTWAM_NET_H
#define EXPERIMENTAL_LIGHTWAM_NET_H

#include "groups/action-head.h"
#include "groups/adapter.h"
#include "groups/context-encoder.h"
#include "groups/dit-block.h"
#include "groups/patch-embed.h"
#include "groups/vae-encoder.h"
#include <array>
#include <string>
#include <vector>


namespace model::experimental::lightwam {


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - Light-WAM on Wan2.1-T2V-1.3B
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;            // the backbone and head's folder under data/ckpts/lightwam/l1ziang/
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
// Net - one observation to a normalized action chunk
// Input: inImage   [1, 3, imageHeight, imageWidth]   the two cameras side by side, in [-1, 1]
//        inContext [textLen, textDim]                the prompt's umT5 tokens, zero-padded
//        inState   [1, stateDim]                     the normalized proprio
// Output: outActions [1, actionHorizon, actionDim]   normalized, ahead of the denormalization
//
// The image preprocessing, the text encoder, the state normalization and the action
// denormalization run outside the net. The VAE encodes the image to its latent, the
// DiT's blocks 0-24 read it as 2 x 2 patches with the context in every cross-attention,
// an adapter follows blocks 8, 16 and 24, and the action head reads the three adapters.
/////////////////////////////////////////////////////////////////////////////////////////
struct Net : public vai::NeuralNet
{
    const ModelConfig modelCfg;

    group::VaeEncoder vae;
    group::ContextEncoder context;
    group::PatchEmbed patchEmbed;
    std::vector<group::DitBlock> blocks;
    std::vector<group::Adapter> adapters;   // after modelCfg.adapterAfter's blocks, in order
    group::ActionHead head;

    static group::DitConfig ditConfig(const ModelConfig& m)
    {
        return {
            .embedDim = m.embedDim,
            .numHeads = m.numHeads,
            .headDim = m.headDim,
            .ffnDim = m.ffnDim,
            .eps = m.ditEps,
            .rope = { .posType = vai::RopePosType::Grid2D, .base = m.ropeTheta, .tileSize = 1 },
        };
    }

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg)
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , vae({
          .baseDim = modelCfg.vaeDim,
          .latentDim = modelCfg.latentDim,
          .latentHeight = modelCfg.latentHeight(),
          .latentWidth = modelCfg.latentWidth(),
      })
    , context({ .stateDim = modelCfg.stateDim, .textDim = modelCfg.textDim, .embedDim = modelCfg.embedDim })
    , patchEmbed({
          .channels = modelCfg.latentDim,
          .height = modelCfg.latentHeight(),
          .width = modelCfg.latentWidth(),
          .embedDim = modelCfg.embedDim,
      })
    , head({
          .embedDim = modelCfg.embedDim,
          .numTokens = modelCfg.numTokens(),
          .numQueries = modelCfg.poolQueries,
          .poolHeads = modelCfg.poolHeads,
          .layerDim = modelCfg.layerDim,
          .trunkDim = modelCfg.trunkDim,
          .numLayers = uint32_t(modelCfg.adapterAfter.size()),
          .horizon = modelCfg.actionHorizon,
          .actionDim = modelCfg.actionDim,
      })
    {
        // Built in place: a node's slots point back at it, so the vectors never grow past these.
        blocks.reserve(modelCfg.numBlocks);
        for (uint32_t i = 0; i < modelCfg.numBlocks; ++i)
            blocks.emplace_back(ditConfig(modelCfg));
        adapters.reserve(modelCfg.adapterAfter.size());
        for (size_t j = 0; j < modelCfg.adapterAfter.size(); ++j)
            adapters.emplace_back(group::Adapter::Config{
                .embedDim = modelCfg.embedDim, .adapterDim = modelCfg.adapterDim, .eps = modelCfg.ditEps });

        // clang-format off
        input("inContext") - "text"/context;
        input("inState")   - "state"/context;
        input("inImage")   - vae - patchEmbed;
        // clang-format on

        size_t next = 0;                              // the next adapter
        vai::NodeSlot* x = &patchEmbed.slot("out0");  // the tokens the next block takes
        for (uint32_t i = 0; i < modelCfg.numBlocks; ++i)
        {
            *x - blocks[i].slot("in0");
            context - "context"/blocks[i];
            x = &blocks[i].slot("out0");
            if (next < adapters.size() && modelCfg.adapterAfter[next] == i)
            {
                blocks[i] - adapters[next];
                adapters[next] - ("in" + std::to_string(next)) / head;
                x = &adapters[next++].slot("out0");
            }
        }
        head - output("outActions");

        for (auto& block : blocks)
            block.setGridWidth(modelCfg.gridWidth());

        selectDtypes<"base">();
    }

    // One specialization per dtype name, "base" below; selectDtypes<Name>() picks it.
    template <vai::FixedString Name>
    void tuneDtypes(vai::DtypeTuner& tune) = delete;
};


// The constructor picks it: every Linear of the backbone and the head accumulates in fp32,
// as the FP16 preview (tools/verify_converted.py) that set the error budget did. In fp16
// the context alone drifts three times as far from the reference (rel 1.9e-3 against 6.1e-4).
// The VAE's two Linears keep the default.
template <>
inline void Net::tuneDtypes<"base">(vai::DtypeTuner& tune)
{
    auto fp32 = [&tune](vai::node::Linear& lin) { tune(lin.accDtype(), vai::Dtype::Fp32); };
    for (vai::node::Linear* lin : { &context.proprio, &context.embed1, &context.embed2, &patchEmbed.proj })
        fp32(*lin);
    for (auto& b : blocks)
        for (vai::node::Linear* lin : { &b.selfAttn.q, &b.selfAttn.k, &b.selfAttn.v, &b.selfAttn.o, &b.crossAttn.q,
                                        &b.crossAttn.k, &b.crossAttn.v, &b.crossAttn.o, &b.ffn0, &b.ffn2 })
            fp32(*lin);
    for (auto& a : adapters)
    {
        fp32(a.down);
        fp32(a.up);
    }
    for (auto& l : head.layers)
        for (vai::node::Linear* lin : { &l.k, &l.v, &l.merge, &l.o, &l.fc1, &l.fc2 })
            fp32(*lin);
    for (vai::node::Linear* lin : { &head.fusedProj, &head.trunkFc1, &head.trunkFc2, &head.out0 })
        fp32(*lin);
    for (auto& lin : head.out2)
        fp32(lin);
}


}   // namespace model::experimental::lightwam

#endif   // EXPERIMENTAL_LIGHTWAM_NET_H
