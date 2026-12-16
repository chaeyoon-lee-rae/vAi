/*=============================================================================
  Written by   chaeyoon-lee-rae, hrchung
  Model        Light-WAM from the latent to the action chunk, for the tests against
               the backbone and head reference
=============================================================================*/

#ifndef EXPERIMENTAL_LIGHTWAM_POLICY_NET_H
#define EXPERIMENTAL_LIGHTWAM_POLICY_NET_H

#include "groups/adapter.h"
#include "groups/dit-block.h"
#include "groups/patch-embed.h"
#include "net.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/reshape.h"
#include <cstdio>
#include <string>
#include <vector>


namespace model::experimental::lightwam {


/////////////////////////////////////////////////////////////////////////////////////////
// PolicyNet
// Input: inLatent   [latentDim, latentHeight, latentWidth]
//        inContext  [textLen, textDim]
//        inState    [1, stateDim]
// Output: tapContext        [contextLen, embedDim]
//         tapPatch          [numTokens, embedDim]
//         tapBlock00 .. 24  [numTokens, embedDim]   each block's output
//         tapAdapter08 / 16 / 24                    each adapter's output, the next block's input
//         outActions        [1, actionHorizon, actionDim]   a placeholder until the head lands
//
// The context feeds every block's cross-attention. An adapter follows blocks 8, 16
// and 24; the action head reads the three adapters' outputs.
/////////////////////////////////////////////////////////////////////////////////////////
struct PolicyNet : public vai::NeuralNet
{
    const ModelConfig modelCfg;

    group::ContextEncoder context;
    group::PatchEmbed patchEmbed;
    std::vector<group::DitBlock> blocks;
    std::vector<group::Adapter> adapters;   // after modelCfg.adapterAfter's blocks, in order

    vai::node::Reshape flatten;   // placeholder head
    vai::node::Linear head;
    vai::node::Reshape actions;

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

    static std::string twoDigits(const char* prefix, uint32_t i)
    {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%s%02u", prefix, i);
        return buf;
    }

    PolicyNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg)
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , context({ .stateDim = modelCfg.stateDim, .textDim = modelCfg.textDim, .embedDim = modelCfg.embedDim })
    , patchEmbed({
          .channels = modelCfg.latentDim,
          .height = modelCfg.latentHeight(),
          .width = modelCfg.latentWidth(),
          .embedDim = modelCfg.embedDim,
      })
    , flatten({ 1, -1 })
    , head({
          .inDim = modelCfg.latentDim * modelCfg.latentHeight() * modelCfg.latentWidth(),
          .outDim = modelCfg.actionHorizon * modelCfg.actionDim,
      })
    , actions({ 1, int64_t(modelCfg.actionHorizon), int64_t(modelCfg.actionDim) })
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
        context - output("tapContext");

        input("inLatent") - patchEmbed - output("tapPatch");
        // clang-format on

        size_t next = 0;                              // the next adapter
        vai::NodeSlot* x = &patchEmbed.slot("out0");  // the tokens the next block takes
        for (uint32_t i = 0; i < modelCfg.numBlocks; ++i)
        {
            *x - blocks[i].slot("in0");
            context - "context"/blocks[i];
            blocks[i] - output(twoDigits("tapBlock", i));
            x = &blocks[i].slot("out0");
            if (next < adapters.size() && modelCfg.adapterAfter[next] == i)
            {
                blocks[i] - adapters[next];
                adapters[next] - output(twoDigits("tapAdapter", i));
                x = &adapters[next++].slot("out0");
            }
        }

        input("inLatent") - flatten - head - actions - output("outActions");

        for (auto& block : blocks)
            block.setGridWidth(modelCfg.gridWidth());

        selectDtypes<"base">();
    }

    // One specialization per dtype name, "base" below; selectDtypes<Name>() picks it.
    template <vai::FixedString Name>
    void tuneDtypes(vai::DtypeTuner& tune) = delete;
};


// As Net's: every Linear accumulates in fp32. In fp16 the context alone drifts three times
// as far from the reference (rel 1.9e-3 against 6.1e-4).
template <>
inline void PolicyNet::tuneDtypes<"base">(vai::DtypeTuner& tune)
{
    auto fp32 = [&tune](vai::node::Linear& lin) { tune(lin.accDtype(), vai::Dtype::Fp32); };
    for (vai::node::Linear* lin : { &context.proprio, &context.embed1, &context.embed2, &patchEmbed.proj, &head })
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
}


}   // namespace model::experimental::lightwam

#endif   // EXPERIMENTAL_LIGHTWAM_POLICY_NET_H
