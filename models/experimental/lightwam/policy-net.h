/*=============================================================================
  Written by   chaeyoon-lee-rae
  Model        Light-WAM from the latent to the action chunk, for the tests against
               the backbone and head reference
=============================================================================*/

#ifndef EXPERIMENTAL_LIGHTWAM_POLICY_NET_H
#define EXPERIMENTAL_LIGHTWAM_POLICY_NET_H

#include "net.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/reshape.h"


namespace model::experimental::lightwam {


/////////////////////////////////////////////////////////////////////////////////////////
// PolicyNet
// Input: inLatent   [latentDim, latentHeight, latentWidth]
//        inContext  [textLen, textDim]
//        inState    [1, stateDim]
// Output: tapContext [contextLen, embedDim]
//         outActions [1, actionHorizon, actionDim]
/////////////////////////////////////////////////////////////////////////////////////////
struct PolicyNet : public vai::NeuralNet
{
    const ModelConfig modelCfg;

    group::ContextEncoder context;
    vai::node::Reshape flatten;
    vai::node::Linear head;
    vai::node::Reshape actions;

    PolicyNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg)
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , context({ .stateDim = modelCfg.stateDim, .textDim = modelCfg.textDim, .embedDim = modelCfg.embedDim })
    , flatten({ 1, -1 })
    , head({
          .inDim = modelCfg.latentDim * modelCfg.latentHeight() * modelCfg.latentWidth(),
          .outDim = modelCfg.actionHorizon * modelCfg.actionDim,
      })
    , actions({ 1, int64_t(modelCfg.actionHorizon), int64_t(modelCfg.actionDim) })
    {
        // clang-format off
        input("inContext") - "text"/context;
        input("inState")   - "state"/context;
        context - output("tapContext");
        input("inLatent") - flatten - head - actions - output("outActions");
        // clang-format on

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
    for (vai::node::Linear* lin : { &context.proprio, &context.embed1, &context.embed2, &head })
        tune(lin->accDtype(), vai::Dtype::Fp32);
}


}   // namespace model::experimental::lightwam

#endif   // EXPERIMENTAL_LIGHTWAM_POLICY_NET_H
