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
    }
};


}   // namespace model::experimental::lightwam

#endif   // EXPERIMENTAL_LIGHTWAM_POLICY_NET_H
