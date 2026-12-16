/*=============================================================================
  Written by   chaeyoon-lee-rae
  Model        Light-WAM's VAE encoder alone, for the tests against the VAE reference
=============================================================================*/

#ifndef EXPERIMENTAL_LIGHTWAM_VAE_NET_H
#define EXPERIMENTAL_LIGHTWAM_VAE_NET_H

#include "groups/vae-encoder.h"
#include "net.h"


namespace model::experimental::lightwam {


/////////////////////////////////////////////////////////////////////////////////////////
// VaeNet
// Input: inImage    [1, 3, imageHeight, imageWidth]
// Output: outLatent [latentDim, latentHeight, latentWidth]
/////////////////////////////////////////////////////////////////////////////////////////
struct VaeNet : public vai::NeuralNet
{
    const ModelConfig modelCfg;

    group::VaeEncoder encoder;

    VaeNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg)
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , encoder({
          .latentDim = modelCfg.latentDim,
          .latentHeight = modelCfg.latentHeight(),
          .latentWidth = modelCfg.latentWidth(),
      })
    {
        input("inImage") - encoder - output("outLatent");
    }
};


}   // namespace model::experimental::lightwam

#endif   // EXPERIMENTAL_LIGHTWAM_VAE_NET_H
