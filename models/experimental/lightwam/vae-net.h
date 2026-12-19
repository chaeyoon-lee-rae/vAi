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
// Input : inImage   [1, 3, imageHeight, imageWidth] in [-1, 1]
// Output: outLatent [latentDim, latentHeight, latentWidth]
//         tapConvIn, tapDown0 .. 2, tapMiddle - the encoder's values on the way, for the reference check
/////////////////////////////////////////////////////////////////////////////////////////
struct VaeNet : public vai::NeuralNet
{
    const ModelConfig modelCfg;

    group::VaeEncoder encoder;

    VaeNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg)
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , encoder({
          .baseDim = modelCfg.vaeDim,
          .latentDim = modelCfg.latentDim,
          .latentHeight = modelCfg.latentHeight(),
          .latentWidth = modelCfg.latentWidth(),
      })
    {
        const vai::Dtype oDtype = netCfg.oDefaultDtype;   // a tap leaves its node's dtype as it is

        input("inImage") - encoder - output("outLatent", oDtype);
        encoder.convIn - output("tapConvIn", oDtype);
        *encoder.stage0.down - output("tapDown0", oDtype);
        *encoder.stage1.down - output("tapDown1", oDtype);
        *encoder.stage2.down - output("tapDown2", oDtype);
        encoder.middle2 - output("tapMiddle", oDtype);
    }

    // One specialization per profile name, in profile.h; enableProfile<Name>() calls it.
    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;
};


}   // namespace model::experimental::lightwam

#endif   // EXPERIMENTAL_LIGHTWAM_VAE_NET_H
