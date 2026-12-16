#ifndef EXPERIMENTAL_LIGHTWAM_GROUPS_VAE_ENCODER_H
#define EXPERIMENTAL_LIGHTWAM_GROUPS_VAE_ENCODER_H

#include "vai/nodes/convolution.h"
#include "vai/nodes/reshape.h"

namespace model::experimental::lightwam::group {


/////////////////////////////////////////////////////////////////////////////////////////
// VaeEncoder - a placeholder for Wan2.1's encoder
// Input: in0   [1, 3, H, W]
// Output: out0 [latentDim, H / 8, W / 8]
/////////////////////////////////////////////////////////////////////////////////////////
struct VaeEncoder : public vai::NodeGroup
{
    vai::node::Convolution down0;
    vai::node::Convolution down1;
    vai::node::Convolution down2;
    vai::node::Reshape latent;

    struct Config
    {
        uint32_t latentDim;
        uint32_t latentHeight;
        uint32_t latentWidth;
    };

    VaeEncoder(Config config)
    : down0({ .inChannels = 3, .outChannels = config.latentDim, .kernelSize = 3, .stride = 2 })
    , down1({ .inChannels = config.latentDim, .outChannels = config.latentDim, .kernelSize = 3, .stride = 2 })
    , down2({ .inChannels = config.latentDim, .outChannels = config.latentDim, .kernelSize = 3, .stride = 2 })
    , latent({ int64_t(config.latentDim), int64_t(config.latentHeight), int64_t(config.latentWidth) })
    {
        down0 - down1 - down2 - latent;

        defineSlot("in0", down0.slot("in0"));
        defineSlot("out0", latent.slot("out0"));
    }
};


}   // namespace model::experimental::lightwam::group

#endif   // EXPERIMENTAL_LIGHTWAM_GROUPS_VAE_ENCODER_H
