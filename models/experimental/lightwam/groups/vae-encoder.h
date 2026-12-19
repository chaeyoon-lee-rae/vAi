#ifndef EXPERIMENTAL_LIGHTWAM_GROUPS_VAE_ENCODER_H
#define EXPERIMENTAL_LIGHTWAM_GROUPS_VAE_ENCODER_H

#include "../nodes/channel-rms-norm.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/convolution.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/rms-norm.h"
#include <cstdint>
#include <optional>

namespace model::experimental::lightwam::group {


// Keeps a position whose channels are all zero finite, as the floor of 1e-12 on Wan's RMS_norm does.
inline constexpr float vaeNormEps = 1e-12f;


/////////////////////////////////////////////////////////////////////////////////////////
// VaeResidualBlock - Wan's ResidualBlock on one frame
// Input : in0  [..., Ci, H, W]
// Output: out0 [..., Co, H, W] = conv2(norm2(conv1(norm1(in0)))) + shortcut(in0)
//
// The norms are RMS_norm and the SiLU after it. The shortcut is a 1x1 convolution where
// the width changes, else in0 itself.
/////////////////////////////////////////////////////////////////////////////////////////
struct VaeResidualBlock : public vai::NodeGroup
{
    vai::node::Identity input;
    node::ChannelRmsNorm norm1;
    vai::node::Convolution conv1;
    node::ChannelRmsNorm norm2;
    vai::node::Convolution conv2;
    std::optional<vai::node::Convolution> shortcut;

    VaeResidualBlock(uint32_t inChannels, uint32_t outChannels)
    : norm1({ .eps = vaeNormEps, .actType = vai::ActType::Silu })
    , conv1({ .inChannels = inChannels, .outChannels = outChannels, .kernelSize = 3, .stride = 1 })
    , norm2({ .eps = vaeNormEps, .actType = vai::ActType::Silu })
    , conv2({ .inChannels = outChannels, .outChannels = outChannels, .kernelSize = 3, .stride = 1 })
    {
        if (inChannels != outChannels)
        {
            shortcut.emplace(vai::node::Convolution::Config{
                .inChannels = inChannels,
                .outChannels = outChannels,
                .kernelSize = 1,
                .stride = 1,
            });
        }

        // clang-format off
        input - norm1 - conv1 - norm2 - conv2;
        input - shortcut -   "residual"/conv2;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", conv2.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// VaeAttentionBlock - Wan's AttentionBlock: one head over the feature map's positions
// Input : in0  [..., C, H, W], H and W the config's
// Output: out0 [..., C, H, W] = in0 + proj(attention(qkv(rms_norm(in0))))
//
// It runs token-major, [..., H * W, C]: RMS_norm is then RmsNorm on the last axis, and
// the 1x1 convolutions are Linears.
/////////////////////////////////////////////////////////////////////////////////////////
struct VaeAttentionBlock : public vai::NodeGroup
{
    struct Config
    {
        uint32_t channels;
        uint32_t height;
        uint32_t width;
    };

    vai::node::Permute toTokens;       // [..., C, H, W]  -> [..., H, W, C]
    vai::node::Reshape flatten;        //                 -> [..., HW, C]
    vai::node::RmsNorm norm;           // "scale" [C]
    vai::node::Linear projQKV;         //                 -> [..., HW, 3C]
    vai::node::Reshape splitQKV;       //                 -> [..., HW, 3, C]
    vai::node::Attention attn;         //                 -> [..., HW, 1, C]
    vai::node::Reshape mergeOut;       //                 -> [..., HW, C]
    vai::node::Linear projOut;         // + the tokens ahead of norm
    vai::node::Permute toChannels;     //                 -> [..., C, HW]
    vai::node::Reshape toFeatureMap;   //                 -> [..., C, H, W]

    VaeAttentionBlock(Config config)
    : toTokens({ 1, 2, 0 })
    , flatten({ -1, int64_t(config.channels) }, 3)
    , norm({ .eps = vaeNormEps })
    , projQKV({ .inDim = config.channels, .outDim = 3 * config.channels })
    , splitQKV({ 3, int64_t(config.channels) }, 1)
    , attn({ .headDim = config.channels, .numQHeads = 1, .kvHeadFirst = false, .kHeadOffset = 1, .vHeadOffset = 2 })
    , mergeOut({ int64_t(config.channels) }, 2)
    , projOut({ .inDim = config.channels, .outDim = config.channels })
    , toChannels({ 1, 0 })
    , toFeatureMap({ int64_t(config.channels), int64_t(config.height), int64_t(config.width) }, 2)
    {
        // clang-format off
        toTokens - flatten - norm - projQKV - splitQKV - "Q"/attn;
                                              splitQKV - "K"/attn;
                                              splitQKV - "V"/attn - mergeOut - projOut;
                   flatten -                                           "shift"/projOut - toChannels - toFeatureMap;
        // clang-format on

        defineSlot("in0", toTokens.slot("in0"));
        defineSlot("out0", toFeatureMap.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// VaeEncoder - Wan2.1's VAE encoder on one frame, to the normalised latent
// Input : in0  [1, 3, H, W] in [-1, 1], H = 8 * latentHeight and W = 8 * latentWidth
// Output: out0 [latentDim, H / 8, W / 8] = (mu - mean) / std
//
// Over one frame the causal 3D convolutions see zeros for the frames before it, so each
// is the 2D convolution of its kernel's last time slice, and the temporal downsampling
// never runs. The three downsamplings pad the right and the bottom only: the 3x3 window
// at offsets 0 .. 2 is a 5x5 one at -2 .. 2 whose first two rows and columns are zero,
// which Convolution's symmetric padding places right. quant is Wan's 1x1 convolution to
// mu alone, the latent's mean and std folded into it. The loader lays all of these out.
/////////////////////////////////////////////////////////////////////////////////////////
struct VaeEncoder : public vai::NodeGroup
{
    struct Config
    {
        uint32_t baseDim;
        uint32_t latentDim;
        uint32_t latentHeight;
        uint32_t latentWidth;
    };

    struct Stage : public vai::NodeGroup
    {
        VaeResidualBlock block0;
        VaeResidualBlock block1;
        std::optional<vai::node::Convolution> down;   // H, W -> H / 2, W / 2; the last stage has none

        Stage(uint32_t inChannels, uint32_t outChannels, bool downsample)
        : block0(inChannels, outChannels)
        , block1(outChannels, outChannels)
        {
            if (downsample)
            {
                down.emplace(vai::node::Convolution::Config{
                    .inChannels = outChannels,
                    .outChannels = outChannels,
                    .kernelSize = 5,
                    .stride = 2,
                });
            }

            block0 - block1 - down;

            defineSlot("in0", block0.slot("in0"));
            defineSlot("out0", down ? down->slot("out0") : block1.slot("out0"));
        }
    };

    vai::node::Convolution convIn;
    Stage stage0;
    Stage stage1;
    Stage stage2;
    Stage stage3;
    VaeResidualBlock middle0;
    VaeAttentionBlock middle1;
    VaeResidualBlock middle2;
    node::ChannelRmsNorm normOut;     // and its SiLU
    vai::node::Convolution convOut;   // -> [1, 2 * latentDim, H / 8, W / 8]
    vai::node::Convolution quant;     // -> [1, latentDim, H / 8, W / 8]
    vai::node::Reshape latent;

    VaeEncoder(Config config)
    : convIn({ .inChannels = 3, .outChannels = config.baseDim, .kernelSize = 3, .stride = 1 })
    , stage0(config.baseDim, config.baseDim, true)
    , stage1(config.baseDim, 2 * config.baseDim, true)
    , stage2(2 * config.baseDim, 4 * config.baseDim, true)
    , stage3(4 * config.baseDim, 4 * config.baseDim, false)
    , middle0(4 * config.baseDim, 4 * config.baseDim)
    , middle1({ .channels = 4 * config.baseDim, .height = config.latentHeight, .width = config.latentWidth })
    , middle2(4 * config.baseDim, 4 * config.baseDim)
    , normOut({ .eps = vaeNormEps, .actType = vai::ActType::Silu })
    , convOut({ .inChannels = 4 * config.baseDim, .outChannels = 2 * config.latentDim, .kernelSize = 3, .stride = 1 })
    , quant({ .inChannels = 2 * config.latentDim, .outChannels = config.latentDim, .kernelSize = 1, .stride = 1 })
    , latent({ int64_t(config.latentDim), int64_t(config.latentHeight), int64_t(config.latentWidth) })
    {
        // clang-format off
        convIn - stage0 - stage1 - stage2 - stage3 - middle0 - middle1 - middle2
               - normOut - convOut - quant - latent;
        // clang-format on

        defineSlot("in0", convIn.slot("in0"));
        defineSlot("out0", latent.slot("out0"));
    }
};


}   // namespace model::experimental::lightwam::group

#endif   // EXPERIMENTAL_LIGHTWAM_GROUPS_VAE_ENCODER_H
