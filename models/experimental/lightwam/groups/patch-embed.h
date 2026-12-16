#ifndef EXPERIMENTAL_LIGHTWAM_GROUPS_PATCH_EMBED_H
#define EXPERIMENTAL_LIGHTWAM_GROUPS_PATCH_EMBED_H

#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"

namespace model::experimental::lightwam::group {


/////////////////////////////////////////////////////////////////////////////////////////
// PatchEmbed - Wan's Conv3d (1, 2, 2) patch embedding on the one frame of the latent
// Input: in0   [C, H, W]                   the VAE latent, its frame axis dropped
// Output: out0 [(H / 2) (W / 2), embedDim] tokens in raster order, row by row
//
// Each token is one 2 x 2 patch, flattened as (c, kh, kw) as the Conv's weight
// [embedDim, C, 2, 2] is, so the Conv is a Linear over C * 4 values. Wan flattens
// the tokens (f h w), and one frame leaves (h w).
/////////////////////////////////////////////////////////////////////////////////////////
struct PatchEmbed : public vai::NodeGroup
{
    static constexpr uint32_t patch = 2;

    vai::node::Reshape split;     // [C, H, W] -> [C, H/2, 2, W/2, 2]
    vai::node::Permute gather;    //           -> [H/2, W/2, C, 2, 2]
    vai::node::Reshape patches;   //           -> [(H/2)(W/2), 4C]
    vai::node::Linear proj;       //           -> [(H/2)(W/2), embedDim]

    struct Config
    {
        uint32_t channels;
        uint32_t height;
        uint32_t width;
        uint32_t embedDim;
    };

    PatchEmbed(Config config)
    : split({ int64_t(config.channels), config.height / patch, patch, config.width / patch, patch })
    , gather({ 1, 3, 0, 2, 4 })
    , patches({ int64_t(config.height / patch) * (config.width / patch), int64_t(config.channels) * patch * patch })
    , proj({ .inDim = config.channels * patch * patch, .outDim = config.embedDim })
    {
        split - gather - patches - proj;

        defineSlot("in0", split.slot("in0"));
        defineSlot("out0", proj.slot("out0"));
    }
};


}   // namespace model::experimental::lightwam::group

#endif   // EXPERIMENTAL_LIGHTWAM_GROUPS_PATCH_EMBED_H
