#ifndef EXPERIMENTAL_LIGHTWAM_PROFILE_H
#define EXPERIMENTAL_LIGHTWAM_PROFILE_H

#include "vae-net.h"
#include <string>

namespace model::experimental::lightwam {

// The encoder's nodes by stage and kind, so a stage's like nodes fall into one row.
inline void tagVaeEncoder(vai::ProfileTagger& tag, group::VaeEncoder& vae)
{
    auto tagBlock = [&tag](group::VaeResidualBlock& block, const std::string& stage) {
        tag(block.norm1, stage + ".norm");
        tag(block.conv1, stage + ".conv3x3");
        tag(block.norm2, stage + ".norm");
        tag(block.conv2, stage + ".conv3x3");
        if (block.shortcut)
            tag(*block.shortcut, stage + ".shortcut");
    };
    auto tagStage = [&](group::VaeEncoder::Stage& stage, const std::string& name) {
        tagBlock(stage.block0, name);
        tagBlock(stage.block1, name);
        if (stage.down)
            tag(*stage.down, name + ".down");
    };

    tag(vae.convIn, "vae.convIn");
    tagStage(vae.stage0, "vae.stage0");
    tagStage(vae.stage1, "vae.stage1");
    tagStage(vae.stage2, "vae.stage2");
    tagStage(vae.stage3, "vae.stage3");
    tagBlock(vae.middle0, "vae.middle");
    tag(vae.middle1.toTokens, "vae.middle.attn.toTokens");
    tag(vae.middle1.norm, "vae.middle.attn.rms");
    tag(vae.middle1.projQKV, "vae.middle.attn.projQKV");
    tag(vae.middle1.attn, "vae.middle.attn.attention");
    tag(vae.middle1.projOut, "vae.middle.attn.projOut");
    tag(vae.middle1.toChannels, "vae.middle.attn.toChannels");
    tagBlock(vae.middle2, "vae.middle");
    tag(vae.normOut, "vae.out.norm");
    tag(vae.convOut, "vae.out.conv3x3");
    tag(vae.quant, "vae.out.quant");
}

template <>
inline void VaeNet::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    tagVaeEncoder(tag, encoder);
}

}   // namespace model::experimental::lightwam

#endif   // EXPERIMENTAL_LIGHTWAM_PROFILE_H
