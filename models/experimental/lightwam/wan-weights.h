/*=============================================================================
  Written by   chaeyoon-lee-rae
  Checkpoint   Every variant reads data/ckpts/lightwam/wan/model.safetensors, Wan2.1's VAE.
               Wan-AI ships a PyTorch checkpoint:
                 download   huggingface.co/Wan-AI/Wan2.1-T2V-1.3B
                              -> data/ckpts/lightwam/wan/Wan2.1_VAE.pth
                 convert    wan-weights-convertor.py
                              -> data/ckpts/lightwam/wan/model.safetensors
               The converter keeps the encoder's tensors as they are; what one frame
               and the latent's normalisation change is computed here, in FP32.
=============================================================================*/

#ifndef EXPERIMENTAL_LIGHTWAM_WAN_WEIGHTS_H
#define EXPERIMENTAL_LIGHTWAM_WAN_WEIGHTS_H

#include "net.h"
#include "vae-net.h"
#include "vai/engine/weights.h"
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::lightwam::wan {

// The latent's statistics per channel, constants of Wan's code rather than its checkpoint.
inline constexpr std::array<float, 16> latentMean = {
    -0.7571f, -0.7089f, -0.9113f, 0.1075f,  -0.1745f, 0.9653f,  -0.1517f, 1.5508f,
    0.4134f,  -0.0715f, 0.5517f,  -0.3632f, -0.1922f, -0.9497f, 0.2503f,  -0.2921f,
};
inline constexpr std::array<float, 16> latentStd = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f,
};

/////////////////////////////////////////////////////////////////////////////////////////
// loadConv - a 2D kernel [Co, Ci, K, K], or a causal 3D one [Co, Ci, T, K, K]'s last time
// slice, into the bottom right of the node's kernel
//
// A node's kernel is larger than the checkpoint's only in the downsamplings, where the
// rows and columns left zero turn the symmetric padding into a right and bottom one.
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadConv(vai::node::Convolution& node, const vai::Checkpoint& ckpt, const std::string& key)
{
    const vai::Tensor src(ckpt[key + ".weight"], vai::Dtype::Fp32);
    const std::vector<uint32_t>& shape = src.shape();
    VAI_ASSERT(shape.size() == 4 || shape.size() == 5);
    const uint32_t co = node.config_.outChannels, ci = node.config_.inChannels, kNode = node.config_.kernelSize;
    const uint32_t t = shape.size() == 5 ? shape[2] : 1, k = shape.back();
    VAI_ASSERT(shape[0] == co && shape[1] == ci && shape[shape.size() - 2] == k && k <= kNode);

    const auto* from = static_cast<const float*>(src.hostData());
    const uint32_t offset = kNode - k;
    std::vector<float> weight(size_t(co) * ci * kNode * kNode, 0.f);
    for (size_t pair = 0; pair < size_t(co) * ci; ++pair)
    {
        const float* slice = from + (pair * t + t - 1) * k * k;
        float* to = weight.data() + pair * kNode * kNode;
        for (uint32_t y = 0; y < k; ++y)
            for (uint32_t x = 0; x < k; ++x)
                to[(y + offset) * kNode + x + offset] = slice[y * k + x];
    }

    const vai::Dtype dtype = node.wDefaultDtype();
    node["weight"] = vai::Tensor({ co, ci, kNode, kNode }, dtype).setFloats(std::move(weight));
    node["bias"] = vai::Tensor(ckpt[key + ".bias"], dtype);
}

// RMS_norm's gamma [C, 1, 1(, 1)] as the scale [C] of ChannelRmsNorm or RmsNorm.
inline void loadNorm(vai::Node& node, const vai::Checkpoint& ckpt, const std::string& key)
{
    const vai::Tensor gamma(ckpt[key + ".gamma"], node.wDefaultDtype());
    node["scale"] = gamma.reshape({ gamma.shape()[0] });
}

// A 1x1 convolution [N, K, 1, 1] as a Linear's [N, K].
inline void loadLinear(vai::node::Linear& node, const vai::Checkpoint& ckpt, const std::string& key)
{
    const vai::Dtype dtype = node.wDefaultDtype();
    const vai::Tensor weight(ckpt[key + ".weight"], dtype);
    node["weight"] = weight.reshape({ node.config_.outDim, node.config_.inDim });
    node["bias"] = vai::Tensor(ckpt[key + ".bias"], dtype);
}

inline void loadResidualBlock(group::VaeResidualBlock& block, const vai::Checkpoint& ckpt, const std::string& key)
{
    loadNorm(block.norm1, ckpt, key + ".residual.0");
    loadConv(block.conv1, ckpt, key + ".residual.2");
    loadNorm(block.norm2, ckpt, key + ".residual.3");
    loadConv(block.conv2, ckpt, key + ".residual.6");
    if (block.shortcut)
        loadConv(*block.shortcut, ckpt, key + ".shortcut");
}

/////////////////////////////////////////////////////////////////////////////////////////
// loadQuant - Wan's last 1x1 convolution [2 * latentDim, 2 * latentDim], its mu half alone
// and (mu - mean) / std folded in: W / std, (b - mean) / std
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadQuant(vai::node::Convolution& node, const vai::Checkpoint& ckpt, const std::string& key)
{
    const uint32_t co = node.config_.outChannels, ci = node.config_.inChannels;
    const vai::Tensor srcWeight(ckpt[key + ".weight"], vai::Dtype::Fp32);
    const vai::Tensor srcBias(ckpt[key + ".bias"], vai::Dtype::Fp32);
    VAI_ASSERT(co == latentMean.size() && srcWeight.numElements() == size_t(2) * co * ci && srcBias.isShapeOf(2 * co));

    const auto* w = static_cast<const float*>(srcWeight.hostData());
    const auto* b = static_cast<const float*>(srcBias.hostData());
    std::vector<float> weight(size_t(co) * ci), bias(co);
    for (uint32_t o = 0; o < co; ++o)
    {
        for (uint32_t i = 0; i < ci; ++i)
            weight[size_t(o) * ci + i] = w[size_t(o) * ci + i] / latentStd[o];
        bias[o] = (b[o] - latentMean[o]) / latentStd[o];
    }

    const vai::Dtype dtype = node.wDefaultDtype();
    node["weight"] = vai::Tensor({ co, ci, 1, 1 }, dtype).setFloats(std::move(weight));
    node["bias"] = vai::Tensor(std::vector<uint32_t>{ co }, dtype).setFloats(std::move(bias));
}

/////////////////////////////////////////////////////////////////////////////////////////
// Weight loading - maps the checkpoint's module paths to the encoder's members. The
// downsamplings' time_conv is left out: it never runs on one frame.
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadWeights(group::VaeEncoder& vae, const vai::Checkpoint& ckpt)
{
    loadConv(vae.convIn, ckpt, "encoder.conv1");

    uint32_t index = 0;   // encoder.downsamples counts the blocks and the downsamplings in one run
    for (group::VaeEncoder::Stage* stage : { &vae.stage0, &vae.stage1, &vae.stage2, &vae.stage3 })
    {
        auto next = [&index] { return "encoder.downsamples." + std::to_string(index++); };
        loadResidualBlock(stage->block0, ckpt, next());
        loadResidualBlock(stage->block1, ckpt, next());
        if (stage->down)
            loadConv(*stage->down, ckpt, next() + ".resample.1");
    }

    loadResidualBlock(vae.middle0, ckpt, "encoder.middle.0");
    loadNorm(vae.middle1.norm, ckpt, "encoder.middle.1.norm");
    loadLinear(vae.middle1.projQKV, ckpt, "encoder.middle.1.to_qkv");
    loadLinear(vae.middle1.projOut, ckpt, "encoder.middle.1.proj");
    loadResidualBlock(vae.middle2, ckpt, "encoder.middle.2");

    loadNorm(vae.normOut, ckpt, "encoder.head.0");
    loadConv(vae.convOut, ckpt, "encoder.head.2");
    loadQuant(vae.quant, ckpt, "conv1");
}

inline void loadWeights(VaeNet& net, const vai::Checkpoint& ckpt)
{
    loadWeights(net.encoder, ckpt);
}

// Net: the VAE alone; the rest reads l1ziang's checkpoint (l1ziang-weights.h).
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    loadWeights(net.vae, ckpt);
}

}   // namespace model::experimental::lightwam::wan


// loadWeights<"wan">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"wan", model::experimental::lightwam::VaeNet>(model::experimental::lightwam::VaeNet& net)
{
    model::experimental::lightwam::wan::loadWeights(net, vai::Checkpoint(VAI_DATA_DIR "/ckpts/lightwam/wan"));
}

template <>
inline void loadWeights<"wan", model::experimental::lightwam::Net>(model::experimental::lightwam::Net& net)
{
    model::experimental::lightwam::wan::loadWeights(net, vai::Checkpoint(VAI_DATA_DIR "/ckpts/lightwam/wan"));
}

#endif   // EXPERIMENTAL_LIGHTWAM_WAN_WEIGHTS_H
