#ifndef EXPERIMENTAL_LIGHTWAM_NODES_CHANNEL_RMS_NORM_H
#define EXPERIMENTAL_LIGHTWAM_NODES_CHANNEL_RMS_NORM_H

#include "vai/nodes/common.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace model::experimental::lightwam::node {


/*=============================================================================
  ChannelRmsNorm - RMS normalization over the channels of a CHW feature map
  Input:  in0 [..., C, H, W]
  Params: scale [C]
  Output: out0 [..., C, H, W]
          = activation(in0 * rsqrt(mean over C of in0^2 + eps) * scale[c])

  Wan's RMS_norm, the SiLU after it fused in. Each position (h, w) has its own
  statistic over the channels; vai::node::RmsNorm takes it over the last axis and
  vai::node::GroupNorm over the positions too. in0, scale and out0 are each fp32 or
  fp16; the statistic is fp32 whatever they are, so fp16 values past 255, whose
  squares fp16 cannot hold, are fine.
=============================================================================*/
class ChannelRmsNorm : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;

public:
    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;
        vai::Dtype wDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        float eps = 1e-5f;
        vai::ActType actType = vai::ActType::None;
    } config_;

    ChannelRmsNorm(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams_;
    uint32_t samples_ = 1;   // the input's axes before C, multiplied
    uint32_t C_ = 0;
    uint32_t HW_ = 0;
};


inline ChannelRmsNorm::ChannelRmsNorm(Config config)
: config_(config)
{
    VAI_ASSERT(config_.actType < vai::ActType::Max);

    addSlot("out0", vai::NodeSlot::Output);
    addSlot("in0", vai::NodeSlot::Input);
    addSlot("scale", vai::NodeSlot::Persistent);
}

inline void ChannelRmsNorm::prepare()
{
    const vai::Dtype oDtype = (oDtype_ == vai::Dtype::None) ? oDefaultDtype() : oDtype_;
    const vai::Tensor& inTen = (*this)["in0"];
    const vai::Tensor& scaleTen = (*this)["scale"];

    const std::vector<uint32_t>& shape = inTen.shape();
    const size_t rank = shape.size();
    VAI_ASSERT(rank >= 3u);
    C_ = shape[rank - 3];
    HW_ = shape[rank - 2] * shape[rank - 1];
    samples_ = 1u;
    for (size_t axis = 0; axis + 3 < rank; ++axis)
        samples_ *= shape[axis];
    VAI_ASSERT(scaleTen.isShapeOf(C_));

    const PipeParams p = { .iDtype = inTen.dtype(), .wDtype = scaleTen.dtype() };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_LIGHTWAM_SHADER_OUTPUT_DIR, "channel-rms-norm", {
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),                      // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(p.iDtype),                    // dtypeI
            eva::constant_id<SPEC_ID_DTYPE_W>(p.wDtype),                    // dtypeW (scale)
            eva::constant_id<SPEC_ID_ACT_TYPE>((uint32_t)config_.actType)   // actType
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }

    (*this)["out0"] = vai::Tensor(shape, oDtype);
}

inline void ChannelRmsNorm::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    auto scaleBuf = (*this)["scale"].buffer();

    descSet_.write({ outBuf, inBuf, scaleBuf });

    struct
    {
        uint32_t threads;
        uint32_t C;
        uint32_t HW;
        float eps;
    } constants = { samples_ * HW_, C_, HW_, config_.eps };

    // Workgroups past the x limit fold into y (channel-rms-norm.comp re-linearizes).
    constexpr uint32_t wgSize = 64;   // = local_size_x of channel-rms-norm
    const uint32_t groups = CEIL_DIV(constants.threads, wgSize);
    const uint32_t limX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = std::max(1u, CEIL_DIV(groups, limX));
    const uint32_t gx = CEIL_DIV(groups, gy);

    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(gx, gy)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::lightwam::node

#endif   // EXPERIMENTAL_LIGHTWAM_NODES_CHANNEL_RMS_NORM_H
