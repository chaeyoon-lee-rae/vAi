#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/lightwam/nodes/channel-rms-norm.h"

namespace pyvai {

static void bindChannelRmsNorm(nb::module_& m)
{
    using C = model::experimental::lightwam::node::ChannelRmsNorm::Config;
    bindNode<model::experimental::lightwam::node::ChannelRmsNorm>(
        m,
        "ChannelRmsNormNode",
        "Wan's RMS norm over [..., C, H, W], each position over its channels: out0 = "
        "activation(in0 * rsqrt(mean(in0^2) + eps) * scale[c]). `scale` [C] is a "
        "parameter to set.",
        field("eps", &C::eps),
        field("act_type", &C::actType));
}
PYVAI_MODEL_NODE_BINDING(lightwam, bindChannelRmsNorm);

}   // namespace pyvai
