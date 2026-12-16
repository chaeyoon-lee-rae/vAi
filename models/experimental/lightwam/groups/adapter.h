#ifndef EXPERIMENTAL_LIGHTWAM_GROUPS_ADAPTER_H
#define EXPERIMENTAL_LIGHTWAM_GROUPS_ADAPTER_H

#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"

namespace model::experimental::lightwam::group {


/////////////////////////////////////////////////////////////////////////////////////////
// Adapter - Light-WAM's bottleneck adapter after a backbone block
// Input: in0   [T, D]
// Output: out0 [T, D] = in0 + scale up(gelu_tanh(down(LN(in0))))
//
// The converter folded the LayerNorm's affine into down and the scale into up, so
// the LayerNorm is plain. The output feeds the next block and the action head both.
/////////////////////////////////////////////////////////////////////////////////////////
struct Adapter : public vai::NodeGroup
{
    vai::node::Identity input;   // fans in0 out to the norm and the residual
    vai::node::LayerNorm norm;
    vai::node::Linear down;      // [T, D] -> [T, adapterDim], gelu_tanh
    vai::node::Linear up;        //        -> [T, D], + in0

    struct Config
    {
        uint32_t embedDim;
        uint32_t adapterDim;
        float eps;
    };

    Adapter(Config config)
    : norm({ .eps = config.eps })
    , down({ .inDim = config.embedDim, .outDim = config.adapterDim, .actType = vai::ActType::GeluTanh })
    , up({ .inDim = config.adapterDim, .outDim = config.embedDim })
    {
        // clang-format off
        input - norm - down - up;
        input - "shift"/up;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", up.slot("out0"));
    }
};


}   // namespace model::experimental::lightwam::group

#endif   // EXPERIMENTAL_LIGHTWAM_GROUPS_ADAPTER_H
