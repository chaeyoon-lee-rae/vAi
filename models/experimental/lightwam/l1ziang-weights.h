/*=============================================================================
  Written by   hrchung
  Checkpoint   Each variant reads data/ckpts/lightwam/l1ziang/<ModelConfig::variant>/model.safetensors.
               The Light-WAM authors ship PyTorch checkpoints:
                 download   huggingface.co/l1ziang/lightwam-checkpoints
                              -> <run>/checkpoints/weights/step_*.pt, <run>/config.yaml
                 convert    tools/convert_weights.py --run-dir <run>
                              -> data/ckpts/lightwam/l1ziang/<variant>/model.safetensors
               The converter merges the LoRA, folds AdaLN and the LayerNorm affines
               into the Linears, and lays RoPE out for vAi's Grid2D.
=============================================================================*/

#ifndef EXPERIMENTAL_LIGHTWAM_L1ZIANG_WEIGHTS_H
#define EXPERIMENTAL_LIGHTWAM_L1ZIANG_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <string>


namespace model::experimental::lightwam::l1ziang {

inline void loadLinear(vai::node::Linear& lin, const vai::Checkpoint& ckpt, const std::string& key, vai::Dtype dtype)
{
    lin["weight"] = vai::Tensor(ckpt[key + ".weight"], dtype);
    lin["bias"] = vai::Tensor(ckpt[key + ".bias"], dtype);
}

inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    const vai::Dtype wDt = net.config().wDefaultDtype;

    loadLinear(net.context.proprio, ckpt, "context.proprio", wDt);
    loadLinear(net.context.embed1, ckpt, "context.text_embedding.0", wDt);
    loadLinear(net.context.embed2, ckpt, "context.text_embedding.2", wDt);
}

}   // namespace model::experimental::lightwam::l1ziang


// loadWeights<"l1ziang">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"l1ziang", model::experimental::lightwam::Net>(model::experimental::lightwam::Net& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/lightwam/l1ziang/") + net.modelCfg.variant;
    model::experimental::lightwam::l1ziang::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_LIGHTWAM_L1ZIANG_WEIGHTS_H
