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
#include "policy-net.h"
#include "vai/engine/weights.h"
#include <string>
#include <vector>


namespace model::experimental::lightwam::l1ziang {

inline void loadLinear(vai::node::Linear& lin, const vai::Checkpoint& ckpt, const std::string& key, vai::Dtype dtype)
{
    lin["weight"] = vai::Tensor(ckpt[key + ".weight"], dtype);
    lin["bias"] = vai::Tensor(ckpt[key + ".bias"], dtype);
}

inline void loadContext(group::ContextEncoder& context, const vai::Checkpoint& ckpt, vai::Dtype dtype)
{
    loadLinear(context.proprio, ckpt, "context.proprio", dtype);
    loadLinear(context.embed1, ckpt, "context.text_embedding.0", dtype);
    loadLinear(context.embed2, ckpt, "context.text_embedding.2", dtype);
}

// The converter folded every LayerNorm's affine into the Linear after it: scale 1, no shift.
inline void loadPlainNorm(vai::node::LayerNorm& norm, uint32_t dim, vai::Dtype dtype)
{
    norm["scale"] = vai::Tensor({ dim }, dtype).setFloats(std::vector<float>(dim, 1.0f));
}

// RoPE's angles as the converter laid Wan's pairs into Grid2D's slots (frame pairs at 0).
inline void loadDitBlock(
    group::DitBlock& b, const vai::Checkpoint& ckpt, const std::string& key, const vai::Tensor& freqs, uint32_t dim,
    vai::Dtype dtype)
{
    loadPlainNorm(b.norm1, dim, dtype);
    loadPlainNorm(b.norm2, dim, dtype);
    loadPlainNorm(b.norm3, dim, dtype);

    auto& sa = b.selfAttn;
    loadLinear(sa.q, ckpt, key + ".self_attn.q", dtype);
    loadLinear(sa.k, ckpt, key + ".self_attn.k", dtype);
    loadLinear(sa.v, ckpt, key + ".self_attn.v", dtype);
    loadLinear(sa.o, ckpt, key + ".self_attn.o", dtype);
    sa.normQ["scale"] = vai::Tensor(ckpt[key + ".self_attn.norm_q"], dtype);
    sa.normK["scale"] = vai::Tensor(ckpt[key + ".self_attn.norm_k"], dtype);
    sa.ropeK["freqs"] = freqs;
    sa.attn["freqs"] = freqs;

    auto& ca = b.crossAttn;
    loadLinear(ca.q, ckpt, key + ".cross_attn.q", dtype);
    loadLinear(ca.k, ckpt, key + ".cross_attn.k", dtype);
    loadLinear(ca.v, ckpt, key + ".cross_attn.v", dtype);
    loadLinear(ca.o, ckpt, key + ".cross_attn.o", dtype);
    ca.normQ["scale"] = vai::Tensor(ckpt[key + ".cross_attn.norm_q"], dtype);
    ca.normK["scale"] = vai::Tensor(ckpt[key + ".cross_attn.norm_k"], dtype);

    loadLinear(b.ffn0, ckpt, key + ".ffn.0", dtype);
    loadLinear(b.ffn2, ckpt, key + ".ffn.2", dtype);
}

inline void loadActionHead(group::ActionHead& head, const vai::Checkpoint& ckpt, uint32_t dim, vai::Dtype dtype)
{
    for (size_t l = 0; l < head.layers.size(); ++l)
    {
        auto& p = head.layers[l];
        const std::string key = "head.layers." + std::to_string(l);
        loadPlainNorm(p.tokenNorm, dim, dtype);
        loadLinear(p.k, ckpt, key + ".pool.k", dtype);
        loadLinear(p.v, ckpt, key + ".pool.v", dtype);
        // The learned queries, projected: 0 * (any Q token rows) + query
        p.queryConst["scale"] = vai::Tensor({ 1, dim }, dtype).setFloats(std::vector<float>(dim, 0.0f));
        p.queryConst["shift"] = vai::Tensor(ckpt[key + ".pool.q"], dtype);
        const vai::Tensor merge(ckpt[key + ".pool.merge"], dtype);
        p.merge["weight"] = merge.reshape({ 1, uint32_t(merge.numElements()) });
        loadLinear(p.o, ckpt, key + ".pool.o", dtype);
        p.outNorm["scale"] = vai::Tensor(ckpt[key + ".pool.out_norm.weight"], dtype);
        p.outNorm["shift"] = vai::Tensor(ckpt[key + ".pool.out_norm.bias"], dtype);
        loadPlainNorm(p.compressNorm, dim, dtype);
        loadLinear(p.fc1, ckpt, key + ".compress.fc1", dtype);
        loadLinear(p.fc2, ckpt, key + ".compress.fc2", dtype);
    }

    const uint32_t fusedDim = head.fusedProj.config_.inDim, trunkDim = head.fusedProj.config_.outDim;
    loadPlainNorm(head.fusedNorm, fusedDim, dtype);
    loadLinear(head.fusedProj, ckpt, "head.fused_proj", dtype);
    loadPlainNorm(head.trunkNorm, trunkDim, dtype);
    loadLinear(head.trunkFc1, ckpt, "head.trunk.0.fc1", dtype);
    loadLinear(head.trunkFc2, ckpt, "head.trunk.0.fc2", dtype);
    head.addSteps["shift"] = vai::Tensor(ckpt["head.step_table"], dtype);   // step_pos_proj(sinusoid(0 .. T-1))
    loadPlainNorm(head.outNorm, trunkDim, dtype);
    loadLinear(head.out0, ckpt, "head.output.0", dtype);
    for (auto& out2 : head.out2)   // the same Linear, slabRows steps each
        loadLinear(out2, ckpt, "head.output.2", dtype);
}

// The context, the backbone and the action head: Net and PolicyNet name them alike.
template <typename Policy>
inline void loadPolicy(Policy& net, const vai::Checkpoint& ckpt)
{
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const ModelConfig& m = net.modelCfg;
    loadContext(net.context, ckpt, wDt);

    // Conv3d (1, 2, 2) on one frame: [D, C, 2, 2] is the patch Linear's [D, 4C]
    auto& patch = net.patchEmbed.proj;
    patch["weight"] = vai::Tensor(ckpt["patch_embed.weight"], wDt).reshape({ m.embedDim, m.latentDim * 4 });
    patch["bias"] = vai::Tensor(ckpt["patch_embed.bias"], wDt);

    const vai::Tensor freqs(ckpt["rope.freqs"], vai::Dtype::Fp32);
    for (uint32_t i = 0; i < net.blocks.size(); ++i)
        loadDitBlock(net.blocks[i], ckpt, "blocks." + std::to_string(i), freqs, m.embedDim, wDt);

    for (size_t j = 0; j < net.adapters.size(); ++j)
    {
        auto& a = net.adapters[j];
        const std::string key = "adapters." + std::to_string(m.adapterAfter[j]);
        loadPlainNorm(a.norm, m.embedDim, wDt);
        loadLinear(a.down, ckpt, key + ".down", wDt);
        loadLinear(a.up, ckpt, key + ".up", wDt);
    }

    loadActionHead(net.head, ckpt, m.embedDim, wDt);
}

// Net: all but the VAE, which reads Wan's checkpoint (wan-weights.h).
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt) { loadPolicy(net, ckpt); }

inline void loadWeights(PolicyNet& net, const vai::Checkpoint& ckpt) { loadPolicy(net, ckpt); }

}   // namespace model::experimental::lightwam::l1ziang


// loadWeights<"l1ziang">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"l1ziang", model::experimental::lightwam::Net>(model::experimental::lightwam::Net& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/lightwam/l1ziang/") + net.modelCfg.variant;
    model::experimental::lightwam::l1ziang::loadWeights(net, vai::Checkpoint(dir));
}

template <>
inline void loadWeights<"l1ziang", model::experimental::lightwam::PolicyNet>(
    model::experimental::lightwam::PolicyNet& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/lightwam/l1ziang/") + net.modelCfg.variant;
    model::experimental::lightwam::l1ziang::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_LIGHTWAM_L1ZIANG_WEIGHTS_H
