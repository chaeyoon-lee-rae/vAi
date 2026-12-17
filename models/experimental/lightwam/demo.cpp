/*=============================================================================
  Written by   hrchung
  Task         Light-WAM — turns one LIBERO observation's VAE latent, prompt
               embedding and robot state into a normalized action chunk, timing
               a few runs: nothing re-records between them.
  Assets       data/ckpts/lightwam/l1ziang/libero_10/model.safetensors
                 from  tools/convert_weights.py (see l1ziang-weights.h)
               <inputs>.safetensors with inLatent [16, 28, 56], inContext [128, 4096]
               and inState [1, 8]
                 from  the original Light-WAM run on one LIBERO observation
                 (the reference files python/tests/models/lightwam reads hold them)
=============================================================================*/

#include "l1ziang-weights.h"
#include "policy-net.h"
#include "vai/engine/safetensors-parser.h"
#include "vai/utils/time-checker.h"
#include <algorithm>
#include <cstdio>

using namespace vai;
namespace lightwam = model::experimental::lightwam;


int main(int argc, char** argv)
{
    if (argc < 2)
    {
        printf("usage: %s <inputs.safetensors>   (inLatent, inContext, inState)\n", argv[0]);
        return 2;
    }

    // Construct model
    constexpr auto modelCfg = lightwam::ModelConfig::get("libero_10");
    printf("Loading Light-WAM %s model...\n", modelCfg.variant);

    // Weights and activations in fp32: fp16 weights crash NVIDIA's shader compiler on
    // SM 12.0 for several of the model's Linear shapes (vAi after 4261cb8).
    lightwam::PolicyNet net({ .wDefaultDtype = Dtype::Fp32, .oDefaultDtype = Dtype::Fp32 }, modelCfg);

    // Load weights
    printf("Loading weights...\n");
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        loadWeights<"l1ziang">(net);
    }

    // The inputs: the observation's VAE latent, the prompt's umT5 embedding (zero-padded
    // to textLen) and the normalized proprio. Image encoding, the text encoder and the
    // state normalization run outside the net.
    printf("Loading inputs: %s\n", argv[1]);
    const SafetensorsParser inputs(argv[1]);
    Tensor latent(inputs["inLatent"], Dtype::Fp32);
    Tensor context(inputs["inContext"], Dtype::Fp32);
    Tensor state(inputs["inState"], Dtype::Fp32);

    const TensorDict in = { { "inLatent", latent }, { "inContext", context }, { "inState", state } };
    Tensor actions;

    // Warm-up: the first run builds the pipelines, uploads the weights and records.
    {
        utils::TimeChecker warmupTimer("Warm-up in {}ms");
        net(in, { { "outActions", &actions } });
        net.sync();
    }

    // Rounds: the same inputs, as a control loop feeds a new observation each step.
    for (uint32_t round = 0; round < 3; ++round)
    {
        utils::TimeChecker roundTimer("▶ Round {}: latent to action chunk in {}ms", round);
        net(in, { { "outActions", &actions } });
        net.sync();
    }

    // Print the chunk: normalized, ahead of the denormalization and the gripper's sign.
    const uint32_t H = modelCfg.actionHorizon, D = modelCfg.actionDim;
    printf("\n=== Action chunk (%u steps x %u dims, normalized) ===\n", H, D);
    const float* a = actions.getData<float>();
    for (uint32_t s = 0; s < std::min(H, 5u); ++s)
    {
        printf("  t%-2u ", s);
        for (uint32_t d = 0; d < D; ++d)
            printf("% .4f ", a[size_t(s) * D + d]);
        printf("\n");
    }
    printf("  ...\n");

    printf("\n--- Action chunk complete ---\n");
    return 0;
}


/*
  Reference: python/tests/models/lightwam/test_policy.py runs the same net on ten
  LIBERO-10 observations and checks every stage against the PyTorch FP32 run.
*/
