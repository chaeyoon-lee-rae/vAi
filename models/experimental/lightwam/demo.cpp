/*=============================================================================
  Written by   hrchung
  Task         Light-WAM — turns one LIBERO observation (the two cameras' image,
               the prompt's embedding and the robot state) into a normalized action
               chunk, timing a few runs: nothing re-records between them.
  Assets       data/ckpts/lightwam/l1ziang/libero_10/model.safetensors
                 from  tools/convert_weights.py (see l1ziang-weights.h)
               data/ckpts/lightwam/wan/model.safetensors
                 from  wan-weights-convertor.py (see wan-weights.h)
               <inputs>.safetensors, one file or several, holding inImage [1, 3, 224, 448],
               inContext [128, 4096] and inState [1, 8]
                 from  the original Light-WAM run on one LIBERO observation (the
                 reference files python/tests/models/lightwam reads hold them: the
                 image in vae.fp32.safetensors, the rest in policy.fp32.safetensors)
=============================================================================*/

#include "l1ziang-weights.h"
#include "net.h"
#include "wan-weights.h"
#include "vai/engine/safetensors-parser.h"
#include "vai/utils/time-checker.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace vai;
namespace lightwam = model::experimental::lightwam;


int main(int argc, char** argv)
{
    if (argc < 2)
    {
        printf("usage: %s <inputs.safetensors>...   (inImage, inContext, inState, in any of the files)\n", argv[0]);
        return 2;
    }

    // Construct model
    constexpr auto modelCfg = lightwam::ModelConfig::get("libero_10");
    printf("Loading Light-WAM %s model...\n", modelCfg.variant);

    // Weights and activations in fp32: fp16 weights crash NVIDIA's shader compiler on
    // SM 12.0 for several of the model's Linear shapes (vAi after 4261cb8).
    lightwam::Net net({ .wDefaultDtype = Dtype::Fp32, .oDefaultDtype = Dtype::Fp32 }, modelCfg);

    // Load weights: the VAE from Wan's checkpoint, the rest from Light-WAM's
    printf("Loading weights...\n");
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        loadWeights<"wan">(net);
        loadWeights<"l1ziang">(net);
    }

    // The inputs: the cameras' image already flipped, resized, side by side and in [-1, 1];
    // the prompt's umT5 embedding, zero-padded to textLen; the normalized proprio. That
    // preprocessing and the text encoder run outside the net.
    std::vector<std::unique_ptr<SafetensorsParser>> files;
    for (int i = 1; i < argc; ++i)
    {
        printf("Loading inputs: %s\n", argv[i]);
        files.push_back(std::make_unique<SafetensorsParser>(argv[i]));
    }
    auto find = [&files](const std::string& name) -> SafetensorRef {
        for (const auto& f : files)
        {
            const auto names = f->getTensorNames();
            if (std::find(names.begin(), names.end(), name) != names.end())
                return (*f)[name];
        }
        printf("missing input: %s\n", name.c_str());
        std::exit(2);
    };
    Tensor image(find("inImage"), Dtype::Fp32);
    Tensor context(find("inContext"), Dtype::Fp32);
    Tensor state(find("inState"), Dtype::Fp32);

    const TensorDict in = { { "inImage", image }, { "inContext", context }, { "inState", state } };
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
        utils::TimeChecker roundTimer("▶ Round {}: observation to action chunk in {}ms", round);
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
  Reference: python/tests/models/lightwam/test_vae.py and test_policy.py check the
  VAE and the rest stage by stage against the PyTorch FP32 run on ten LIBERO-10
  observations; the VAE's latent there is the one the policy reference reads.
*/
