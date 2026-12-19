#include "python/bindings/models/models.h"
#include "models/experimental/lightwam/l1ziang-weights.h"
#include "models/experimental/lightwam/net.h"
#include "models/experimental/lightwam/policy-net.h"
#include "models/experimental/lightwam/profile.h"
#include "models/experimental/lightwam/vae-net.h"
#include "models/experimental/lightwam/wan-weights.h"
#include <cstdint>
#include <optional>
#include <string>


namespace pyvai {

namespace lightwam = ::model::experimental::lightwam;   // the bindings' short name for it

void bindLightWAM(nb::module_& m)
{
    // The size is an argument so that a test without the checkpoint can run a small one.
    auto vae =
        nb::class_<lightwam::VaeNet, vai::NeuralNet>(m, "LightWAMVaeNet")
            .def(
                "__init__",
                [](lightwam::VaeNet* self,
                   uint32_t image_height,
                   uint32_t image_width,
                   uint32_t vae_dim,
                   vai::Dtype w_default_dtype,
                   vai::Dtype o_default_dtype,
                   std::optional<eva::Device>
                       device) {
                    if (image_height == 0 || image_width == 0 || image_height % 8 != 0 || image_width % 8 != 0)
                        throw nb::value_error("LightWAMVaeNet: image_height and image_width must be multiples of 8");
                    lightwam::ModelConfig cfg = lightwam::ModelConfig::get("libero_10");
                    cfg.imageHeight = image_height;
                    cfg.imageWidth = image_width;
                    cfg.vaeDim = vae_dim;
                    new (self) lightwam::VaeNet(netConfig(w_default_dtype, o_default_dtype, device), cfg);
                },
                nb::arg("image_height") = 224u,
                nb::arg("image_width") = 448u,
                nb::arg("vae_dim") = 96u,
                nb::arg("w_default_dtype") = vai::Dtype::Fp16,
                nb::arg("o_default_dtype") = vai::Dtype::Fp16,
                nb::arg("device") = nb::none(),
                "Light-WAM's VAE encoder alone: inImage [1, 3, image_height, image_width] to outLatent "
                "[16, image_height / 8, image_width / 8].");
    bindWeightsAndProfile<lightwam::VaeNet>(
        vae,
        "LightWAMVaeNet",
        lightwam::wan::loadWeights,
        "Load Wan2.1's VAE encoder from a checkpoint folder (data/ckpts/lightwam/wan; the .pth "
        "converted with models/experimental/lightwam/wan-weights-convertor.py).");
    declareBoundaries(
        vae, { "inImage" }, { "tapConvIn", "tapDown0", "tapDown1", "tapDown2", "tapMiddle", "outLatent" });

    auto policy = nb::class_<lightwam::PolicyNet, vai::NeuralNet>(m, "LightWAMPolicyNet")
                      .def(
                          "__init__",
                          [](lightwam::PolicyNet* self,
                             vai::Dtype w_default_dtype,
                             vai::Dtype o_default_dtype,
                             std::optional<eva::Device> device) {
                              new (self) lightwam::PolicyNet(
                                  netConfig(w_default_dtype, o_default_dtype, device),
                                  lightwam::ModelConfig::get("libero_10"));
                          },
                          nb::arg("w_default_dtype") = vai::Dtype::Fp16,
                          nb::arg("o_default_dtype") = vai::Dtype::Fp16,
                          nb::arg("device") = nb::none(),
                          "Light-WAM from the latent to the action chunk: inLatent [16, 28, 56], "
                          "inContext [128, 4096] and inState [1, 8] to outActions [1, 32, 7].");
    policy.def(
        "load_weights",
        [](lightwam::PolicyNet& self, const std::string& dir) {
            ensureDirExists("LightWAMPolicyNet.load_weights", dir);
            nb::gil_scoped_release rel;   // parse + upload can take seconds
            lightwam::l1ziang::loadWeights(self, vai::Checkpoint(dir));
        },
        nb::arg("dir"),
        "Loads tools/convert_weights.py's output, e.g. data/ckpts/lightwam/l1ziang/libero_10.");
    declareBoundaries(policy,
                      {"inLatent", "inContext", "inState"},
                      {
                          "tapContext", "tapPatch", "tapBlock00", "tapBlock01", "tapBlock02", "tapBlock03",
                          "tapBlock04", "tapBlock05", "tapBlock06", "tapBlock07", "tapBlock08", "tapAdapter08",
                          "tapBlock09", "tapBlock10", "tapBlock11", "tapBlock12", "tapBlock13", "tapBlock14",
                          "tapBlock15", "tapBlock16", "tapAdapter16", "tapBlock17", "tapBlock18", "tapBlock19",
                          "tapBlock20", "tapBlock21", "tapBlock22", "tapBlock23", "tapBlock24", "tapAdapter24",
                          "tapPool0", "tapCompressed0", "tapPool1", "tapCompressed1", "tapPool2", "tapCompressed2",
                          "tapFused", "tapTrunk", "outActions"
                      });

    auto net = nb::class_<lightwam::Net, vai::NeuralNet>(m, "LightWAMNet")
                   .def(
                       "__init__",
                       [](lightwam::Net* self,
                          vai::Dtype w_default_dtype,
                          vai::Dtype o_default_dtype,
                          std::optional<eva::Device> device) {
                           new (self) lightwam::Net(netConfig(w_default_dtype, o_default_dtype, device),
                                                    lightwam::ModelConfig::get("libero_10"));
                       },
                       nb::arg("w_default_dtype") = vai::Dtype::Fp16,
                       nb::arg("o_default_dtype") = vai::Dtype::Fp16,
                       nb::arg("device") = nb::none(),
                       "Light-WAM from one observation to the action chunk: inImage [1, 3, 224, 448], "
                       "inContext [128, 4096] and inState [1, 8] to outActions [1, 32, 7].");
    net.def(
        "load_weights",
        [](lightwam::Net& self, const std::string& l1ziang_dir, const std::string& wan_dir) {
            ensureDirExists("LightWAMNet.load_weights", l1ziang_dir);
            ensureDirExists("LightWAMNet.load_weights", wan_dir);
            nb::gil_scoped_release rel;   // parse + upload can take seconds
            lightwam::wan::loadWeights(self, vai::Checkpoint(wan_dir));
            lightwam::l1ziang::loadWeights(self, vai::Checkpoint(l1ziang_dir));
        },
        nb::arg("l1ziang_dir"),
        nb::arg("wan_dir"),
        "Loads both checkpoints: tools/convert_weights.py's output (e.g. data/ckpts/lightwam/l1ziang/libero_10) "
        "and wan-weights-convertor.py's (data/ckpts/lightwam/wan).");
    declareBoundaries(net, { "inImage", "inContext", "inState" }, { "outActions" });
}

}   // namespace pyvai
