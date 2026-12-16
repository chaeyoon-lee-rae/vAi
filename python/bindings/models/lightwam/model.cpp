#include "python/bindings/models/models.h"
#include "models/experimental/lightwam/policy-net.h"
#include "models/experimental/lightwam/vae-net.h"
#include <optional>


namespace pyvai {

namespace lightwam = ::model::experimental::lightwam;   // the bindings' short name for it

void bindLightWAM(nb::module_& m)
{
    auto vae = nb::class_<lightwam::VaeNet, vai::NeuralNet>(m, "LightWAMVaeNet")
                   .def(
                       "__init__",
                       [](lightwam::VaeNet* self,
                          vai::Dtype w_default_dtype,
                          vai::Dtype o_default_dtype,
                          std::optional<eva::Device> device) {
                           new (self) lightwam::VaeNet(
                               netConfig(w_default_dtype, o_default_dtype, device),
                               lightwam::ModelConfig::get("libero_10"));
                       },
                       nb::arg("w_default_dtype") = vai::Dtype::Fp16,
                       nb::arg("o_default_dtype") = vai::Dtype::Fp16,
                       nb::arg("device") = nb::none(),
                       "Light-WAM's VAE encoder alone: inImage [1, 3, 224, 448] to outLatent [16, 28, 56].");
    declareBoundaries(vae, {"inImage"}, {"outLatent"});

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
    declareBoundaries(policy, {"inLatent", "inContext", "inState"}, {"tapContext", "outActions"});
}

}   // namespace pyvai
