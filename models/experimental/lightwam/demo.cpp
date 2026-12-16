/*=============================================================================
  Written by   hrchung
  Task         Light-WAM — runs the stages built so far on one reference dump's
               inputs and compares every output with the PyTorch FP32 values.
  Assets       data/ckpts/lightwam/l1ziang/libero_10/model.safetensors
                 from  tools/convert_weights.py (see l1ziang-weights.h)
               <dump>/tensors.safetensors
                 from  the original Light-WAM run at FP32 on one LIBERO observation
=============================================================================*/

#include "l1ziang-weights.h"
#include "net.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace vai;
namespace lightwam = model::experimental::lightwam;


/////////////////////////////////////////////////////////////////////////////////////////
// Reference comparison - relative error is max |got - want| over max |want|
/////////////////////////////////////////////////////////////////////////////////////////
std::vector<float> toFloats(Tensor& t)
{
    std::vector<float> out(t.numElements());
    if (t.dtype() == Dtype::Fp32)
        std::copy_n(t.getData<float>(), out.size(), out.data());
    else
        convertDtype(t.getData<uint16_t>(), t.dtype(), out.data(), Dtype::Fp32, out.size());
    return out;
}

bool compare(const char* name, Tensor& got, const Checkpoint& dump, const std::string& key, double limit)
{
    Tensor wantTen(dump[key], Dtype::Fp32);
    const std::vector<float> g = toFloats(got), w = toFloats(wantTen);
    if (g.size() != w.size())
    {
        printf("  FAIL  %-28s %zu values, the reference has %zu\n", name, g.size(), w.size());
        return false;
    }
    double maxAbs = 0, maxRef = 0, dot = 0, gg = 0, ww = 0;
    for (size_t i = 0; i < g.size(); ++i)
    {
        maxAbs = std::max(maxAbs, double(std::fabs(g[i] - w[i])));
        maxRef = std::max(maxRef, double(std::fabs(w[i])));
        dot += double(g[i]) * w[i], gg += double(g[i]) * g[i], ww += double(w[i]) * w[i];
    }
    const double rel = maxAbs / std::max(maxRef, 1e-12), cosine = dot / std::sqrt(gg * ww);
    const bool ok = rel <= limit && std::isfinite(rel);
    printf("  %s  %-28s max_abs %.2e  rel %.2e  cos %.8f  (limit %.1e)\n",
           ok ? "PASS" : "FAIL", name, maxAbs, rel, cosine, limit);
    return ok;
}


int main(int argc, char** argv)
{
    if (argc < 2)
    {
        printf("usage: %s <dump directory>   (a reference dump, FP32)\n", argv[0]);
        return 2;
    }
    const Checkpoint dump(argv[1]);

    constexpr auto modelCfg = lightwam::ModelConfig::get("libero_10");
    lightwam::Net net({ .wDefaultDtype = Dtype::Fp16, .oDefaultDtype = Dtype::Fp16 }, modelCfg);
    loadWeights<"l1ziang">(net);

    // The dump keeps the batch axis; the net takes one observation.
    Tensor text = Tensor(dump["input.context_text"], Dtype::Fp16).reshape({ modelCfg.textLen, modelCfg.textDim });
    Tensor state = Tensor(dump["input.proprio"], Dtype::Fp16).reshape({ 1, modelCfg.stateDim });

    // Same input twice: the second run replays the recorded commands and must match bit for bit.
    Tensor context, again;
    net({ { "inContext", text }, { "inState", state } }, { { "outContext", &context } });
    net({ { "inContext", text }, { "inState", state } }, { { "outContext", &again } });

    printf("\nLight-WAM vs the PyTorch FP32 dump (FP16 weights and activations)\n");
    // Each stage's limit is the original's own BF16-vs-FP32 drift there, worst of the 10 LIBERO-10
    // dumps (summarize_dumps.py's bf16_floor rel_max).
    bool ok = compare("context  [129, 1536]", context, dump, "dit.context", 6.5e-3);
    const std::vector<float> a = toFloats(context), b = toFloats(again);
    const bool same = a == b;
    printf("  %s  second run identical\n", same ? "PASS" : "FAIL");
    return ok && same ? 0 : 1;
}
