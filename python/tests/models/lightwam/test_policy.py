import json

import numpy as np
import pytest

import pyvai
from tap_check import check_taps, load_reference

NUM_BLOCKS = 25
ADAPTERS = (8, 16, 24)
INPUTS = ("inLatent", "inContext", "inState")
TAPS = ["tapContext", "tapPatch"]
for _i in range(NUM_BLOCKS):
    TAPS.append(f"tapBlock{_i:02d}")
    if _i in ADAPTERS:
        TAPS.append(f"tapAdapter{_i:02d}")
for _l in range(len(ADAPTERS)):
    TAPS += [f"tapPool{_l}", f"tapCompressed{_l}"]
TAPS += ["tapFused", "tapTrunk"]

# Every output, in execution order, against the reference.
BUILT = [*TAPS, "outActions"]

# Weights and activations in fp32: fp16 weights crash NVIDIA's shader compiler on SM 12.0 for
# several of the model's Linear shapes since the Linear changes after 4261cb8.
DTYPE = pyvai.Dtype.F32


def test_policy_net_builds():
    cls = pyvai._pyvai.LightWAMPolicyNet
    assert cls._pyvai_io == (INPUTS, (*TAPS, "outActions"))
    cls()


@pytest.fixture(scope="module")
def policy(ckpt_dir):
    net = pyvai._pyvai.LightWAMPolicyNet(w_default_dtype=DTYPE, o_default_dtype=DTYPE)
    net.load_weights(str(ckpt_dir / "l1ziang" / "libero_10"))
    return net


def _observations(golden_dir):
    obs = sorted(d for d in golden_dir.iterdir() if (d / "policy.fp32.safetensors").is_file())
    if not obs:
        pytest.skip(f"no <observation>/policy.fp32.safetensors under {golden_dir}")
    return obs


def _limits(golden_dir):
    """The original's own BF16-vs-FP32 drift per output, worst over the observations."""
    return json.loads((golden_dir / "policy.limits.json").read_text())["rel_max"]


def _run(net, want):
    inputs = {name: pyvai.Tensor.from_numpy(want[name].astype(np.float32), DTYPE) for name in INPUTS}
    return net(**inputs)


def test_policy_matches_reference(policy, golden_dir):
    limits = _limits(golden_dir)
    for obs in _observations(golden_dir):
        print(f"\n{obs.name}")
        want = load_reference(str(obs / "policy.fp32.safetensors"))
        check_taps(_run(policy, want), want, BUILT, limits)


def test_policy_repeats_bit_for_bit(policy, golden_dir):
    want = load_reference(str(_observations(golden_dir)[0] / "policy.fp32.safetensors"))
    first = {k: v.to_numpy() for k, v in _run(policy, want).items()}
    again = {k: v.to_numpy() for k, v in _run(policy, want).items()}
    for name in BUILT:
        np.testing.assert_array_equal(again[name], first[name], err_msg=name)
