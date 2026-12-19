import numpy as np
import pytest
import torch
import torch.nn.functional as F
from node_check import TRANS, check_node

import pyvai
from pyvai._pyvai import model_nodes

lightwam = model_nodes.lightwam


def rms_norm(in0, scale):
    """Wan's RMS_norm: the channel axis to unit length, then sqrt(C) * gamma."""
    c = in0.shape[-3]
    return F.normalize(in0, dim=-3) * c**0.5 * scale.view(c, 1, 1)


@pytest.mark.parametrize("channels", [1, 96])
def test_channel_rms_norm(channels):
    check_node(
        lambda: lightwam.ChannelRmsNormNode(eps=1e-12),
        {"in0": (channels, 14, 30)},
        rms_norm,
        params={"scale": (channels,)},
        alt_inputs={"in0": (channels, 9, 15)},
    )


def test_channel_rms_norm_batched_silu():
    check_node(
        lambda: lightwam.ChannelRmsNormNode(eps=1e-12, act_type=pyvai.ActType.SILU),
        {"in0": (2, 8, 6, 10)},
        lambda in0, scale: F.silu(rms_norm(in0, scale)),
        params={"scale": (8,)},
        tol=TRANS,
        alt_inputs={"in0": (3, 8, 5, 7)},
    )


def test_channel_rms_norm_eps():
    check_node(
        lambda: lightwam.ChannelRmsNormNode(eps=0.5),
        {"in0": (16, 4, 4)},
        lambda in0, scale: (
            in0 * torch.rsqrt(in0.pow(2).mean(0, keepdim=True) + 0.5) * scale.view(16, 1, 1)
        ),
        params={"scale": (16,)},
    )


@pytest.mark.parametrize("positions", [1, 64, 65])
def test_channel_rms_norm_workgroup_edges(positions):
    """One position, one full workgroup and one position past it."""
    check_node(
        lambda: lightwam.ChannelRmsNormNode(eps=1e-12),
        {"in0": (3, 1, positions)},
        rms_norm,
        params={"scale": (3,)},
    )


@pytest.mark.parametrize("width", [8, 7])
def test_channel_rms_norm_fp16(width):
    """Fp16 throughout, on values whose squares fp16 cannot hold."""
    f16 = pyvai.Dtype.F16

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__(w_default_dtype=f16, o_default_dtype=f16)
            self.norm = lightwam.ChannelRmsNormNode(eps=1e-12)
            self.input("in0") - self.norm - self.output("out0", f16)

    rng = np.random.default_rng(0)
    in0 = (400.0 * rng.standard_normal((32, 5, width))).astype(np.float16).astype(np.float32)
    scale = rng.standard_normal(32).astype(np.float16).astype(np.float32)
    net = Net()
    net.norm["scale"] = pyvai.Tensor.from_numpy(scale, dtype=f16)
    got = net(pyvai.Tensor.from_numpy(in0, dtype=f16)).to_numpy()

    want = rms_norm(torch.from_numpy(in0).double(), torch.from_numpy(scale).double()).numpy()
    # The inputs are fp16 already, so writing out0 is the one rounding left. Vulkan lets a device
    # truncate there (NVIDIA does): up to one fp16 ulp, 2^-10.
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-6)
