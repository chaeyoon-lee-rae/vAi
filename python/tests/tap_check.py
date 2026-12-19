"""check_taps(), the reference check the Light-WAM net tests call.

A test net exposes intermediate values as extra outputs named tap* (inputs in*,
the final value out*). The reference file holds the original PyTorch model's values
at the same points, under the same names or under names mapped to them. check_taps()
compares them in execution order and fails at the first tap off the reference, so a
mismatch points at the stage that introduced it.

A tap passes when its relative error, max |got - want| over max |want|, is finite and
within the tap's limit, as models/experimental/lightwam/demo.cpp judges it.
"""

import json
import struct

import numpy as np

import pyvai


def write_safetensors(path, tensors):
    """A minimal safetensors file of float32 tensors."""
    header, offset, blobs = {}, 0, []
    for name, array in tensors.items():
        blob = np.ascontiguousarray(array, dtype=np.float32).tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)
        blobs.append(blob)
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def load_reference(path, names=None):
    """{net name: float64 array} from a safetensors file.

    names  {net name: file key} when the file keys differ from the net's names,
           e.g. {"outLatent": "vae.latent"} for a reference dump.
    """
    weights = pyvai.Weights(path)
    names = names or {key: key for key in weights.keys()}
    return {net: weights[key].to_numpy().astype(np.float64) for net, key in names.items()}


def measure(got, want):
    """got against want: finite, max_abs, rmse, rel (max_abs over max |want|) and cos.

    The shapes may differ in size-1 axes only ([16, 28, 56] against [1, 16, 1, 28, 56]).
    """
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    if got.shape != want.shape:
        if np.squeeze(got).shape != np.squeeze(want).shape:
            raise ValueError(f"shape {got.shape} does not match the reference's {want.shape}")
        got = got.reshape(want.shape)
    diff = np.abs(got - want)
    norms = np.linalg.norm(got) * np.linalg.norm(want)
    return {
        "got": got,
        "want": want,
        "finite": bool(np.isfinite(got).all()),
        "max_abs": float(diff.max()),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "rel": float(diff.max() / max(np.abs(want).max(), 1e-12)),
        "cos": float(got.ravel() @ want.ravel() / norms) if norms > 0 else float("nan"),
    }


def passes(m, limit):
    """The relative error is finite and at most limit."""
    return m["finite"] and np.isfinite(m["rel"]) and m["rel"] <= limit


def check_taps(got, want, order, limits):
    """Compare the net's outputs with the reference in execution order.

    got     {name: Tensor or array}, the net's outputs
    want    {name: array}, from load_reference()
    order   the names to check, in execution order
    limits  {name: the largest relative error that passes}

    Prints one row per name, then fails naming the first tap off the reference.
    """
    print(f"\n{'tap':16s} {'max_abs':>9s} {'rmse':>9s} {'rel':>9s} {'cos':>10s} {'limit':>9s}")
    first_fail = None
    for name in order:
        value = got[name]
        m = measure(value.to_numpy() if hasattr(value, "to_numpy") else value, want[name])
        ok = passes(m, limits[name])
        print(
            f"{name:16s} {m['max_abs']:9.2e} {m['rmse']:9.2e} {m['rel']:9.2e} {m['cos']:10.6f}"
            f" {limits[name]:9.1e}  {'pass' if ok else 'FAIL'}"
        )
        if not ok and first_fail is None:
            first_fail = name
    assert first_fail is None, f"first tap off the reference: {first_fail}"
