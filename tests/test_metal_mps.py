import numpy as np
import pytest

from lemma import core, metal


_MSL_RELU_ADD = """
#include <metal_stdlib>
using namespace metal;

kernel void y(
    device float* out [[buffer(0)]],
    const device float* x [[buffer(1)]],
    const device float* b [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= 16) return;
    float v = x[i] + b[i];
    out[i] = fmax(v, 0.0f);
}
"""


def test_msl_lifts_to_lemma_core_ir() -> None:
    inputs = [core.Input("x", (16,)), core.Input("b", (16,))]
    spec = core.Program(
        inputs,
        [core.Def("y", ("i",), (16,), core.Fn("relu", core.Add(core.Read("x", (core.IVar("i"),)), core.Read("b", (core.IVar("i"),)))))],
        ["y"],
    )
    prog = metal.lift_metal(_MSL_RELU_ADD, spec)
    assert prog.outputs == ["y"]
    spec_text = prog.text()
    assert "y[" in spec_text
    assert "x[" in spec_text
    assert "b[" in spec_text


@pytest.mark.skipif(not metal.available(), reason="Apple Silicon MPS Metal compiler not available")
def test_metal_kernel_runs_on_apple_silicon_gpu() -> None:
    kernel = metal.compile_metal(_MSL_RELU_ADD, "y")
    rng = np.random.default_rng(42)
    x = rng.standard_normal(16).astype(np.float32)
    b = rng.standard_normal(16).astype(np.float32)
    got = kernel(x, b, out_shape=(16,), threads=16)
    expected = np.maximum(x + b, 0.0)
    assert np.allclose(got, expected, atol=1e-6)
