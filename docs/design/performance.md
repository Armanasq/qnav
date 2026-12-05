# Performance

qnav is not a numerics performance library. It is a correctness library. But correctness should not require sacrifice in performance for typical workloads, and the design supports efficient use.

## Batched operations

The single most important performance feature is batch vectorization. Processing 1000 quaternions should take the same number of Python calls as processing 1:

```python
# Do this — one call, one NumPy kernel
qs_rotated = quat.rotate_vector(q_batch, v_batch)   # q_batch: (1000, 4), v_batch: (1000, 3)

# Not this — 1000 Python function calls
for q, v in zip(q_batch, v_batch):
    v_rot = quat.rotate_vector(q, v)
```

All qnav functions support arbitrary leading batch dimensions through NumPy broadcasting. The key patterns internally are `[..., :]` indexing, `np.linalg.norm(x, axis=-1)`, and `np.cross(a, b)` (which broadcasts natively).

## Memory layout

qnav uses **float64** throughout. This matches NumPy's default and avoids silent precision loss from mixed-precision arithmetic. For embedded targets where float32 is required, cast at the boundary and be aware that some operations (quaternion log near θ = 0, SO(3) Jacobians near singular points) will accumulate error faster in float32.

Arrays are row-major (C order), which is NumPy's default. For matrix chains `A @ B @ C`, the cost is dominated by the matrix multiplications, not the layout.

## Avoid repeated conversions

Converting between representations has cost. Profile before optimizing, but common anti-patterns:

```python
# Inefficient: converts to DCM on every update
for omega in gyro_stream:
    R = dcm.from_quaternion(f.q)
    # ... use R
    f.predict(omega, dt)

# Better: convert once per display or output step
# The filter state is a quaternion; use rotate_vector/rotate_frame directly
v_body = quat.rotate_frame(f.q, v_nav)   # no DCM needed
```

## Filter loop

The ESKF predict step is the hot path in a real-time loop. At 1 kHz with `gyro_bias_walk=0` (no bias drift), the predict step is:

1. One quaternion multiplication (`quat.mul`)
2. One SO(3) exponential (`so3.exp`) — 3×3 Rodrigues
3. One SO(3) right Jacobian (`so3.right_jacobian`) — 3×3 closed form
4. One 6×6 matrix multiplication (`F @ P @ F.T + Qd`)

All of these are O(1) operations on small fixed-size arrays. At 1 kHz, the predict step takes ~10 µs on a modern laptop. The update step (3×3 system solve) adds ~5 µs. These numbers are well within real-time budget for most platforms.

## The O(N²) bottleneck in SO(3) log

The `so3.log` function has a Python loop over the batch dimension. This is a known limitation and a deliberate trade-off: the three-branch logic (small angle, generic, near-π) is difficult to vectorize cleanly in pure NumPy without introducing masked operations that are harder to read and test.

For batch sizes up to ~1000, the Python loop stays under 1 ms. For larger batches in offline processing, consider:

```python
# Vectorized alternative for the generic branch only (no near-pi handling):
tr = np.trace(R_batch, axis1=-2, axis2=-1)
theta = np.arccos(np.clip((tr - 1) / 2, -1, 1))
skew = R_batch - R_batch.swapaxes(-1, -2)
phi = (theta / (2 * np.sin(theta + 1e-300)))[..., None, None] * skew
result = np.stack([phi[..., 2, 1], phi[..., 0, 2], phi[..., 1, 0]], axis=-1)
```

This misses the near-π branch; use only when you can guarantee angles < 170°.

## Benchmark runner

```python
from qnav.validation.benchmark_runner import run_benchmarks
results = run_benchmarks()
```

This runs timing benchmarks for:

- Quaternion multiply, rotate, log, exp (batch sizes 1, 100, 10000)
- SO(3) exp, log, Jacobians
- ESKF predict + update cycle
- QUEST solver (2-vector and N-vector)
- Magnetometer ellipsoid fit

Results are printed as a table. There are no performance regression tests in CI — performance is hardware-dependent and not the primary contract.

## Pure NumPy means no JIT

qnav has no Numba, Cython, or C extensions. This keeps the installation trivial and the code auditable.

For applications where the filter runs faster than Python can call NumPy, the recommended path is to use qnav's **tested reference implementations** to validate a Cython or C++ reimplementation, rather than running qnav in the hot loop. The test suite is designed to support this: every algorithm has reference cases that can be used as acceptance criteria.

## Measured baselines

Reproducible suite: `python benchmarks/run_benchmarks.py` (writes
`benchmarks/results.json` including the full environment record — CPU,
architecture, OS, Python, NumPy, BLAS backend, thread count, warm-up and
repeat counts, commit SHA). Numbers quoted without that context are not
comparable; do not copy them into marketing text.

Reference measurement (i9-13980HX, Linux, Python 3.10, NumPy 1.26/OpenBLAS,
commit `709e50b`; median of repeats):

| benchmark | median | per item |
|---|---|---|
| quaternion multiply, batch 100 k | 6.7 ms | 67 ns |
| SO(3) exp, batch 100 k | 20.9 ms | 209 ns |
| QUEST solve (2 obs) | — | 60 µs |
| attitude ESKF predict + gravity update | — | 235 µs/step |
| 15-state NavEskf predict | — | 259 µs/step |
| IMU preintegration step | — | 135 µs |
| NavEskf 10 s replay @ 1 kHz | 2.60 s | 3.8× real time |

Conclusion recorded for the native-acceleration policy: the pure-NumPy
15-state ESKF sustains 1 kHz IMU replay at ~3.8× real time on a laptop CPU.
No measured workload currently fails its latency target, so no C++/Rust
kernel is justified yet (see the policy above: profile first, accelerate
only proven bottlenecks).

## Single-sample kernels (measured optimization, same machine/commit family)

Profiling the estimator steps showed the cost was NumPy *dispatch overhead*
on single 3-vectors/quaternions — `np.cross` spends ~3x its arithmetic in
`moveaxis`, and the batch-general `quat.mul`/`exp` pay broadcasting machinery
per call. `qnav/attitude/_scalar.py` provides the same mathematics specialized
to single samples (conformance-tested against the reference batch
implementations, which remain the source of truth), used only inside the
estimator inner loops. Measured medians before → after:

| benchmark | before | after | speedup |
|---|---|---|---|
| Eskf.predict ×1000 | 93.7 ms | 34.5 ms | 2.7× |
| Eskf predict + gravity update ×1000 | 235 ms | 148 ms | 1.6× |
| NavEskf.predict ×1000 | 259 ms | 116 ms | 2.2× |
| ImuPreintegration.integrate ×1000 | 135 ms | 72 ms | 1.9× |
| NavEskf 10 s replay @ 1 kHz | 2.60 s (3.8× RT) | 1.30 s (**7.7× RT**) | 2.0× |
| NavEskf 60 s covariance propagation | 1.57 s | 0.69 s | 2.3× |

Also in this pass (accuracy, not just speed): the `(1 − cos θ)/θ²`
coefficient in `so3.exp` / `left_jacobian` / the single-sample kernels now uses the
cancellation-free identity `2·sin²(θ/2)/θ²` (the naive difference lost up to
~10% relative accuracy just above the 1e-8 series switch); covariance
propagation and Joseph updates re-symmetrize `P` each step; the Kalman gain
is solved as a linear system instead of forming `S⁻¹`. The batch `so3.exp`
pays ~55 ns/item extra for the stable coefficient — accepted deliberately.


<figure markdown>
![Median per-operation cost of the estimator hot paths](../assets/figures/solver_bench_light.svg#only-light)
![Median per-operation cost of the estimator hot paths](../assets/figures/solver_bench_dark.svg#only-dark)
<figcaption>Median per-operation cost from the committed micro-benchmark artifact (benchmarks/results.json; environment in the title). Batched SO(3)/quaternion kernels run at nanoseconds per item; full ESKF steps — propagation plus gated update — stay near a hundred microseconds, which is the 7.7× real-time headroom at 1 kHz quoted above. Regenerate with docs/.visualization_sources/fig_solver_bench.py.</figcaption>
</figure>

Native acceleration remains unjustified: the tuned NumPy stack now clears
1 kHz with 7.7× headroom on a laptop core.
