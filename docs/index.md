---
hide:
  - navigation
  - toc
---

<div class="gk-hero" markdown>
<div class="gk-hero-grid" markdown>
<div markdown>
<div class="gk-kicker">attitude · navigation · sensor fusion</div>

# Convention-safe navigation math <span class="gk-accent">for Python.</span>

<p class="gk-lead">qnav treats convention ambiguity — the silent bug class of
navigation software — as a correctness property, and requires estimators to
report what they did: every measurement update produces a typed record of
acceptance, innovation, NIS, and rejection reason; every filter can be
snapshotted, restored, and health-graded.</p>

<div class="gk-actions">
  <a class="gk-primary" href="getting_started/">Get started</a>
  <a href="guides/navigation/">Navigation guide</a>
  <a href="api/quaternion/">API reference</a>
</div>
</div>

<div class="gk-panel" markdown>
<div class="gk-panel-bar">gated ESKF in eight lines</div>

```python
import numpy as np
from qnav.filters import Eskf, GatePolicy

f = Eskf(gyro_noise_density=0.005,
         gyro_bias_walk=1e-5, nav_frame="NED",
         gate=GatePolicy(confidence=0.997))
f.predict(np.array([0.01, 0.0, 0.0]), dt=0.01)
f.update_gravity(np.array([0.0, 0.0, -9.81]),
                 sigma=0.02)
assert f.last_update.accepted
assert f.health.name == "HEALTHY"
```

</div>
</div>

<div class="gk-facts">
  <div><div class="gk-num">789</div><div class="gk-cap">tests, all passing</div></div>
  <div><div class="gk-num">52 / 52</div><div class="gk-cap">real-data trials, deployable</div></div>
  <div><div class="gk-num">0.24°</div><div class="gk-cap">tilt RMSE, RepoIMU fixture</div></div>
  <div><div class="gk-num">7.7×</div><div class="gk-cap">real time at 1 kHz, one core</div></div>
  <div><div class="gk-num">1</div><div class="gk-cap">runtime dependency: NumPy</div></div>
</div>
</div>

## The convention problem

Attitude math has no agreed standard. Hamilton and JPL quaternions differ
by conjugation. Active and passive DCMs transpose each other. ZYX and XYZ
Euler angles produce different rotations from the same numbers. These
mismatches raise no runtime error; they surface as drift, far from the
line that caused them.

qnav removes the ambiguity structurally:

- Every rotation is labeled `q_AB`: source frame B, target frame A.
- Frame transforms carry source/target as data, checked at composition.
- JPL quaternions, scalar-last layout, and extrinsic Euler conventions are
  reachable only through explicitly named bridge functions.
- Failure modes are typed (`FrameMismatchError`, `GimbalLockWarning`) and
  deterministic.

The normative rules live in [Conventions](conventions.md); every module,
test, and document conforms to them.

## What is here

<div class="grid cards" markdown>

-   **Attitude math**

    SO(3) as a Lie group: quaternion algebra, DCM, rotation vector, MRP;
    conversions, Jacobians, kinematics, and integrators with documented
    order of accuracy.

    [:octicons-arrow-right-24: Quaternions](math/quaternions.md) · [:octicons-arrow-right-24: SO(3)](math/so3.md)

-   **Coordinate frames**

    Typed transforms with runtime frame checks; WGS-84 geodesy (Somigliana
    gravity, Bowring ECEF conversion); NED/ENU/ECEF/ECI, FRD/FLU,
    REP-103, aerospace stability and wind frames; frame graph with path
    composition.

    [:octicons-arrow-right-24: Frames](math/frames.md)

-   **Attitude determination**

    Wahba-problem solvers — TRIAD, Davenport, QUEST, SVD, OLEQ, FLAE —
    plus closed-form accelerometer/magnetometer solvers (SAAM, FAMC, FQA).

    [:octicons-arrow-right-24: Determination](math/attitude_determination.md)

-   **Estimators**

    Ten attitude filters, a left-invariant EKF, and a 15-state navigation
    ESKF — one shared update kernel, one contract system: gating, robust
    losses, quarantine, snapshots, health.

    [:octicons-arrow-right-24: Contracts & robustness](guides/estimators.md) · [:octicons-arrow-right-24: Filtering math](math/filtering.md)

-   **Inertial navigation**

    NED/ECEF strapdown mechanization (Earth rate, transport, Coriolis,
    Somigliana gravity), coning/sculling, fourteen measurement models with
    finite-difference-verified Jacobians, Forster-style IMU preintegration.

    [:octicons-arrow-right-24: Navigation guide](guides/navigation.md)

-   **Sensor timing**

    A fusion pipeline for asynchronous streams: variable rates, duplicates,
    gaps, clock discontinuities, and delayed measurements replayed
    bit-exactly against in-order processing.

    [:octicons-arrow-right-24: Timing guide](guides/timing.md)

-   **Sensors and calibration**

    IMU noise models, Allan variance, magnetometer ellipsoid and
    accelerometer calibration, plus observability-graded estimation of time
    offsets, temperature bias models, and lever arms — each with covariance
    and an excitation verdict.

    [:octicons-arrow-right-24: Sensors](api/sensors.md) · [:octicons-arrow-right-24: Calibration](api/calibration.md)

-   **Validation on real data**

    Benchmark-dataset loaders with mechanical convention verification,
    heading-aligned replay metrics, an estimator comparison harness, and
    committed evaluation artifacts with oracle information labeled.

    [:octicons-arrow-right-24: Validation guide](guides/validation.md)

-   **Interop**

    SciPy rotation bridge, CSV/pandas loaders, and ONNX inference for the
    TG-DCM learned attitude network — all behind optional extras.

    [:octicons-arrow-right-24: Interop guide](guides/interop.md)

</div>

## Quick start

```bash
pip install qnav
```

```python
import numpy as np
from qnav.filters import Eskf, GatePolicy

# 6-state ESKF: attitude + gyro bias, covariance on the right/local tangent,
# chi-square innovation gating opt-in via GatePolicy
f = Eskf(gyro_noise_density=0.005, gyro_bias_walk=1e-5,
         nav_frame="NED", gate=GatePolicy(confidence=0.997))

rng = np.random.default_rng(0)
m_nav = np.array([0.3, 0.0, 0.5])           # local magnetic field, NED
for _ in range(200):                        # static body, noisy sensors
    gyro = 0.005 * rng.standard_normal(3)
    accel = np.array([0.0, 0.0, -9.81]) + 0.05 * rng.standard_normal(3)
    mag = m_nav + 0.02 * rng.standard_normal(3)
    f.predict(gyro, dt=0.01)
    f.update_gravity(accel, sigma=0.02)
    f.update_magnetometer(m_nav, mag, sigma=0.02)

print("attitude 1-sigma [deg]:", np.rad2deg(f.attitude_std))
print("last update accepted:", f.last_update.accepted, "| health:", f.health.name)
```

Position and velocity estimation: start from the
[navigation guide](guides/navigation.md).

## Design rules

**Everything explicit.** No global configuration, no
`set_convention(...)`. The convention is part of the call or the
constructor.

**Fail loudly.** Mismatched frames raise `FrameMismatchError`; gimbal-lock
regions warn; zero-norm measurements raise `ValueError`; degraded
estimators say so through `health` rather than hiding it.

**Traceable.** Non-trivial formulas cite a source in the
[formula catalog](math/formula_catalog.md); measured performance claims
carry their environment record; validation numbers state whether oracle
information was used.

**Vectorized, NumPy-only core.** All public functions accept leading batch
dimensions; the core has one runtime dependency. SciPy, pandas, h5py, and
onnxruntime sit behind extras.

**Stability is labeled.** The attitude/frames/determination/metrics core is
stable under the deprecation policy; the navigation stack, estimator
system, interop, and validation tooling are provisional. The
machine-readable manifest (`api_manifest.json`) is compared in CI.
