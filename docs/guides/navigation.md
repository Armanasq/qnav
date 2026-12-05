# Inertial navigation

**Audience:** users building position/velocity/attitude estimation from an
IMU plus aiding sensors. **Prerequisites:** [conventions](../conventions.md)
§1–2 (quaternions, frame labeling) and the
[estimator contracts](estimators.md). **Outcome:** you can construct a
15-state ESKF, choose its mechanization frame, fuse any of the fourteen
measurement models, and know which parts of the state your sensors actually
observe.

## State and frames

`qnav.nav.state.NavState` is immutable; propagation returns new states.

| Field | `frame="NED"` | `frame="ECEF"` |
|---|---|---|
| `q` | `q_nb` (NED ← body), scalar-first Hamilton | `q_eb` (ECEF ← body) |
| `v` | NED velocity [m/s] | ECEF velocity [m/s] |
| `p` | geodetic `[lat, lon, h]` [rad, rad, m], WGS-84 | `r_ecef` [m] |
| `bg`, `ba` | body-frame additive IMU biases [rad/s], [m/s²] | same |

Bias model: `omega_meas = omega + bg + noise`, `f_meas = f + ba + noise`;
both biases are random walks driven by the configured walk densities.

Construction validates unit norm, finiteness, latitude range, and frame
name; internal propagation uses a separately tested unchecked path, so the
validation cost is paid once at the boundary, not per sample.

## Mechanization

`qnav.nav.mechanization` holds the only strapdown propagation equations in
the library — the ESKF and preintegration are cross-checked against these
kernels by test rather than re-implementing them.

Per step (NED form; ECEF analogous with Earth rate about the z-axis):

```text
q_nb ← Exp_q(−(ω_ie + ω_en)·dt) ⊗ q_nb ⊗ Exp_q(ω_ib·dt)
v̇    = R(q_nb)·f_b + g(lat, h) − (2ω_ie + ω_en) × v
laṫ  = v_N/(M+h);  loṅ = v_E/((N+h)·cos lat);  ḣ = −v_D
```

with WGS-84 Somigliana gravity (free-air corrected), Earth rate `ω_ie`,
transport rate `ω_en`, and Coriolis. Integration order is documented in the
module: exact attitude exponential per step, first-order velocity,
trapezoidal position — O(dt²) local error, validated against closed-form
cases (static equilibrium, free fall, transport rate, NED/ECEF cross-check)
in `tests/test_nav.py`.

High-rate IMUs feeding a slower navigation update should accumulate samples
through `qnav.nav.accumulate_increments`, which applies second-order coning
and sculling corrections (validated against the analytic coning drift rate).

<figure markdown>
![Accumulated z-rotation under pure coning motion: naive sum vs corrected increments vs analytic rate](../assets/figures/coning_light.svg#only-light)
![Accumulated z-rotation under pure coning motion: naive sum vs corrected increments vs analytic rate](../assets/figures/coning_dark.svg#only-dark)
<figcaption>Pure coning motion (a = 0.01 rad at 50 Hz, sampled at 10 kHz): the true trajectory accumulates z-rotation at the analytic rate −a²Ω/2 even though the naive sum of angle increments stays near zero — energy the naive accumulation silently discards. accumulate_increments tracks the analytic line with its second-order coning term. Regenerate with docs/.visualization_sources/fig_coning.py.</figcaption>
</figure>


## The 15-state ESKF

Error state, ordering fixed:

```text
δx = [δθ (0:3), δv (3:6), δp (6:9), δbg (9:12), δba (12:15)]
```

`δθ` is the right/local attitude error (`q_true = q̂ ⊗ Exp(δθ)`), `δp` is in
meters in the navigation frame (converted through the meridian/transverse
radii on injection for geodetic states).

```python
import numpy as np
from qnav.attitude import quaternion as quat
from qnav.nav import NavEskf, NavState

f = NavEskf(
    NavState(q=quat.identity(), p=[np.deg2rad(45.0), 0.0, 100.0], frame="NED"),
    gyro_noise_density=0.002,     # rad/s/sqrt(Hz)
    accel_noise_density=0.02,     # m/s^2/sqrt(Hz)
    gyro_bias_walk=1e-6, accel_bias_walk=1e-5,
)
f.predict(np.array([0.01, 0.0, 0.0]),          # gyro [rad/s]
          np.array([0.0, 0.0, -9.806]),        # specific force [m/s^2]
          dt=0.01)
f.update_position([np.deg2rad(45.0), 0.0, 100.0], sigma=2.0)
print(f.position_std, f.velocity_std, f.health.name)
```

Documented approximation: Earth-rate and transport-rate terms are kept in
the nominal mechanization but omitted from the error Jacobian `F` — an
O(Ω·dt) ≈ 7e-7 per-10 ms contribution, below MEMS/tactical gyro noise. Do
not use this filter to align a navigation-grade INS by gyrocompassing.

## Measurement models

Models live in `qnav.nav.measurements` and never touch the estimator;
`NavEskf.update_measurement(model, value, sigma)` runs any of them through
the shared gated kernel, so gating, robust losses, quarantine, and
`UpdateResult` reporting are uniform. Every Jacobian is verified against
finite differences of the filter's own error injection in
`tests/test_measurements.py`.

| Model | Value (units) | Observes | Notes |
|---|---|---|---|
| `GnssPosition(lever_arm)` | NED: `[lat, lon, h]`; ECEF: meters | δp; δθ through the lever arm | antenna position `p + R·l` |
| `GnssVelocity(lever_arm)` | nav-frame m/s | δv; δθ via `ω × l` (needs `omega_ib_b`) | |
| `BaroAltitude(bias)` | ellipsoidal altitude m | vertical channel | NED only; the standard vertical-channel fix |
| `RangefinderHeight(ground_elevation)` | slant range m | vertical channel; δθ via tilt compensation | raises above `max_tilt` |
| `ExternalAttitude()` | `q_nav_body` | δθ (exact inverse-left-Jacobian linearization) | |
| `ExternalPose()` | `(q, position)` | δθ + δp | |
| `ExternalVelocityBody()` | body-frame m/s | δv; δθ only while moving | visual odometry / DVL |
| `WheelSpeed()` | scalar m/s, body x | forward δv component | slip appears as outliers — gate |
| `NonholonomicConstraint()` | none (pseudo-measurement) | lateral/vertical body velocity | invalid during side slip — gate |
| `ZuptVelocity()` | none | δv at standstill | apply only when a standstill detector fires |
| `ZaruGyroBias()` | raw gyro rad/s | δbg directly | standstill only |
| `UwbRange(anchor)` | range m | one direction of δp per anchor | NLOS bias is one-sided — screen upstream |
| `MagYaw()` | yaw rad | yaw (and, with motion, yaw-axis δbg) | restores the unobservable heading channel |
| `DualAntennaHeading()` | yaw rad | yaw | magnetically immune `MagYaw` |

### Observability, plainly

With position/velocity aiding on a static vehicle: δp, δv, tilt, and the
tilt-axis gyro biases converge; **yaw and the yaw-axis gyro bias do not** —
add `MagYaw`, `DualAntennaHeading`, or motion. The estimator reports this
condition itself: `health` returns `UNOBSERVABLE` when every recently fused
direction is collinear.

<figure markdown>
![Tilt and heading error over a real recording, with and without magnetometer aiding](../assets/figures/replay_error_light.svg#only-light)
![Tilt and heading error over a real recording, with and without magnetometer aiding](../assets/figures/replay_error_dark.svg#only-dark)
<figcaption>The same unobservability on real data (40 s RepoIMU trial,
ESKF, gravity aiding every sample): tilt error stays below half a degree in
both configurations because gravity observes it, while heading drifts
without bound until a magnetometer supplies the missing direction. Heading
drift is physics, not filter failure — design the sensor set for it.
</figcaption>
</figure>

## Preintegration

`qnav.nav.preintegration.ImuPreintegration` accumulates gravity-free,
body-frame relative motion between two times (Forster-style, on-manifold):
delta rotation/velocity/position, first-order bias Jacobians with a
`corrected(bg, ba)` re-linearization, a 9×9 covariance over `[δθ, δv, δp]`,
and the interval length.

```python
import numpy as np
from qnav.nav import ImuPreintegration

pre = ImuPreintegration(gyro_noise_density=0.002, accel_noise_density=0.02)
for _ in range(100):
    pre.integrate(np.array([0.1, 0.0, 0.0]), np.array([0.0, 0.0, -9.81]), 0.005)
summary = pre.result()
dR, dv, dp = summary.corrected(bg=np.array([1e-3, 0, 0]), ba=np.zeros(3))
assert abs(summary.dt_total - 0.5) < 1e-9    # accumulated float dt
```

Cross-consistency is enforced by test: bit-exact against per-sample
recursion of the defining equations, bounded against the full NED
mechanization, finite-difference-verified bias Jacobians, Monte-Carlo NEES
on the covariance. Re-integrate when the linearization-point bias moves far
from `bg_ref`/`ba_ref` — `corrected` is a first-order expansion.

## Failure modes to design for

- **Vertical channel**: unaided INS altitude diverges; fuse `BaroAltitude`
  or `RangefinderHeight`.
- **Heading**: see observability above. A heading gap does not show up as a
  residual — it shows up as `UNOBSERVABLE` health and growing yaw variance.
- **Constraint misuse**: `ZuptVelocity`/`NonholonomicConstraint` applied
  during motion corrupt the state faster than they help at rest; drive them
  from a detector (`qnav.calibration.detect_static_intervals`) and gate.
