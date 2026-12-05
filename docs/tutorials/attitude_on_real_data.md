# Tutorial: attitude estimation on a real recording

**Objective:** run the ESKF over a real IMU recording with optical ground
truth, read the metrics correctly, and use the filter's own diagnostics to
judge the run. **Prerequisites:** a source checkout (the recording ships as
a test fixture); no optional dependencies. **Data:** 40 s of the public
RepoIMU *TStick* trial (Szczęsna et al., Silesian University of Technology)
at 100 Hz — gyroscope, accelerometer, magnetometer, and Vicon ground truth.

## 1. Load and inspect

```python
from qnav.validation.imu_datasets import load_attitude_dataset

ds = load_attitude_dataset("tests/fixtures/repoimu_tstick_04_1_40s.npz")
print(f"{ds.name}: {len(ds)} samples @ {ds.rate_hz:.0f} Hz, "
      f"{ds.duration_s:.0f} s, mag={'yes' if ds.mag is not None else 'no'}")
assert ds.valid.all()        # no optical tracking gaps in this trial
```

The loader has already validated rates, ranges, finiteness, and
ground-truth norms; anything that fails those checks raises instead of
loading. Before trusting a new recording, verify its conventions
mechanically rather than from its README:

```python
from qnav.validation.imu_datasets import load_attitude_dataset, verify_conventions

ds = load_attitude_dataset("tests/fixtures/repoimu_tstick_04_1_40s.npz")
report = verify_conventions(ds)
assert report["ok"] and report["gravity"]["confirmed"]
```

## 2. Replay the ESKF

`replay_attitude` handles the loop, the timing, and the metric bookkeeping;
you supply a factory and an update schedule. Two configurations show the
observability structure — gravity-only, and gravity plus magnetometer with
a reference field taken from the first two seconds:

```python
import numpy as np
from qnav.attitude import quaternion as quat
from qnav.filters import Eskf, GatePolicy
from qnav.validation.imu_datasets import load_attitude_dataset
from qnav.validation.replay_eval import replay_attitude

ds = load_attitude_dataset("tests/fixtures/repoimu_tstick_04_1_40s.npz")
UP = np.array([0.0, 0.0, 1.0])            # this benchmark's world is z-up

idx = np.flatnonzero(ds.valid)[: int(2.0 / ds.dt)]
m_ref = np.mean([quat.rotate_vector(ds.q_ref[k], ds.mag[k]) for k in idx], axis=0)

def make(d):
    return Eskf(gyro_noise_density=0.005, gyro_bias_walk=1e-5,
                q0=d.q_ref[0], nav_frame="ENU",
                gate=GatePolicy(confidence=0.999))

def marg(f, d, k):
    f.update_direction(UP, d.accel[k], sigma=0.05, sensor_id="accel")
    f.update_direction(m_ref, d.mag[k], sigma=0.1, sensor_id="mag")

r_gravity = replay_attitude(ds, make)         # default: gravity aiding only
r_marg = replay_attitude(ds, make, marg)

print(f"gravity-only: tilt {r_gravity.tilt_rmse_deg:.2f} deg, "
      f"heading {r_gravity.heading_rmse_deg:.1f} deg")
print(f"MARG:         tilt {r_marg.tilt_rmse_deg:.2f} deg, "
      f"total {r_marg.rmse_deg:.2f} deg, "
      f"rejection {r_marg.rejection_rate:.1%}, "
      f"{r_marg.realtime_factor:.0f}x real time")

assert r_gravity.tilt_rmse_deg < 1.0      # gravity observes tilt
assert r_marg.rmse_deg < 3.0              # mag restores heading
```

<figure markdown>
![Body-up direction on the unit sphere over the 40-second trial: Vicon truth and ESKF estimate](../assets/figures/tilt_sphere_light.svg#only-light)
![Body-up direction on the unit sphere over the 40-second trial: Vicon truth and ESKF estimate](../assets/figures/tilt_sphere_dark.svg#only-dark)
<figcaption>What the tilt metric measures, geometrically: the body-up
direction traced on the unit sphere over the full 40 s trial. The
gravity-aided estimate (green) sits on the Vicon truth (gray) through every
maneuver — mean separation 0.26°, never above 1° — while heading, the
rotation <em>about</em> this direction, is invisible on this sphere and
drifts freely without a magnetometer. Regenerate with
docs/.visualization_sources/fig_tilt_sphere.py.</figcaption>
</figure>

Expected on this trial: tilt ≈ 0.3° in both runs; heading drifts past 15°
RMSE without the magnetometer and drops below 1° with it. That split is the
entire observability story of 6-axis vs 9-axis attitude estimation, and it
is why the report carries `tilt_rmse_deg` separately from `rmse_deg`.

## 3. Read the diagnostics, not just the error

Ground truth is a luxury of benchmarks. In deployment you have the
estimator's own records, and they carry most of the same information:

```python
import numpy as np
from qnav.attitude import quaternion as quat
from qnav.filters import Eskf, GatePolicy
from qnav.validation.imu_datasets import load_attitude_dataset

ds = load_attitude_dataset("tests/fixtures/repoimu_tstick_04_1_40s.npz")
UP = np.array([0.0, 0.0, 1.0])

f = Eskf(gyro_noise_density=0.005, gyro_bias_walk=1e-5, q0=ds.q_ref[0],
         nav_frame="ENU", gate=GatePolicy(confidence=0.999))
for k in range(len(ds)):
    f.predict(ds.gyro[k], ds.dt)
    f.update_direction(UP, ds.accel[k], sigma=0.05, sensor_id="accel")

stats = f.innovation_stats["accel"]
print(f"mean NIS {stats.mean_nis:.2f} (consistent filter ~ 3), "
      f"rejected {stats.rejected}/{stats.count}, health {f.health.name}")
```

A mean NIS far below the innovation dimension means the configured `sigma`
is pessimistic (here 0.05 m/s²-equivalent against a quiet trial — mean NIS
≈ 0.5); far above means optimistic noise or a faulty sensor, and sustained
excess flips `health` to `DIVERGING`.

<figure markdown>
![Accelerometer-update NIS distribution vs the chi-square(3) density at two noise settings](../assets/figures/nis_consistency_light.svg#only-light)
![Accelerometer-update NIS distribution vs the chi-square(3) density at two noise settings](../assets/figures/nis_consistency_dark.svg#only-dark)
<figcaption>The same trial replayed at two measurement-noise settings: with sigma matched to the residual level the empirical NIS tracks the χ²(3) density (mean ≈ 3), while the pessimistic sigma compresses the distribution toward zero — the filter under-trusts its own measurements and reports inflated uncertainty. Read consistency from this histogram, not from the error you cannot measure in deployment. Regenerate with docs/.visualization_sources/fig_nis_consistency.py.</figcaption>
</figure>

`health` reports `UNOBSERVABLE` here if you fuse only gravity long enough —
the yaw channel is unconstrained, exactly as the ground-truth comparison
showed.

## 4. Where this breaks

- **Dynamics:** gravity aiding assumes the accelerometer mostly measures
  gravity. Sustained maneuvers violate that; the gate rejects the worst
  samples (watch `rejection_rate`) at the price of slower tilt correction.
- **Magnetic disturbance:** the [estimators guide](../guides/estimators.md)
  shows this exact trial with a 10 s injected disturbance — the gate
  rejects the window wholesale.
- **The heading gauge:** the metrics remove one constant yaw offset before
  scoring. A slowly *drifting* heading reference (e.g. a bad calibration
  segment) shows up as heading RMSE, not as a hidden bias.

Full-collection numbers, all seven dataset families, deployable vs oracle
configurations: [validation guide](../guides/validation.md).
