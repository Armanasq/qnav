# Tutorial: identify IMU noise and tune the filter

**Objective:** measure a gyroscope's noise density from data, validate the
method against a known truth, and connect the numbers to the ESKF's
`gyro_noise_density` and `gyro_bias_walk` parameters. **Prerequisites:**
NumPy only for the synthetic part; the raw-data section names its file.
**Method:** Allan deviation (`qnav.sensors.allan`) — the standard
IEEE 952 identification tool, computed here with the overlapping estimator.

## 1. Why these two numbers

`Eskf`, `NavEskf`, and `ImuPreintegration` all take the same continuous-time
gyro noise model:

- `gyro_noise_density` *N* [rad/s/√Hz] — white noise on the rate. On an
  Allan plot it is the −½-slope segment; read *N* at the τ = 1 s intercept.
- `gyro_bias_walk` *K* [rad/s²/√Hz] — random walk of the bias. It is the
  +½-slope segment at long τ, and it needs long records to see: the curve
  must get past its minimum (the bias-instability floor) before the walk
  dominates.

Every other tuning knob in the filter (measurement `sigma`, gate
confidence) is per-sensor and per-deployment; these two are properties of
the IMU itself, measured once.

## 2. Validate the method on a known truth

Before trusting an identification on real data, run it on data where the
answer is known. `qnav.sensors.noise` generates exactly the model the
filter assumes:

```python
import numpy as np
from qnav.sensors.allan import allan_deviation, identify_noise
from qnav.sensors.noise import random_walk, white_noise

rng = np.random.default_rng(0)
dt, n = 0.01, 180_000                    # 30 min at 100 Hz
N_true, K_true = 0.005, 1e-5             # rad/s/sqrt(Hz), rad/s^2/sqrt(Hz)

rate = (white_noise((n, 1), N_true / np.sqrt(dt), rng)[:, 0]
        + random_walk(n, dt, K_true, rng, n_axes=1)[:, 0])

taus, adev = allan_deviation(rate, dt)
ident = identify_noise(taus, adev)
print(f"true N = {N_true}, identified {ident['density']:.5f}, "
      f"curve minimum at tau = {ident['tau_min']:.0f} s")
assert abs(ident["density"] - N_true) / N_true < 0.10   # within 10%
```

The identified density lands within a few percent of the truth. Note the
discretization detail in the generator: a continuous density *N* becomes a
per-sample standard deviation *N*/√dt — the same conversion the filters
apply internally per `predict` step.

<figure markdown>
![Allan deviation of simulated gyro noise with the true ARW slope, and of a real 35-second static IMU segment](../assets/figures/allan_light.svg#only-light)
![Allan deviation of simulated gyro noise with the true ARW slope, and of a real 35-second static IMU segment](../assets/figures/allan_dark.svg#only-dark)
<figcaption>Left: 30 minutes of simulated gyro noise; the identified curve
sits on the true N/√τ line through the −½-slope region and turns upward
where the bias random walk takes over. Right: a real 35 s static segment
from the BROAD trial 05 recording (myon aktos-t, 285.7 Hz) — long enough to
read the ARW slope per axis, far too short to reach the curve minimum.
Regenerate with docs/.visualization_sources/fig_allan.py.</figcaption>
</figure>

## 3. Real data: find a static segment first

Allan analysis assumes the input is noise, not motion. On a real recording,
locate truly static samples mechanically with
`qnav.calibration.detect_static_intervals` rather than trusting a log note:

```python
import numpy as np
from pathlib import Path
from qnav.calibration import detect_static_intervals
from qnav.sensors.allan import allan_deviation, identify_noise

RAW = (Path.home() / "project/TE-PINN/9dof/data/raw_data/broad/"
       "data_hdf5/05_undisturbed_slow_rotation_with_breaks_B.hdf5")
if RAW.exists():
    import h5py
    with h5py.File(RAW) as f:
        gyr = np.asarray(f["imu_gyr"])
        acc = np.asarray(f["imu_acc"])
        dt = 1.0 / float(f.attrs["sampling_rate"])

    # this accelerometer's noise floor (norm std ~0.07 m/s^2 at 285 Hz) sits
    # above the default 0.05 threshold; raise it or nothing qualifies
    static = detect_static_intervals(gyr, acc, dt, accel_thresh=0.1)
    # longest contiguous static run
    edges = np.flatnonzero(np.diff(np.r_[0, static.astype(int), 0]))
    starts, ends = edges[::2], edges[1::2]
    i = int(np.argmax(ends - starts))
    seg = gyr[starts[i]:ends[i]]
    print(f"longest static run: {(ends[i]-starts[i])*dt:.1f} s "
          f"of {gyr.shape[0]*dt:.0f} s total")

    taus, adev = allan_deviation(seg - seg.mean(axis=0), dt)
    per_axis = [identify_noise(taus, adev[:, j])["density"] for j in range(3)]
    print("per-axis N [rad/s/sqrt(Hz)]:", np.round(per_axis, 5))
    assert all(1e-5 < n < 5e-3 for n in per_axis)   # MEMS-gyro range
```

On this recording the longest static run is about 35 s — enough to resolve
the −½ slope (τ up to ~3 s with acceptable estimator variance), so the
white-noise density is measurable. The mean is removed before the analysis
because a constant bias does not belong to either noise process; estimate
it separately with `qnav.calibration.estimate_bias`.

## 4. What a short record cannot tell you

The bias parameters live at the *right* end of the Allan curve:

- **Bias instability** is the curve minimum. `identify_noise` reports
  `min σ / 0.664`, but on a 35 s record the minimum you see is just where
  the record ran out — the reported value is an upper bound at best.
- **Bias random walk** (`gyro_bias_walk`) is the +½ slope *after* the
  minimum. Resolving it for a consumer MEMS gyro takes records of tens of
  minutes to hours at a stable temperature.

Practical consequence, in tuning order:

1. Set `gyro_noise_density` from a static segment as above — minutes of
   data suffice, and the filter's short-term covariance depends on it
   directly.
2. Set `gyro_bias_walk` from a long thermal-stable log if you have one;
   otherwise start from the datasheet and treat it as a tuning parameter.
3. Verify the pair *in closed loop* with the NIS diagnostics from the
   [attitude tutorial](attitude_on_real_data.md#3-read-the-diagnostics-not-just-the-error):
   a mean NIS near the innovation dimension says the noise budget is
   consistent; a drifting bias estimate with collapsed bias covariance says
   the walk is set too small.

## 5. Close the loop

The identification above produced the exact constructor arguments:

```python
import numpy as np
from qnav.filters import Eskf, GatePolicy
from qnav.validation.imu_datasets import load_attitude_dataset
from qnav.validation.replay_eval import replay_attitude

ds = load_attitude_dataset("tests/fixtures/repoimu_tstick_04_1_40s.npz")

def make(d):
    return Eskf(gyro_noise_density=0.005,      # from the Allan analysis
                gyro_bias_walk=1e-5,           # datasheet / long-log value
                q0=d.q_ref[0], nav_frame="ENU",
                gate=GatePolicy(confidence=0.999))

r = replay_attitude(ds, make)
print(f"tilt RMSE {r.tilt_rmse_deg:.2f} deg with identified noise settings")
assert r.tilt_rmse_deg < 1.0
```

A mis-identified density does not usually change the *mean* error much on a
benign trial — it changes the covariance, and through it the gate: too
small and good measurements get rejected under motion, too large and the
gate stops protecting you. That is why the identification is worth doing
instead of copying numbers between projects.
