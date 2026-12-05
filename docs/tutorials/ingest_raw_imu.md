# Tutorial: ingesting a raw publisher dataset

**Objective:** take a dataset exactly as its publisher distributes it,
parse it with qnav's loaders, verify its conventions mechanically, and end
with a validated recording an estimator can replay. **Prerequisites:**
`pip install qnav` and the raw RepoIMU download (Szczęsna et al.; the
`TStick` CSV trials). **Why it matters:** most attitude-fusion failures on
new datasets are ingestion failures — wrong column, wrong unit, wrong
quaternion direction — and every one of them is detectable before the
first filter step.

The examples below use a local copy at
`~/project/TE-PINN/9dof/data/raw_data/RepoIMU/TStick/`; substitute your
download path. Each block skips gracefully when the download is absent.

## 1. Look at the file before parsing it

RepoIMU trials are semicolon-delimited CSV with a two-row header and this
column layout (from the publisher's files, not their documentation —
always confirm against the bytes):

```text
Time (s);Vicon Orientation;;;;IMU Acceleration;;;IMU Gyroscope;;;IMU Magnetometer;;;
;W;X;Y;Z;X;Y;Z;X;Y;Z;X;Y;Z;
0.01;1;0.00026463;...;-0.07261;0.23785;9.7988;0.006172;...;-0.3453;...
```

Column indices therefore: time 0, quaternion 1–4 (scalar-first), accel 5–7,
gyro 8–10, magnetometer 11–13. The accelerometer's static norm ≈ 9.8
confirms m/s²; gyro magnitudes below ~2 confirm rad/s. Sampling is 100 Hz.

<figure markdown>
![Raw gyroscope, accelerometer, and magnetometer traces from the publisher CSV](../assets/figures/raw_signals_light.svg#only-light)
![Raw gyroscope, accelerometer, and magnetometer traces from the publisher CSV](../assets/figures/raw_signals_dark.svg#only-dark)
<figcaption>First 20 s of TStick_Test04_Trial2.csv parsed with the loader
configuration below: a static start (accelerometer pinned near
[0, 0, 9.8] m/s², gyro near zero) followed by rotation onset around 9 s.
The static segment is what the calibration-based magnetic reference and
static bias estimation rely on. Regenerate with
docs/.visualization_sources/fig_raw_signals.py.</figcaption>
</figure>

## 2. Parse with explicit columns

`load_imu_csv` never guesses columns; you state them. Non-finite rows are
rejected unless you opt into dropping them (the count is reported):

```python
from pathlib import Path
from qnav.interop.datasets import load_imu_csv

RAW = Path.home() / ("project/TE-PINN/9dof/data/raw_data/"
                     "RepoIMU/TStick/TStick_Test04_Trial2.csv")
if RAW.exists():
    d = load_imu_csv(RAW, delimiter=";", skip_header=2,
                     time_col=0, gyro_cols=(8, 9, 10),
                     accel_cols=(5, 6, 7), mag_cols=(11, 12, 13))
    print(f"{len(d)} samples, {d.dropped_rows} dropped")
```

## 3. Package to the qnav recording layout

Ground-truth-bearing recordings use one NPZ layout (`dt, gyro, accel,
q_ref`, optional `mag`); loading through `load_attitude_dataset` runs the
full validation battery — channel lengths, plausibility ranges, quaternion
norms and sign continuity — rather than trusting the conversion code:

```python
import numpy as np
from pathlib import Path
from qnav.interop.datasets import load_imu_csv
from qnav.validation.imu_datasets import load_attitude_dataset

RAW = Path.home() / ("project/TE-PINN/9dof/data/raw_data/"
                     "RepoIMU/TStick/TStick_Test04_Trial2.csv")
if RAW.exists():
    d = load_imu_csv(RAW, delimiter=";", skip_header=2,
                     time_col=0, gyro_cols=(8, 9, 10),
                     accel_cols=(5, 6, 7), mag_cols=(11, 12, 13))
    raw = np.genfromtxt(RAW, delimiter=";", skip_header=2)
    q_ref = raw[:, 1:5]                       # scalar-first, per the header

    out = Path("/tmp/qnav_tutorial_trial.npz")
    np.savez(out, dt=np.median(np.diff(d.t)), gyro=d.gyro, accel=d.accel,
             mag=d.mag, q_ref=q_ref)
    ds = load_attitude_dataset(out)           # full validation runs here
    print(f"validated: {len(ds)} samples @ {ds.rate_hz:.0f} Hz")
```

## 4. Verify conventions before believing anything

The header says "W X Y Z" but says nothing about the rotation direction or
the world frame. `verify_conventions` settles both against physics —
gyro-integrated ground truth vs the measured rates, and the gravity
direction vs z-up — using competing hypotheses, so noisy ground truth
cannot fake a pass:

```python
import numpy as np
from pathlib import Path
from qnav.interop.datasets import load_imu_csv
from qnav.validation.imu_datasets import load_attitude_dataset, verify_conventions

RAW = Path.home() / ("project/TE-PINN/9dof/data/raw_data/"
                     "RepoIMU/TStick/TStick_Test04_Trial2.csv")
if RAW.exists():
    d = load_imu_csv(RAW, delimiter=";", skip_header=2,
                     time_col=0, gyro_cols=(8, 9, 10),
                     accel_cols=(5, 6, 7), mag_cols=(11, 12, 13))
    raw = np.genfromtxt(RAW, delimiter=";", skip_header=2)
    out = Path("/tmp/qnav_tutorial_trial.npz")
    np.savez(out, dt=np.median(np.diff(d.t)), gyro=d.gyro, accel=d.accel,
             mag=d.mag, q_ref=raw[:, 1:5])
    ds = load_attitude_dataset(out)

    report = verify_conventions(ds)
    print(f"conventions ok: {report['ok']} | gravity z-up: "
          f"{report['gravity']['confirmed']} | "
          f"gyro: {report['gyro_consistency']['verdict']}")
    assert report["ok"]
```

If the quaternion had been body←world instead of world←body, the gyro
verdict flips to `contradicted`; if the world were z-down, the gravity
hypothesis flips. Either failure means fixing the conversion, not the
filter.

## 5. Replay and score

```python
import numpy as np
from pathlib import Path
from qnav.filters import Eskf
from qnav.interop.datasets import load_imu_csv
from qnav.validation.imu_datasets import load_attitude_dataset
from qnav.validation.replay_eval import replay_attitude

RAW = Path.home() / ("project/TE-PINN/9dof/data/raw_data/"
                     "RepoIMU/TStick/TStick_Test04_Trial2.csv")
if RAW.exists():
    d = load_imu_csv(RAW, delimiter=";", skip_header=2,
                     time_col=0, gyro_cols=(8, 9, 10),
                     accel_cols=(5, 6, 7), mag_cols=(11, 12, 13))
    raw = np.genfromtxt(RAW, delimiter=";", skip_header=2)
    out = Path("/tmp/qnav_tutorial_trial.npz")
    np.savez(out, dt=np.median(np.diff(d.t)), gyro=d.gyro, accel=d.accel,
             mag=d.mag, q_ref=raw[:, 1:5])
    ds = load_attitude_dataset(out)

    r = replay_attitude(ds, lambda ds_: Eskf(
        gyro_noise_density=0.005, gyro_bias_walk=1e-5,
        q0=ds_.q_ref[np.flatnonzero(ds_.valid)[0]], nav_frame="ENU"))
    print(f"tilt RMSE {r.tilt_rmse_deg:.2f} deg over {r.duration_s:.0f} s")
    # measured 3.1 deg on this 90 s trial: it contains sustained rotation
    # that the fixed-sigma gravity aiding follows imperfectly (no gate here)
    assert r.tilt_rmse_deg < 5.0
```

## Differences to expect from other publishers

Do not carry this recipe across datasets unchanged; the collections differ
exactly where ingestion bugs live:

| Dataset (raw form) | Rate | Ground truth | Notable differences |
|---|---|---|---|
| RepoIMU (CSV) | 100 Hz | Vicon quaternion in-file | semicolon delimiter, two header rows |
| BROAD (HDF5) | 285.7 Hz | Optitrack quaternion + position in-file, ENU | SI units with µT magnetometer; `movement` mask defines the scoring window; rate in a file attribute |
| TUM-VI (rosbag/CSV) | 200 Hz | MoCap, separate file with its own clock | requires time alignment; camera-IMU frame ≠ marker frame |
| OxIOD (CSV) | 100 Hz | ARKit/Vicon mixture | ground-truth quality varies per sequence |
| DIODEM | 40 Hz | 30 Hz optical, resampled | interpolated ground truth; sidecar JSON declares conventions |

The invariant part of the recipe: state the columns explicitly, validate
through `load_attitude_dataset`, and let `verify_conventions` — not the
README — establish the rotation direction and world frame.
