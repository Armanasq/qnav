# Validation against real sensor data

**Audience:** anyone judging whether qnav's estimators (or their own tuning)
work outside simulation. **Prerequisites:** none beyond
[getting started](../getting_started.md). **Outcome:** you can load the
benchmark recordings, verify their conventions mechanically, replay an
estimator over them, and read the committed results without
misinterpreting oracle-assisted numbers as deployable performance.

## Data model

`qnav.validation.imu_datasets` loads attitude-benchmark trials into one
shape, `AttitudeDataset`: uniform-rate gyro/accel (body frame, rad/s and
m/s²), optional magnetometer, optical ground truth `q_ref` (scalar-first
`q_ref_body`, z-up reference), and a `valid` mask marking tracking gaps —
gaps degrade neither replay nor metrics.

Two file layouts are supported: BROAD-style per-axis HDF5 (EuRoC-MAV,
TUM-VI, OxIOD, RepoIMU, Caruso-Sassari, Myon exports) and DIODEM matrix
HDF5 with a JSON sidecar whose declared conventions are checked against the
loader's. NPZ fixtures use the same field names. h5py is optional
(`pip install "qnav[datasets]"`); the in-repo test fixture is NPZ and needs
nothing extra.

The loader rejects, rather than repairs: mismatched channel lengths,
non-finite IMU or magnetometer samples, implausible rates (outside
20–2000 Hz) or ranges (gyro > 70 rad/s, accel > 400 m/s²), constant
channels, ground-truth norm violations, and (for timestamped layouts)
non-monotonic or high-jitter clocks. Data location:
`$QNAV_DATA_DIR`, else `qnav/data` next to the package.

```python
from qnav.validation.imu_datasets import load_attitude_dataset

ds = load_attitude_dataset("tests/fixtures/repoimu_tstick_04_1_40s.npz")
assert ds.rate_hz > 99 and ds.mag is not None
assert ds.valid.all()                      # this trial has no tracking gaps
```

## Convention verification is a computation, not a comment

`verify_conventions(ds)` returns a JSON-serializable report that tests the
documented conventions against physics using **competing hypotheses**:
the quaternion direction against its conjugate (via gyro integration of the
ground truth) and z-up against z-down (via the gravity direction). Verdicts
therefore grade *conventions*, not ground-truth quality — noisy or
interpolated ground truth raises both hypotheses' residuals equally.

```python
from qnav.validation.imu_datasets import load_attitude_dataset, verify_conventions

ds = load_attitude_dataset("tests/fixtures/repoimu_tstick_04_1_40s.npz")
report = verify_conventions(ds)
assert report["ok"]
assert report["gyro_consistency"]["verdict"] == "confirmed"
assert report["gravity"]["confirmed"]
```

Feeding conjugated ground truth flips the verdict — asserted in
`tests/test_real_data.py`.

## Replay metrics

`qnav.validation.replay_eval.replay_attitude` drives a fresh estimator
through one trial and reports:

- **total RMSE after heading alignment** — the optical frame and the
  estimator's navigation frame differ by an unknown constant rotation about
  gravity; a single optimal yaw offset (closed form) is removed first. This
  is the standard attitude-benchmark metric.
- **tilt RMSE** — heading-free error of the estimated gravity direction;
  the meaningful number for magnetometer-free runs.
- **heading RMSE** after offset removal, final error, per-sensor mean NIS,
  rejection rate, and the wall-clock real-time factor.

Metrics exclude a settling window and ground-truth gaps. For estimator
*comparisons*, `qnav.validation.comparison.compare_attitude_estimators`
runs multiple filters over identical data, initialization, and measurement
schedules — the required methodology before any superiority claim.

## The evaluation runner

`benchmarks/run_dataset_eval.py` evaluates the whole collection and writes
committed artifacts (JSON, Markdown, environment record) under
`benchmarks/results/`. Its experiment axes are separated because mixing
them produces numbers that cannot be interpreted:

| Axis | Deployable settings | Oracle settings (labeled in every artifact) |
|---|---|---|
| initialization `--init` | `accel_tilt` (default), `accel_mag` | `ground_truth`, `perturbed_10/45/90/150` |
| magnetic reference `--mag-reference` | `calibration` (default; accel-tilt leveling over the first seconds), `none` | `oracle` (field from ground-truth attitude) |
| noise `--config` | `universal` (one setting, cross-dataset ranking) | — (`per-dataset` documents its provenance) |

Heading numbers carry observability labels: trials without a magnetic
reference report `heading_observable: false` and
`heading_metric_interpretation: "drift-only"`, and collection aggregates
compute heading medians only over observable trials. A 90° "heading RMSE"
on an IMU-only trial is unobservable-channel drift, not estimator failure —
the tilt column is the comparable number there.

The process exit status enforces `--max-failure-rate` and
`--require-collection`, so a run whose trials quietly failed cannot pass
CI. Environment records append `-dirty` to the commit hash when generated
from uncommitted changes.

## Reading the committed results

`benchmarks/results/` holds one directory per mode (for example
`deployable-tilt`, `deployable-accel-mag`, `oracle-tracking`), each with
the full per-trial JSON, a Markdown summary table, and `environment.json`.

<figure markdown>
![Per-collection median attitude RMSE in deployable mode](../assets/figures/collection_results_light.svg#only-light)
![Per-collection median attitude RMSE in deployable mode](../assets/figures/collection_results_dark.svg#only-dark)
<figcaption>The committed deployable-mode artifact, drawn directly from its
JSON: median tilt RMSE per collection (bars) with total RMSE marked only
where a magnetic reference makes heading observable (diamonds). Collections
without diamonds are IMU-only — their total RMSE is heading drift and is
deliberately not plotted as a comparable number.</figcaption>
</figure>
Aggregation is the median over trials per collection; the configuration
block in each artifact states the estimator, gate, noise values, oracle
usage, and exclusions. Compare deployable artifacts with deployable
artifacts only.

## Limits

- The collections are *attitude* benchmarks; position/velocity validation
  of the 15-state filter against GNSS/INS truth is not covered by them.
- `calibration`-mode magnetic references assume near-constant yaw during
  the calibration segment (holds for these recordings' static starts);
  trials violating that show elevated magnetometer rejection rates rather
  than silent heading bias.
- DIODEM ground truth is 30 Hz optical resampled to 40 Hz; its
  rate-consistency residuals reflect that interpolation, which is why
  convention verdicts use hypothesis ratios instead of absolute residuals.
