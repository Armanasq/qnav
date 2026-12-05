<h1 align="center">TG-DCM</h1>

<p align="center">
  Target-gated direction-cosine regularization for 6-axis inertial attitude estimation
</p>

<p align="center">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-2f6f6f"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-315f8c">
  <img alt="PyTorch" src="https://img.shields.io/badge/runtime-PyTorch-b54632">
  <img alt="Metric" src="https://img.shields.io/badge/metric-tilt%20RMSE-4f5d75">
  <img alt="Checkpoint" src="https://img.shields.io/badge/checkpoint-EMA-6a5acd">
</p>

<p align="center">
  <a href="report.md">Teaching report</a> ·
  <a href="#method">Method</a> ·
  <a href="#training-configuration">Training</a> ·
  <a href="#evaluation-protocol">Evaluation</a> ·
  <a href="#results">Results</a> ·
  <a href="#install">Install</a>
</p>

| Item | Value |
|---|---|
| Input | accelerometer, gyroscope, timestep |
| Output | scalar-first Hamilton quaternion, `wxyz` |
| Frame convention | body to world |
| Model | 2-layer GRU, hidden size 200 |
| Checkpoint | `checkpoints/tg_dcm.pt` |
| Default weights | EMA |
| Primary metric | yaw-invariant tilt RMSE |
| Evaluation set | 559 sequences: 137 standard test + 422 DIODEM |

TG-DCM keeps the RIANN runtime contract: each timestep is represented as

```text
x_t = [acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z, dt]
```

and the model predicts

```text
q_t = [w, x, y, z].
```

The design is deliberately narrow. Six-axis IMU data observes roll and pitch
through gravity and angular-rate integration; it does not observe absolute yaw
without an external heading reference. The training objective therefore
supervises yaw-invariant tilt and uses gyroscope consistency only where the
target trajectory agrees locally with the measured motion.

## Contents

```text
checkpoints/tg_dcm.pt       released checkpoint
configs/model.yaml          model and training configuration
report.md                   first-principles teaching and technical report
docs/                       method, data, evaluation, reproduction notes
results/                    aggregate and per-dataset metrics
scripts/evaluate.py         evaluation entry point
scripts/train.py            training entry point
scripts/prepare_data.py     standard dataset preparation
src/tg_dcm/                 package source
training/                   logs and metrics for the selected run
```

## Method

### Observable Error

Let the quaternion error be

```text
q_e = q_pred * conj(q_gt) = [w_e, x_e, y_e, z_e].
```

The yaw-invariant tilt angle is

```text
tilt(q_e) = 2 atan2(sqrt(x_e^2 + y_e^2), sqrt(w_e^2 + z_e^2))
          = 2 arccos(sqrt(w_e^2 + z_e^2)).
```

This is the training and evaluation quantity. It removes the unobservable yaw
component and keeps the supervised signal aligned with the sensor set.

### Supervised Term

The supervised loss applies a robust Charbonnier penalty to tilt and keeps the
quaternion norm close to one:

```text
L_sup = mean(rho(tilt(q_pred * conj(q_gt))))
        + 0.01 mean((||q_pred|| - 1)^2).
```

This term supplies the main roll-pitch supervision. It does not penalize
absolute yaw.

### Target-Gated Dynamics

The target trajectory is first checked against the measured gyroscope. A target
quaternion is propagated one step:

```text
q_gt,t+1|gyro = q_gt,t * exp(gyr_t dt_t).
```

The dynamics term is active only when this propagation is within `2 deg` of the
next target frame under the same yaw-free tilt metric. Frames that fail this
test are treated as unsuitable for local physics supervision.

For accepted pairs, the prediction is propagated with the same gyro sample and
compared through the body-frame vertical direction

```text
h(q) = R(q)^T e_z.
```

The resulting dynamics penalty is

```text
L_dyn = mean(rho(max(angle(h(q_pred,t+1|gyro), h(q_pred,t+1))
                 - 0.15 deg, 0))).
```

The gate is the important part: it keeps the physics term from training on
optical-tracking gaps, bad target transitions, or segments where timestamp and
gyro motion do not agree.

### Gravity Anchor

Accelerometer samples are useful when they look close to gravity-only
measurements. TG-DCM uses an input-only confidence gate:

```text
g = exp(-(||acc|| - 9.81)^2 / (2 sigma_a^2))
    exp(-jerk^2 / (2 sigma_j^2))
    exp(-||gyr||^2 / (2 sigma_w^2)).
```

The anchor compares the predicted body-frame vertical direction with normalized
acceleration:

```text
L_grav = mean(g rho(max(angle(h(q_pred), acc / ||acc||)
                    - 0.20 deg, 0))).
```

This term is not label-gated and does not use test targets. It is suppressed
during high acceleration, high jerk, and high angular-rate phases.

### Released Objective

```text
L = L_sup + 0.10 L_dyn + 0.05 L_grav.
```

The implementation lives in `src/tg_dcm/losses.py` and
`src/tg_dcm/train_impl.py`.

## Training Configuration

| Component | Setting |
|---|---:|
| Epochs | 512 |
| Seed | 42 |
| Batch size | 64 |
| Learning rate | 0.003 |
| Weight decay | 0.01 |
| Window size | 9000 |
| Step size | 60 |
| TBPTT length | 1800 |
| Train batches per epoch | 300 |
| Target sampling rates | 427 rates from 50 to 500 Hz |
| Optimizer | Ranger |
| Gradient clipping | 1.0 |
| EMA max decay | 0.9999 |

Augmentation is limited to quaternion sign/group augmentation, gyroscope bias,
and grouped sensor noise. Runtime uses CUDA graph capture when available, BF16
autocast on CUDA, orthogonal recurrent initialization, and a finite-gradient
guard. The selected run artifacts are stored in `training/`:

```text
history.csv          epoch metrics
train.log            runtime log
config.json          release configuration
best_metrics.json    selected checkpoint metrics
last_metrics.json    final recorded metrics
summary.json         run summary
```

## Evaluation Protocol

The primary metric is tilt RMSE in degrees:

```text
tilt = 2 arccos(sqrt(w^2 + z^2)),
```

where `[w, x, y, z]` is the quaternion error. Roll and pitch RMSE are reported
after heading alignment and should be treated as secondary diagnostics.

| Method | Source |
|---|---|
| TG-DCM | `checkpoints/tg_dcm.pt` |
| RIANN | official ONNX model |
| VQF | 6D accelerometer-gyroscope filter |

The evaluator reads two HDF5 layouts:

| Dataset family | Required datasets |
|---|---|
| Standard RIANN layout | `acc_x`, `acc_y`, `acc_z`, `gyr_x`, `gyr_y`, `gyr_z`, `opt_a`, `opt_b`, `opt_c`, `opt_d`, `dt` |
| DIODEM layout | `acc`, `gyr`, `quat`, `timestamps` |

DIODEM stores `wxyz`, body-to-world quaternions in ENU. Timestamps are converted
to per-sample `dt`. Files under `questionable/` are excluded unless
`--include-diodem-questionable` is passed.

## Results

Tilt RMSE, degrees:

| Dataset | N | TG-DCM | RIANN | VQF | vs RIANN | vs VQF |
|---|---:|---:|---:|---:|---:|---:|
| Caruso-Sassari | 18 | 1.43 | 1.66 | 1.53 | -13.7% | -6.2% |
| Caruso-Sassari_orig | 18 | 1.58 | 1.98 | 1.73 | -20.2% | -8.7% |
| EuRoC-MAV | 6 | 1.66 | 1.53 | 1.67 | +8.5% | -0.3% |
| Myon | 3 | 0.67 | 1.09 | 0.76 | -39.1% | -12.6% |
| OxIOD | 71 | 1.74 | 1.66 | 2.00 | +4.8% | -13.4% |
| RepoIMU | 21 | 0.91 | 1.21 | 1.38 | -24.7% | -34.3% |
| DIODEM | 422 | 10.41 | 10.61 | 16.03 | -1.8% | -35.0% |
| **Overall** | **559** | **8.234** | **8.404** | **12.535** | **-2.0%** | **-34.3%** |

Negative percentages mean lower error than the baseline. The aggregate is
weighted by sequence count, so DIODEM accounts for 422 of 559 rows. On the
standard 137-sequence split, mean tilt RMSE is 1.521° for TG-DCM, 1.612° for
RIANN, and 1.768° for VQF. The paired TG-DCM minus RIANN difference is -0.091°
with a sequence-bootstrap 95% interval of [-0.147°, -0.036°].

DIODEM contains 422 segments from 86 evaluated raw motions. Its paired
difference against RIANN is -0.195° with a motion-clustered 95% interval of
[-0.440°, +0.043°]; the interval includes zero. The difference against VQF is
-5.617° with an interval of [-7.548°, -3.857°]. TG-DCM improves most on pause
motions and loses mean accuracy on dangle, fast, gait, and slow motion groups.
This condition dependence is visible in the poster figure below.

![Evaluation summary](results/full_evaluation/poster/evaluation_summary.png)

Machine-readable sequence, dataset, reliability, and paired-effect tables are
under `results/full_evaluation/tables/`. The all-trial distribution figure is
available as PNG, PDF, and SVG under `results/full_evaluation/repository/`.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Runtime dependencies are listed in `pyproject.toml`. Dataset preparation uses
the optional `prep` extra.

## Evaluate

```bash
python scripts/evaluate.py \
  --split test \
  --datasets OxIOD EuRoC-MAV Caruso-Sassari Caruso-Sassari_orig RepoIMU Myon diodem \
  --data-dir data \
  --diodem-root diodem \
  --sequence-workers 8 \
  --out-dir results/full_evaluation
```

Smoke check:

```bash
python scripts/evaluate.py \
  --datasets diodem \
  --diodem-root diodem \
  --max-seqs 1 \
  --no-plot
```

The evaluator writes CSV and JSON tables, an all-trial repository figure, and
a poster figure. Rebuild figures without rerunning inference:

```bash
python scripts/plot_results.py results/full_evaluation/tables/per_sequence.csv
```

## Train

```bash
python scripts/train.py \
  --data-dir data \
  --out-dir runs \
  --run-name tg_dcm
```

The fixed training configuration is in `configs/model.yaml`. The wrapper
exposes only the parameters needed to reproduce the released setup.

## Data Layout

```text
data/
  Myon/
  TUM-VI/
  OxIOD/
  EuRoC-MAV/
  RepoIMU/
  Caruso-Sassari/
  Caruso-Sassari_orig/

diodem/
  diodem/
    exp01/
    exp02/
    ...
```

See `docs/data.md` for the exact schema and `scripts/prepare_data.py` for
standard dataset preparation.

## License

Apache-2.0. See `LICENSE`.
