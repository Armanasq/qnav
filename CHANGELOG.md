# Changelog

All notable changes to qnav are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning follows
the policy in README.md ("Public API, versioning, and deprecation").

## [Unreleased]

### Added
- TG-DCM learned-attitude adapter (`qnav.interop.tg_dcm`, extras
  `qnav[tgdcm]`, onnxruntime >= 1.16): inference-only integration of the
  released 6-axis GRU attitude network as an ONNX graph (exported from the
  EMA weights with input normalization embedded and the GRU hidden state
  exposed for streaming; equivalence with the source weights verified to
  5.7e-7). ONNX files contain no executable code; torch is not a runtime
  dependency. Batch and streaming inference plus a `tilt_direction` fusion
  helper that feeds the network's yaw-invariant tilt into the estimators
  through the standard gated update path. Verified on real data: 0.24 deg
  tilt RMSE on the RepoIMU fixture, and a regression-pinned measured
  caveat (input corruption bypasses innovation gating — screen network
  inputs upstream). The TG-DCM directory retains only the model, license,
  citation, and readme.
- Evaluation and test performance: pytest-xdist (`-n auto`, suite 82 s ->
  32 s wall), multiprocess dataset evaluator (`--workers`, default all
  CPUs) with per-process BLAS pinning; environment records now carry a
  `-dirty` suffix when generated from uncommitted changes.
- Evaluator: `accel_tilt` vs real `accel_mag` initialization modes,
  SHA-256 deterministic perturbation seeding, per-trial and per-collection
  noise-config reporting, deployable defaults, heading-observability
  labeling (`heading_observable`, `heading_reference`,
  `heading_metric_interpretation`; aggregates over observable trials only).

### Changed
- Estimator inner loops rewired onto conformance-tested scalar fast kernels
  (`qnav/attitude/_fast.py`): Eskf predict 2.7x, NavEskf predict 2.2x,
  preintegration 1.9x, 1 kHz replay real-time factor 3.8x -> 7.7x (see
  docs/design/performance.md for the measured table). Reference batch
  implementations remain the source of mathematical truth.
- Numerical hardening: `(1 - cos)/theta^2` coefficients now use the
  cancellation-free `2 sin^2(theta/2)` identity (fixes up to ~10% relative
  coefficient error just above the small-angle switch); covariance
  re-symmetrized after every propagation/update; Kalman gain solved as a
  linear system (no explicit S^-1).

### Changed (language)
- Evaluative adjectives removed from package prose and docs; the
  single-sample kernel module was renamed `_scalar.py`. Published
  algorithm names and paper titles (FLAE, SAAM, FAMC, Fast Kalman Filter)
  are quoted as-is.

### Fixed
- mypy under NumPy 2.x typed-shape stubs (batch-reshape patterns in
  `so3.log`, `dcm.to_quaternion*`, `euler.from_dcm`; bool/ndarray
  inference in `noise_injection.inject_outliers`).

## [0.3.0] - 2026-07-11

### Added
- **One-call batch estimation API** (`qnav.estimate_attitude`,
  `qnav.AttitudeEstimate`; provisional): logged gyro/accel(/mag) arrays in,
  orientation time series out. Selects any of the 11 attitude estimators
  by name (`method=`), initializes the attitude in closed form (FQA) from
  the first usable accelerometer(+magnetometer) row instead of identity,
  derives a self-consistent magnetometer reference (or accepts a
  WMM-derived `mag_ref` for true heading), supports uniform `dt` or
  per-sample timestamps `t` (non-uniform logs), skips — and counts — NaN
  dropout rows instead of fusing them, and returns per-sample attitude
  uncertainty for the tangent-covariance filters, the final gyro-bias
  estimate, estimator health, Euler/DCM/heading converters, an optional
  pandas export, and the live stepwise filter for continued online use.
  The ENU path applies the documented ENU/FLU matched-pair conversion for
  initialization. Exported at the top level: `from qnav import
  estimate_attitude`.
- `docs/api/highlevel.md` reference page; quickstart sections in README
  and `docs/getting_started.md` (executed in CI like all doc examples).

### Fixed
- `tests/test_real_data.py` full-collection tests now skip when `h5py` is
  not installed instead of failing with `ImportError` (the HDF5 datasets
  can be present without the optional `qnav[datasets]` extra).

## [0.2.0] - 2026-07-10

Release candidate for the navigation-stack expansion. The `nav`,
`filters.{contracts,robust,pipeline,invariant}`, `interop`, extended
`calibration`, and `validation.{imu_datasets,replay_eval,comparison}` APIs
are **provisional** (see `api_manifest.json`); the attitude/frames core
remains stable under the deprecation policy.

### Added
- Real-dataset validation infrastructure: BROAD/DIODEM HDF5 + NPZ loaders
  with plausibility validation, machine-readable convention verification
  (competing-hypothesis gyro/gravity checks), sidecar metadata consistency
  checks, and a compact in-repo fixture (40 s RepoIMU trial).
- Heading-aligned replay evaluation (`qnav.validation.replay_eval`): total
  /tilt/heading RMSE with closed-form constant-yaw alignment, per-sensor
  NIS, rejection rate, real-time factor; calibration segments and
  ground-truth gaps excluded from metrics.
- `benchmarks/run_dataset_eval.py` (argparse): separate initialization
  modes (ground_truth [oracle], accel_mag, identity, perturbed_10/45/90/
  150), magnetic-reference modes (oracle [labeled], calibration
  [deployable], none), universal vs per-dataset noise configurations,
  failure-rate-based exit status, and committed result artifacts under
  `benchmarks/results/` (JSON + Markdown + environment; no absolute paths).
- Public API manifest (`api_manifest.json`) with stable/provisional labels,
  compared in CI (`tests/test_api_manifest.py`).
- `qnav[datasets]` extra (h5py>=3.8).
- Fault-injection and long-duration replay tests on real sensor data
  (magnetic disturbance gating, accelerometer dropout/spikes, memory-growth
  bound).

### Changed
- `Measurement` is now deeply immutable: arrays are defensively copied and
  write-protected; covariance must be symmetric PSD; `sequence_id >= 0`;
  `sensor_id`/`frame` must be strings.
- DIODEM sidecar metadata sanitized (absolute source paths removed).

### Added (navigation-stack expansion, previously unreleased)
- Left-invariant attitude EKF (`qnav.filters.LeftInvariantEskf`,
  imperfect-IEKF form with gyro bias): nav-frame error definition with
  state-independent measurement Jacobians; same constructor, update
  contract, gating, and lifecycle as the reference `Eskf`.
- Fair comparison harness (`qnav.validation.comparison`): identical
  dataset/init/noise/schedule for every estimator, RMSE/final/max error
  and per-sensor mean NIS. Verified results: LIEKF matches the reference
  ESKF at small errors (RMSE ratio within 2x) and converges from 120 deg
  and 160 deg initial errors on the shared dataset (alongside the UKF);
  no general superiority claim is made.
- Observability-aware calibration extensions (`qnav.calibration`):
  `assess_least_squares` (SVD-based OBSERVABLE / WEAKLY_OBSERVABLE /
  UNOBSERVABLE grading with condition number, excitation metric, weakest
  direction), `estimate_time_offset` (normalized cross-correlation with
  sub-sample parabolic refinement and reliability flag),
  `fit_temperature_bias` (polynomial bias-vs-temperature with covariance;
  refuses orders the thermal sweep cannot support), and
  `estimate_lever_arm` (rigid-body LSQ with covariance; raises on
  unexciting motion). All return covariance and observability diagnostics.
- Optional interop adapters (`qnav.interop`, extras `qnav[interop]`):
  lossless SciPy `Rotation` bridge (`to_scipy`/`from_scipy`, scalar-first
  <-> scalar-last, physical-rotation equivalence tested) and dataset
  loaders (`load_imu_csv` NumPy-only, `imu_from_dataframe` for pandas)
  producing validated monotonic `ImuData`; bad rows are rejected unless
  dropping is requested explicitly. ROS 2 and GTSAM adapters are
  deliberately deferred until they can run against the real packages in CI.
- IMU preintegration (`qnav.nav.preintegration.ImuPreintegration`,
  Forster-style on-manifold): gravity-free body-frame delta rotation/
  velocity/position, first-order bias Jacobians with `corrected()`
  re-linearization, 9x9 preintegrated covariance, interval length.
  Cross-checked in tests against per-sample recursion (bit-exact), NED
  mechanization (Earth-term bounds), finite-difference bias Jacobians,
  and Monte-Carlo covariance consistency (NEES).
- Modular navigation measurement models (`qnav.nav.measurements`):
  GNSS position/velocity (lever-arm aware), barometric altitude,
  rangefinder height (tilt-compensated with attitude Jacobian), external
  attitude/pose/body-velocity, wheel speed, nonholonomic constraint, ZUPT,
  ZARU, UWB range, magnetometer yaw, dual-antenna heading. Each documents
  frame/unit contracts, observability, and failure modes; all Jacobians
  are finite-difference verified against the filter's own error
  definition. `NavEskf.update_measurement(model, value, sigma)` fuses any
  model through the shared gated kernel — no sensor branches inside the
  estimator.
- Inertial navigation stack (`qnav.nav`): immutable `NavState` (attitude,
  velocity, position, gyro/accel biases; NED-geodetic or ECEF), strapdown
  mechanization kernels with Earth rate, transport rate, Coriolis, and
  WGS-84 Somigliana gravity (`propagate_ned`/`propagate_ecef` — the single
  source of propagation math), coning/sculling-corrected IMU increments
  (`accumulate_increments`), and a 15-state error-state Kalman filter
  (`NavEskf`, error order `[dtheta, dv, dp, dbg, dba]`) with position,
  velocity, and direction updates.
- `NavEskf` shares the gated Joseph-form update kernel
  (`qnav.filters._kalman.gated_joseph_update`) and the estimator lifecycle
  (snapshot/restore/reset/health) with the attitude filters; the attitude
  `Eskf` was refactored onto the same kernel (behavior unchanged, tested).
- Numerical validation: static equilibrium (60 s), free-fall closed form,
  northward transport rate, ECEF static + NED/ECEF free-fall cross-check,
  coning drift versus the analytic `-a^2*Omega/2` rate, Monte-Carlo
  position NEES, long-run covariance symmetry/PSD.
- Documented approximation: Earth/transport-rate terms are kept in the
  nominal mechanization but omitted from the error-state Jacobian
  (O(Omega*dt) per step — below MEMS/tactical noise; not suitable for
  gyrocompass alignment).
- Timestamped fusion pipeline (`qnav.filters.FusionPipeline`): variable
  gyro dt, multi-rate sensors, duplicate gyro/measurement detection
  (sensor_id + sequence_id), gap flagging, clock-discontinuity detection
  (`ClockDiscontinuityError`), per-sensor time offsets (online-estimation
  hook), bounded delayed-measurement rollback-and-replay over a fixed-lag
  snapshot history, and SLERP attitude interpolation (`attitude_at`).
  Every call returns a `ProcessReport`; nothing is dropped silently.
  Replay is bit-exact: a delayed measurement yields the same state as
  in-order processing (tested).
- Robust measurement handling (`qnav.filters.robust`): SciPy-free
  `chi2_quantile` (exact for dof 1–2, Wilson–Hilferty otherwise),
  Huber/Cauchy/Tukey weights, immutable `GatePolicy` (chi-square NIS gate
  with hard rejection or soft covariance inflation plus optional robust
  loss), `SensorMonitor` (quarantine after N consecutive rejections,
  hysteresis recovery, timeout detection), `detect_saturation`.
- `Eskf` accepts `gate=GatePolicy(...)` and per-sensor monitors
  (`set_monitor`); rejected/quarantined measurements leave the state
  untouched and are reported via `last_update.rejection_reason`.
  Default behavior (no gate) is unchanged.
- `Eskf` recovery actions: `inflate_covariance(factor, attitude_only=...)`
  and `reinitialize_from_vectors(...)` (deterministic FQA reinit, bias
  preserved or reset, covariance reset, history cleared); rollback via the
  existing `snapshot()`/`restore()`.
- Health now detects `DIVERGING` (sustained windowed mean NIS far above its
  chi-square mean) and, for `Eskf`, `UNOBSERVABLE` (all recently fused
  directions collinear — yaw about that axis unconstrained).
- Estimator contracts (`qnav.filters.contracts`): `Measurement`,
  `UpdateResult`, `InnovationStatistics`, `EstimatorHealth`,
  `EstimatorSnapshot` — exported from `qnav.filters`.
- Every attitude filter now supports `reset()` (deterministic
  as-constructed state), `snapshot()`/`restore()` (deep, type-checked),
  and a `health` property (INITIALIZING / HEALTHY / DEGRADED / INVALID,
  covering non-finite state and asymmetric/indefinite covariance).
- `Eskf` updates populate `last_update` (`UpdateResult` with innovation,
  innovation covariance, NIS, state correction) and per-sensor
  `innovation_stats`; `update_*` methods accept optional `timestamp` and
  `sensor_id` keywords. Legacy innovation return values are unchanged.
- Centralized input validation (`qnav._validate`, internal): finiteness,
  shape, unit-norm, rotation-matrix, positive-dt, monotonic-timestamp, and
  covariance (symmetry + PSD) checks with explicit `ValueError`/`TypeError`.
- All attitude filters now validate `predict(omega, dt)` inputs at the shared
  `AttitudeFilter.predict` boundary: non-finite rates, wrong shapes, and
  non-positive time steps raise `ValueError` instead of corrupting state.
- `Eskf` validates constructor inputs (noise densities >= 0, `P0` symmetric
  PSD 6x6) and measurement updates (`sigma` > 0, non-zero direction norms).
- Public type aliases: `qnav.types.ArrayLike`, `FloatArray`, `ScalarOrArray`.
- `py.typed` marker: qnav's inline annotations are now visible to mypy/pyright.
- Public API definition: `qnav.__all__` exports all subpackages and
  exceptions; import surface protected by `tests/test_public_api.py`.
- All README and getting-started examples are executed in CI
  (`tests/test_doc_examples.py`).
- CI: mypy job, NumPy 1.22 minimum-dependency job, NumPy 2.x latest job,
  Python 3.13, package build + metadata validation + clean-venv wheel
  installation smoke test, coverage floor (88%).

### Changed
- Scalar-accepting geodesy/heading/interpolation signatures retyped from
  `np.ndarray` to `ScalarOrArray`/`ArrayLike` (behavior unchanged).
- Version is now single-sourced from `qnav.__version__`
  (`pyproject.toml` reads it dynamically).

### Fixed
- README examples used non-existent APIs (`quest.solve`,
  `MagCalibration(ellipsoid)`, `FrameTransform(q=..., t=..., from_frame=...)`);
  all examples now run against the real API.
- `docs/getting_started.md` referenced non-existent
  `overlapping_allan_variance`, `check_all`, and a `magnitude=` keyword;
  corrected to `allan_deviation`, `qnav.validation.invariants` functions, and
  `intensity=`.
- Removed unverified performance and test-count claims from documentation.

## [0.1.0] - 2026-07-04

Initial release: attitude representations and SO(3) math, typed frames and
WGS-84 geodesy, heading, sensor models, calibration, 9 attitude-determination
solvers, 10 attitude filters, WMM2025, simulation, metrics, validation.
