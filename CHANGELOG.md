# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `GradientDescent` minimizes a scalar objective `f: Rⁿ → R` with a backtracking (Armijo) line
  search, so there is no learning rate to tune. The gradient is forward-mode autodiff by default;
  with the `alloc` feature, `GradientDescent::minimize_reverse_mode` uses one reverse-mode pass
  instead (#401).
- `MinimizationReport::try_covariance` and `MinimizationReport::try_unscaled_covariance` return the
  parameter covariance `s²·(JᵀJ)⁻¹` and `(JᵀJ)⁻¹` after a `LevenbergMarquardt` or `GaussNewton` fit,
  so a curve fit can say how well the data determine each parameter (#218).
- `Cholesky::log_determinant`, the sum of `2·ln L[i][i]`, which stays finite where `determinant`
  overflows, plus `Cholesky::rank_one_update` and `Cholesky::try_rank_one_downdate` for O(N²)
  updates of a factor (#210).
- Tape-based reverse-mode automatic differentiation behind the `alloc` feature: `Tape`, `TapeVar`,
  and `Adjoints` (implementing `Numeric` and `Primal`), plus one-call `gradient` and
  `value_and_gradient` helpers for O(1)-pass gradients of many-input functions (#47).
- `SE2::normalized` and `SE3::normalized` renormalize the rotation part and keep the translation, removing the drift a long composition chain adds (#377).
- `LogOddsGrid::belief_at_point` returns a world point's belief, or `None` off the grid, as
  `CostGrid::cost_at` does for cost (#380).
- `PrmWorkspace::edge` returns one roadmap edge as `(from, to, cost)`, or `None` past `edge_count()`, so callers can inspect the PRM graph (#381).
- `JointDescription::effort_limit` and `JointDescription::velocity_limit` return the URDF `<limit>` `effort` and `velocity`, `None` when absent or for MJCF (#382).
- `Pid::proportional_gain`, `Pid::integral_gain`, `Pid::derivative_gain`, `Pid::timestep` and `Pid::output_limits` return the configured gains, timestep and `(minimum, maximum)` output limits, so callers can log or check them.
- `Rk45`, `Rk4`, `Bisection` and `Brent` derive `Debug`, `Clone`, `Copy` and `PartialEq`, like the other configuration types, so a configured solver can be printed, compared and copied; `Rk4` also derives `Default` (#385).
- `Svd::numerical_rank`: the rank at the default cutoff `max(M, N) · ε · σ_max` that
  `pseudo_inverse` and `solve` use, so callers no longer pick a tolerance for `rank`.
- **Model setters and getters on the Kalman filters.** `KalmanFilter::set_covariance` and
  `ExtendedKalmanFilter::set_covariance` replace the state covariance. `KalmanFilter::set_model`
  replaces the whole `KalmanModel`, and `ExtendedKalmanFilter::set_model` replaces both noise
  covariances. `KalmanFilter` gains `state_transition`, `measurement_model`, `process_noise` and
  `measurement_noise`, and `ExtendedKalmanFilter` gains `process_noise` and `measurement_noise`.
  @Thiago316316 (#212)
- **Heap-backed Hessian.** With the `alloc` feature, `Hessian::evaluate_on_heap` returns the
  Hessian as a `Vec<Vec<_>>`, so a large result does not live on the stack. @Thiago316316 (#219)
- `MahonyFilter::proportional_gain` and `integral_gain`, and `MadgwickFilter::correction_gain` and
  `bias_gain`, read back the gains set by the `with_*` builders (#379).
- `Numeric::sin_cos` gives you `(sin, cos)` in one call. On `f32` and `Dual<f32>` both come out
  of one range reduction, so a rotation from an angle costs one trig call instead of two.
- `Twist::is_finite`, `Wrench::is_finite`, `Quaternion::is_finite`, `SE2::is_finite` and
  `SE3::is_finite` report whether every stored number is finite, so a non-finite value is rejected
  before it reaches a control loop (#376).

### Changed

- `f32` `sin` and `cos` don't go through `libm` anymore. They use a Cody–Waite reduction and the
  Cephes polynomials, all in `f32`, and stay within 2 ulp up to |x| = 4 (I swept every `f32` in
  that range). Bigger inputs still fall back to `libm`. `libm`'s `sinf` works in soft `f64`, which
  was the biggest single cost of the trig-heavy ticks on a Cortex-M4F.
- Faster on silicon. On the Nucleo-F411RE: mobile-robot tick 895 µs → 91 µs; Skydio X2 control
  tick 1.86 ms → 0.65 ms; Franka control tick 0.70 ms → 0.43 ms; `f32` MLP policy 0.53 ms →
  0.42 ms; Franka IK 151 ms → 30 ms; 101 PID updates 3.03 ms → 2.62 ms; CRBA 11.49 ms → 8.41 ms;
  the `Dual` RNEA column 30.79 ms → 24.72 ms. The Nucleo-H753ZI apps now build for the Cortex-M7,
  so `f64` runs on its double-precision FPU there (RNEA 2.07 ms → 0.11 ms).
- A few results can move in the last bit or two: `Pid`, RNEA, CRBA, ABA, the ESKF and EKF
  covariance updates, IK (one solve per step, and Cholesky when no damping is needed) and
  `Quaternion::transform_point` (now the Rodrigues form) use cheaper forms that are equal in exact
  arithmetic.
- `ErrorStateKalmanFilter::new` stores `(P + Pᵀ)/2`, so an asymmetric initial covariance comes
  back symmetric from `covariance()`.

### Fixed

- `Pid` with negative gains no longer winds up. The integral was held by the sign of the error, so a
  reverse-acting loop kept integrating past the output limit, and held the integral on the way back.
- `MotionProfilePlanner::plan` returns `MotionError::NonFinite` when finite displacement and limits
  overflow a phase or the resulting profile, instead of returning a profile containing `inf` or
  `NaN`.
- `durations_from_average_speed` returns `MotionError::NonFinite` when finite inputs overflow the
  computed segment duration, instead of succeeding with an infinite duration.
- `GridGeometry::cell_of` returns `None` for a NaN coordinate, not cell `(0, 0)`, so a NaN point no
  longer reads or marks that cell.
- **`Hessian` no longer marks entries with NaN.** `Hessian::evaluate` computes each entry of the
  upper triangle once and mirrors it, in place of a NaN sentinel for the entries not yet computed.
  @Thiago316316 (#219)

## [0.11.0] - 2026-11-24

This is the robot-arm release. RNEA, CRBA and ABA agree with Pinocchio to `1e-10` on three
microcontrollers, and a Franka Panda control tick with contact detection takes 0.70 ms on a
100 MHz Cortex-M4F. This release adds kinematic trees, inverse kinematics, articulated-body
dynamics, model-based arm controllers, motion profiles, path planning, mapping and MLP inference,
and it is the first release of `multicalc-robot-model` on crates.io.

- Site: <https://kmolan.github.io/multicalc-rust/>
- The showcases in the browser:
  [`3d_arm_torque`](https://kmolan.github.io/multicalc-rust/demos/viewer.html?showcase=3d_arm_torque),
  [`3d_drone_flight`](https://kmolan.github.io/multicalc-rust/demos/viewer.html?showcase=3d_drone_flight),
  [`3d_arm_ik`](https://kmolan.github.io/multicalc-rust/demos/viewer.html?showcase=3d_arm_ik) and
  [`2d_localization_obstacle_avoidance`](https://kmolan.github.io/multicalc-rust/demos/viewer.html?showcase=2d_localization_obstacle_avoidance).
  Each viewer plays a Rerun 0.33.1 recording at
  `https://kmolan.github.io/multicalc-rust/recordings/<showcase>.rrd`.
- The times on silicon:
  [`benchmarks/silicon.md`](https://github.com/kmolan/multicalc-rust/blob/v0.11.0/benchmarks/silicon.md)

### Added

- **Kinematic trees.** `KinematicTree` holds the joints of a robot in topological order, each
  attached to the world or to an earlier joint, in `MAX_JOINTS` fixed slots with no heap. `Joint`
  is revolute, continuous, prismatic, fixed or floating; a floating joint is the first joint only.
  `forward_kinematics` gives the world pose of each joint frame in one sweep, as a
  `KinematicTreeState`. The poses agree with MuJoCo. (#308, #318, #319)

- **Geometric Jacobians and singularity checks.** `KinematicTree::geometric_jacobian` gives a
  `KinematicJacobian`, the `6 × MAX_CONFIG` map from joint rates to the tool twist in `[v; ω]`
  order, in `JacobianFrame::World` or `JacobianFrame::Body`. `SingularityKind` names the half of
  the degenerate twist direction that dominates: `Positional`, `Rotational` or `Mixed`. (#308,
  #319)

- **Inverse kinematics.** `InverseKinematics` iterates the damped least-squares step
  `Δq = J⁺_λ·e` on the body-frame pose error. The damping `λ` increases near a singularity, each
  step stays inside the joint limits, and a `SecondaryObjective` acts in the null space of the
  task. `MultiStartInverseKinematics` solves from several seeds and keeps the distinct converged
  branches. The solutions agree with mink. (#316)

- **Collision queries.** `CollisionQuery` finds the smallest clearance between the sphere and
  capsule `Primitive`s on the frames of a tree, and between them and world-fixed obstacles, in
  `O(self² + self·environment)` with no heap. `sphere_sphere_distance`, `sphere_capsule_distance`
  and `capsule_capsule_distance` give the surface distance, negative on overlap. (#319)

- **Spatial algebra.** `SE3` acts on a `Twist`, a `Wrench` and a `SpatialInertia` (`act_twist`,
  `act_wrench`, `act_inertia` and their inverses). `Twist::cross` and `Twist::cross_wrench` are
  the spatial cross products `×` and `×*`. `SpatialInertia` gives `momentum`, `bias_wrench`,
  `kinetic_energy` and `combined`. The results agree with Pinocchio. (#332)

- **Articulated-body dynamics.** `ArticulatedBody` is a `KinematicTree` with one `SpatialInertia`
  for each joint slot, and gravity. `inverse_dynamics` (RNEA) gives
  `τ = H(q)·q̈ + C(q,q̇)·q̇ + G(q) + armature⊙q̈ + damping⊙q̇ + friction_loss⊙sign(q̇)`,
  `joint_space_inertia` (CRBA) gives `H(q)`, and `forward_dynamics` (ABA) gives `q̈`.
  `gravity_torque` and `bias_torque` give the parts of `τ`. `DynamicsWorkspace` keeps the ABA
  scratch off the stack. A floating base is refused. The results agree with Pinocchio, and with
  MuJoCo as a second reference. (#334)

- **Model-based arm controllers.** Four control laws on an `ArticulatedBody`, all generic over the
  scalar, so a `Dual` differentiates the law:
  - `JointPdController`: `τ = kp⊙e + kd⊙ė`, with `+ G(q)` as an option.
  - `ComputedTorqueController`: one RNEA pass at the reference acceleration, so
    `ë + kd⊙ė + kp⊙e = 0` for an exact model.
  - `JointImpedanceController`: a joint-space spring-damper on the natural inertia, with the bias
    terms cancelled.
  - `CartesianImpedanceController`: `τ = Jᵀ·(k⊙e + d⊙ė)` at a tool frame, with the bias terms
    cancelled.

  `JointReference` and `CartesianReference` give the desired motion for one tick. `PositionServo`
  models a joint that takes a position command, `q̈ = ω²·(q_cmd − q) − 2ζω·q̇`, discretized
  exactly. The torques agree with Pinocchio. (#337)

- **Motion profiles.** `MotionProfilePlanner` plans a time-optimal rest-to-rest move inside
  `ProfileLimits`: trapezoidal, or a seven-phase S-curve when a jerk limit is set.
  `MotionProfile::state_at` costs at most seven phase steps and one cubic evaluation, with no heap.
  `SynchronizedProfile` makes several axes arrive together: the slowest axis sets the pace, and
  the other axes are time-scaled. (#324)

- **URDF models and floating bases.** `multicalc-robot-model` reads URDF as well as MJCF into one
  `RobotModel`. `load_path` selects the reader from the file extension, and `load_str` from the
  root element. `RobotModel::kinematic_tree` and `RobotModel::articulated_body` give the
  `multicalc` types; a model with a free root body gets a floating first joint. URDF models agree
  with the parse of Pinocchio. (#318, #321)

- **Model viewer.** The `viewer` feature of `multicalc-robot-model` adds the `model_viewer`
  binary, which draws a model file in Rerun. The feature is off by default. (#339)

- **`ARCHITECTURE.md`.** The crates, the domains and the dependency graph between the domains.
  (#373)

- **Showcase recordings.** With `MULTICALC_RECORD=<path>`, a showcase writes a 20 s `.rrd` file in
  place of the live viewer. The site plays each recording in the browser.
- **`multicalc-robot-model` on crates.io.** The MJCF and URDF reader releases with `multicalc`, at
  the same version. A tree's const generics are a capacity, so one binary loads each model up to
  that size.
- **`3d_arm_torque` showcase.** A Franka Panda on 1 kHz computed torque, with a payload that its
  model lacks and random pushes at the hand. `τ = τ_computed − r`, with `r` from
  `MomentumObserver`, holds the path.
- **Sensorless contact detection.** `MomentumObserver` estimates the external joint torque from
  `q`, `q̇` and the applied torque: `ṙ = K ⊙ (τ_ext − r)`, stable for every `K·dt > 0`.
  `ArticulatedBody::generalized_momentum_and_bias` gives `p = H·q̇` and
  `β = G − Cᵀ·q̇ + damping⊙q̇ + friction_loss⊙sign(q̇)` in one O(n) pass, checked against
  Pinocchio. New `DynamicsError` variants: `NonPositiveGain`, `NonPositiveTimestep`.
- **A checked rigid-body state derivative.** `RigidBody::try_state_derivative` reports
  `DynamicsError::DegenerateOrientation` when a state's four orientation numbers normalize to
  nothing, a case the infallible `state_derivative` answers with an all-zero derivative that an
  integrator reads as a body at rest — quietly freezing the run instead of stopping it.
  @maskjelly (#286)
- **Rotor lag thrust limits.** `RotorLag::try_with_thrust_limits` gives the lag the same thrust
  limits the mixer was built with, and `stepped`, `stepped_over` and `with_thrusts` hold the state
  inside them, so a command stepped straight into the lag can no longer leave it giving a thrust
  the rotor could not physically produce — the mixer's clamp is no longer undone one stage
  downstream. @maskjelly (#292)
- **`no_std` MLP inference for learned policies.** `Layer` runs one dense layer of a multi-layer
  perceptron — `activation(weights · input + biases)` — over a `MatrixView` of weights and a
  `VectorView` of biases, so a policy exported as one flat buffer is read where it sits instead of
  being copied onto the stack. `Activation` picks the scalar nonlinearity: `Relu`, `Tanh`, or
  `Identity`. `ParameterCursor` walks a flat export one layer at a time, so the offsets follow from
  the shapes the caller declares rather than being written out by hand, and a layer that runs off
  the end leaves the read position where it was. Layer widths are const parameters, so a mismatched
  chain fails to compile. Checked end to end against numpy goldens — a sampled 22→64→64→4 policy
  with its hidden activations stored, plus an activation table pinning each nonlinearity at zero,
  at an ordinary value and where `Tanh` saturates — at both precisions on the host.
  @Thiago316316 (#83)
- **Path planning.** A new `planning` module: `GridPlanner` runs Dijkstra, A\*, weighted A\* and
  any-angle Theta\* over any `OccupancyMap`, and `Rrt`, `RrtStar` and `Prm` sample a continuous
  `StateSpace` with the validity check injected as a closure. What a search charges for entering a
  cell is a `TraversalCost`: `UniformCost` over a plain map, `CostmapCost` over an inflation
  costmap. An unknown cell is impassable by default, so a planner will not route confidently
  through space no sensor has seen. Every search runs in a caller-owned fixed-capacity workspace,
  so nothing allocates and the planners work in the default `no_std` build; the plan comes back as
  a `PolylinePath` ready for `MinimumSnapPlanner` and `pure_pursuit_curvature`. Errors are the new
  `PlanningError`. (#342)

- **Mapping a robot can build and plan against.** `OccupancyGrid` is a bit-packed occupancy grid
  sized at compile time — one bit a cell, so a 128×128 map is 2 KB against `DynamicOccupancyGrid`'s
  16 KB, and it needs no heap. `LogOddsGrid` is the map a robot builds for itself, folding each
  range scan in by addition in log-odds and clamping so a cell recovers once a transient obstacle
  leaves. `CellState` distinguishes free from blocked from not-yet-observed, as a *provided* trait
  method, so every existing map compiles and behaves unchanged. `DistanceField` is the exact
  Euclidean distance transform by Felzenszwalb–Huttenlocher — two separable lower-envelope passes,
  O(cells), with a bilinear query that is exactly differentiable by swapping the scalar — and
  `CostGrid` inflates it into a costmap. `OccupancyMap` gains `geometry`, `cast_scan` and
  `scan_endpoints`, and the beam traversal is now a `RayWalk` iterator on the shared
  `GridGeometry`. `estimation` gains `LikelihoodFieldModel` and
  `MonteCarloLocalizer::update_against_field`, which scores a scan with one field lookup a beam in
  place of a ray cast a beam a particle. (#342)

- **Zero-copy matrix and vector views.** `Matrix::view` / `view_mut` and `Vector::view` /
  `view_mut` hand out `MatrixView` / `VectorView` and their `Mut` counterparts: a flat slice, an
  offset, and a stride per axis. Transpose, submatrix, row, column, diagonal, segment, and the
  splits are index arithmetic; only `to_matrix` / `to_vector` copies. No `Index` impl — fallible
  calls return `Result<_, LinalgError>` carrying the new `OutOfBounds`, so nothing on a view
  panics. `MatrixView::try_mul` takes a `VectorView` into an owned `Vector`, reading both
  operands where they lie. `Matrix::submatrix` and `set_submatrix` become `try_submatrix` and
  `try_set_submatrix`, reporting the same error. @Thiago316316 (#62)

- **Brent root finding.** `Brent` combines bracketed convergence with secant and inverse
  quadratic interpolation steps for scalar equations. @snowyukitty (#323)

- **Jointed robots from MuJoCo model files.** `multicalc-robot-model` reads the whole body tree a
  model file describes — hinge and sliding joints with their axes, turning points and travel, the
  settings a default block supplies to every body below it, files that pull in other files, and mass
  properties stated either as three numbers or nine. `RobotModel::kinematic_tree` turns it into a
  `KinematicTree`, and `kinematic_tree_to` gives the chain down to one body you name, so an arm can
  be read without its gripper. Travel limits, the resting reading, armature, damping and friction
  come across with the model.

- **A model written out as Rust.** `RobotModel::to_rust_source` writes a model as source that
  builds the same tree, so a program on a chip never reads a file.

- **Capsule and cylinder geoms are measured rather than refused.** `multicalc-robot-model` works a
  body's mass and inertia out of the two primitives Menagerie leans on hardest for link geometry,
  from their closed forms — a cylinder as a disc across and a bar along, a capsule as that barrel
  plus the two hemispheres capping it, carried out to where they sit. Every number is checked
  against MuJoCo's own compile of the same geom. A size that is not a radius and a half-length is
  still refused. @Thiago316316 (#313)

- **A shape can state where its axis starts and stops.** `fromto` gives a capsule or a cylinder its
  length, its place and its facing from the two ends of its axis, which is how link geometry is
  usually written, and it comes down a `<default>` block like any other geom setting. Ends given
  alongside a `pos`, ends in the same place, and ends on a form this loader has not checked against
  the compiler are all refused by name. @Thiago316316 (#313)

- **All five ways a model file states which way something faces.** `euler`, `axisangle`, `xyaxes`
  and `zaxis` join `quat` on every element `multicalc-robot-model` reads a turn from — bodies,
  geoms, inertials, and the `<default>` blocks that supply them. `<compiler angle>` now reaches the
  two forms written in angles, and `<compiler eulerseq>` says which axes a `euler` turns about and
  whether each rides along with the turns before it or stands still. Every form is checked against
  MuJoCo's own compile of the same file, down to the frame it settles on for a `zaxis` pointing
  straight down. An element stating its facing two ways at once is refused rather than silently read
  one way. @Thiago316316 (#320)

- **A record of what a model file was loaded without.** `RigidBodyModel::ignored` names the
  top-level sections `multicalc-robot-model` read nothing out of — tendons, actuators, sensors,
  contact pairs and the rest — sorted and without repeats, so a caller can tell a model that loaded
  whole from one that loaded minus the half that mattered. Anything that could change a mass is
  still refused outright rather than recorded. @Thiago316316 (#305) - **Host-only Python bindings.**
  `multicalc-py` is a workspace crate (`publish = false`) with a thin PyO3/maturin surface over a
  slice of crate-root `multicalc` (`f64` only, sizes fixed in the type name). Import `multicalc_py`.
  Not published to crates.io or PyPI. @rtmongold (#330) - **Checked on three microcontrollers.**
  Franka Panda RNEA, CRBA and ABA agree with Pinocchio to `1e-10` on a Cortex-M4F, a Cortex-M33 and
  an RV32IMC. One `Dual` pass there gives the exact `∂τ/∂q̈ = H`. The arm, drone and mobile-robot
  control ticks and an MLP policy also run on them, and each run checks each answer. On a 100 MHz
  Cortex-M4F in `f32`, the Franka computed-torque tick with the momentum observer takes 0.70 ms.
  [`benchmarks/silicon.md`](https://github.com/kmolan/multicalc-rust/blob/v0.11.0/benchmarks/silicon.md)
  has the times.

- **Input limits on `Lqr`.** `with_input_limits` sets per-input limits. `control_limited` and
  `control_tracking_limited` return a `LimitedOutput` with the clamped input and a flag for each
  input that hit a limit. (#289)

- **Integral term and torque limits on the attitude controller.**
  `GeometricAttitudeController::with_integral` adds `−k_I·∫e dt`, so a constant disturbance torque
  leaves no steady attitude error. `with_torque_limits` sets per-axis limits. `update` applies
  both, holds the integral on a limited axis, and returns a `LimitedOutput`. (#290)

- **Checked `Rk4` calls.** `Rk4::try_step` and `Rk4::try_integrate` return
  `IntegrateError::NonFinite` at the first state that is not finite. The observer of
  `try_integrate` sees only finite states. `step` and `integrate` do not change. (#158)

- **Checked `settle_to` on the biquad filters.** `Biquad`, `BiquadCascade` and `MultiChannelBiquad`
  have `try_settle_to`. It refuses a non-finite value with `SignalError::NonFinite`, and weights
  that are not stable with the new `SignalError::UnstableCoefficients`. Weights with
  `1 + a₁ + a₂ = 0` made `settle_to` fill the state with infinities. (#285)

- **Particle filter spread and reseed.** `ParticleFilter::covariance` gives the weighted
  covariance `Σ wᵢ·(xᵢ − μ)(xᵢ − μ)ᵀ`. `ParticleFilter::reseed` draws a fresh cloud from a mean and
  a covariance and resets the weights, for recovery after the robot moves without a model of the
  move. (#213)

- **Array conversions and scaling on the spatial types.** `Quaternion` converts from and to
  `[w, x, y, z]`. `Twist` and `Wrench` convert from and to `[T; 6]`, and `*` by a scalar scales
  them as `scale` does. (#164)

- **An innovation gate on the Kalman filters.** `KalmanFilter`, `ExtendedKalmanFilter`,
  `UnscentedKalmanFilter` and `ErrorStateKalmanFilter` have `with_innovation_gate(threshold)`.
  An update with `yᵀ·S⁻¹·y > threshold` returns the new `EstimationError::MeasurementRejected`.
  The state and the covariance do not change, and the innovation records the rejected
  measurement. A single outlier no longer pulls the covariance down around a wrong state. (#277)

- **`CITATION.cff`.** GitHub shows a citation for the repository.

- **A tilt limit on the thrust command.** `thrust_command_from_acceleration_with_tilt_limit` caps
  the angle between the thrust axis and +z at a `max_tilt` in `(0, π/2)`, and scales the lateral
  part of the acceleration down to fit. `ThrustCommand::tilt_bound` is `true` when the cap
  applied. @naseem173 (#348)

- **Iteration budgets on the doubling solvers.** `solve_discrete_riccati_with_budget`,
  `solve_discrete_lyapunov_with_budget` and `symmetric_eigendecomposition_with_budget` take the
  pass limit from the caller. The calls without a budget use 64, 64 and 60. @nleonh (#349)

- **A checked `stepped_over` on `RotorLag`.** `RotorLag::try_stepped_over` returns
  `PlantError::NonFinite` or `PlantError::NonPositiveTimestep` for a bad timestep, and the lag
  does not change. A negative timestep gives `exp(−Δt/τ) > 1`, so the lag grows without bound.
  @naseem173 (#350)

- **Checked calls on the signal filters.** Each filter has `filter_checked`, and `Deadband` and
  `Hysteresis` have `apply_checked` and `update_checked`. Each returns `SignalError::NonFinite` for
  a NaN or an infinite sample, and the filter state does not change. @solus161 (#338)

### Changed

- **MSRV 1.92.** The minimum supported Rust version changed from 1.85 to 1.92. (#339)

- **`multicalc-mjcf` is `multicalc-robot-model`.** The crate reads URDF as well as MJCF. Replace
  `multicalc_mjcf::` with `multicalc_robot_model::`. (#321)

- **`ModelError::UnsupportedOrientation` is gone**, replaced by `MultipleOrientations` for an element
  that states its facing more than one way. Nothing is refused for the form it was written in any
  more. A new `FullInertiaWithOrientation` refuses an `<inertial>` that states a full tensor beside
  a turn: a full tensor already stands in the body's own axes, so the turn names no frame, and
  MuJoCo refuses the pair rather than reading one and dropping the other. @Thiago316316 (#320)

- **`ExponentialMap::integrate_attitude` now returns `Result<SO3<T>, IntegrateError>`** instead of
  `SO3<T>`. This is a breaking change to the signature: callers must handle or unwrap the result.
  @naseem173 (#307)
- **`BiquadCoefficients::magnitude_at`, `magnitude_in_decibels_at`, `phase_at`, and `delay_at`, and
  the same four on `BiquadCascade`, now return `Result<T, SignalError>`** instead of `T`. This is a
  breaking change to the signature: callers must handle or unwrap the result. @naseem173
  (#331)
- `RigidBodyModel` is now `RobotModel`, holding every body a file describes rather than one. A
  single free body is read as a model of one body: `model.body_named("x2")` in place of the
  accessors that used to sit on the model itself.

- The `3d_arm_ik` showcase now runs on a Franka Panda read from its MuJoCo model file, in place of
  the earlier synthetic 8-link arm.

- **PolylinePath.** Cache the cumulative arc length for each waypoint in `PolylinePath`. It
  enhances the performance of `lookahead_point`. @SummerGram (#224)

- **Identifier length lint and public API renames.** Workspace Clippy `min_ident_chars` is now
  enabled (threshold 2). Downstream code must update these symbols:
  - `multicalc::c` → `multicalc::constant`
  - `Svd::u()` / `Svd::v()` → `Svd::left()` / `Svd::right()`
  - `Matrix::lu()` → `Matrix::lu_decompose()`
  - `ModelError::Io` → `ModelError::FileRead` (`multicalc-robot-model`) @rtmongold (#328)

- **Shortest-path attitude error.** `GeometricAttitudeController::attitude_error` and `torque` use
  `e = 2·sgn(w)·q_v` of `q = q_dᶜ ⊗ q_b`. The error points along the shorter rotation and is
  largest at a half turn, so a body that starts inverted does not stall. For a small error, the
  result agrees with `vee(R_dᵀ·R − Rᵀ·R_d)/2` to first order. (#287)

- **The mixer keeps the torque before the collective thrust.** `MultirotorMixer::rotor_thrusts`
  moves the collective, up or down, into the interval where the commanded torque fits. When no
  collective fits, it cuts yaw first, then roll and pitch together. The clamp of each rotor in
  turn changed the produced torque when a rotor saturated. The new
  `RotorCommands::shortfall` gives the part of the command that the thrusts do not produce.
  (#278)

- **`ErrorStateKalmanFilter::update_other` takes an `innovation_gate: Option<T>` argument.**
  This is a breaking change to the signature. Pass `None` for no gate, or the chi-square quantile
  for the width of the sensor. (#277)

### Fixed

- **Sturm-chain scaling.** Root counting and isolation normalize each chain entry by a positive
  coefficient norm, preserving signs while preventing a finite, rescaled polynomial from silently
  losing its real roots when the derivative or remainder arithmetic overflows. @KSHITIZ6341 (#295)

- **`RunningMedian` rejects a NaN at the window boundary.** Its insertion sort compared with `>`,
  false in both directions against a NaN, so one NaN in the window left it unsorted and the middle
  slot answered with an arbitrary finite value — the one filter meant to discard a wild lidar
  return was defeated by exactly that. A NaN now never enters the window: the median holds at the
  samples already accepted, `filter_checked` reports the rejection, and infinities are unchanged,
  since the sort handles them. @maskjelly (#284)

- **Large-circle occupancy rims.** `occupy_circle` now derives its sample count from a maximum
  arc length relative to grid resolution, replacing its fixed minimum angular step so large rims
  remain closed to ray casts. Non-finite radii now leave the map unchanged. @andrew-mott (#296)

- **Finite-difference step scaling and validation.** Default steps now follow the scalar type's
  machine epsilon and the chosen stencil, improving `f32` accuracy. Negative and non-finite steps
  are rejected instead of reversing the stencil or returning NaN. @henriquejsza (#329)

- **`ExponentialMap::integrate_attitude` input validation.** A non-finite timestep, a
  non-positive timestep, or a non-finite rate from the caller's `angular_rate_at` callback
  used to silently produce a NaN orientation or integrate backwards without comment.
  `integrate_attitude` now returns the new `IntegrateError::NonPositiveTimestep` or the
  existing `IntegrateError::NonFinite` instead. `attitude_step` and
  `attitude_step_with_angular_acceleration` stay infallible, as they sit on
  `RigidBody::stepped`'s panic-free per-tick path; their behavior with non-finite or
  non-positive input is now documented instead of silent. @naseem173 (#307)

- Particle filters floor an underflowed zero weight at the scalar's smallest positive value before
  the next update, allowing that particle to recover when later measurements favor it.
  @fzlzjerry (#276)

- **Biquad response queries no longer alias past Nyquist.** `magnitude_at`, `phase_at`, and the
  other response queries on `BiquadCoefficients` and `BiquadCascade` used to accept any frequency,
  including one at or past half the sampling rate, and silently return the aliased reading. They
  now return `SignalError::FrequencyOutOfRange` there and `SignalError::NonFinite` for a
  non-finite frequency, the same way the design constructors already refuse those. @naseem173
  (#331)

- **Iterative Config Total Iterations.** Auto-align iteration counts to the composite rules below
  12k. @SummerGram (#322)

- Root counting and isolation return no roots for a nonzero constant polynomial with unused
  higher-order coefficient slots, instead of underflowing the Sturm-chain index and panicking.
  @KSHITIZ6341 (#361)

- **LQR certificate for a semidefinite state cost.** `Lqr::certify_stability` solves
  `A_clᵀ·P·A_cl − P + I = 0`. A stable loop certifies when `state_cost` does not see a stable mode.
  Such a loop returned `NotPositiveDefinite` before. (#288)

- **`Newton` rejects a negligible derivative.** `Newton::solve` returns `Linalg(Singular)` when
  `|f'(x)|·(1 + |x|) ≤ ε·|f(x)|`. Only an exactly zero derivative caused this error before, so a
  derivative such as `1e-240` sent the iterate to about `1e240`. (#206)

- **Scale-safe small matrix inverses.** `Matrix::inverse` normalizes a 1×1 to 4×4 matrix by its
  largest entry before the determinant test. A regular 3×3 matrix scaled by `1e150` gave a NaN
  inverse, a singular one passed, and a regular one scaled by `1e-150` failed. A 1×1 inverse of
  `1e-310` returned infinity. Each case now gives the correct result or `Singular`, and a
  non-finite entry gives `NonFinite`. (#208)

- **Quartic roots with a small odd term.** `Polynomial<5>::real_roots` polishes the resolvent root
  with up to two Newton steps before the Ferrari split. `x⁴ + x² + 1e-10·x − 2` returned
  `NonFinite`, and `x⁴ + x² + 1e-5·x` returned no real roots. Both now give their two real roots.
  (#281)

- **Mixer rank check at both precisions.** `MultirotorMixer::new` finds the rank of the allocation
  from its singular values, `σ > rotor_count·ε·σ_max`, instead of a fixed `1e-4` round-trip bar.
  `f32` rejected an X layout with a 150 m half span, or with a torque ratio of `1e-4`, that `f64`
  accepted. (#301)

- **`real_roots_in` checks its arguments.** `Polynomial::real_roots_in` returns
  `PolynomialError::NonFinite` for a non-finite bound or tolerance, `ToleranceNotPositive` for a
  tolerance `≤ 0`, and `RangeReversed` for `lower > upper`. A NaN tolerance returned the midpoint
  of the range as a root. @naseem173 (#310)

- **`line_integral_partial_2d` and `line_integral_partial_3d` check the index.** An index past the
  dimension returns `IntegrateError::IndexOutOfRange`. It caused a panic. @VG-Fish (#341)

- **Index checks on `Jet`.** `Jet::coefficient` and `Jet::derivative` panic with a message that
  names the index and the order when `k ≥ N`. `Jet::constant` does not compile for `N = 0`.
  @VedantMadane (#336)

### Contributors

Thank you to the 14 contributors to this release: @andrew-mott, @fzlzjerry, @henriquejsza,
@KSHITIZ6341, @maskjelly, @naseem173, @nleonh, @rtmongold, @snowyukitty, @solus161, @SummerGram,
@Thiago316316, @VedantMadane and @VG-Fish.

## [0.10.0] - 2026-08-09

A feature release adding signal processing, polynomials and minimum-snap trajectories, LQR and
geometric attitude control, error-state Kalman filtering and AHRS attitude filters, rigid-body
dynamics, occupancy mapping, and MuJoCo model loading.

### Added

- **Signal processing.** A `signal_processing` module: `OnePoleLowPass` by smoothing weight or
  cutoff, `BiquadCoefficients` / `Biquad` for low-pass, high-pass, band-pass, and notch shapes,
  `BiquadCascade` and `MultiChannelBiquad` with `harmonic_notch_coefficients` for a frequency and
  the multiples above it, `MovingAverage` and `RunningMedian`, `SavitzkyGolay` for value, slope, and
  bend across a window, and `Deadband` / `Hysteresis` / `SlewRateLimiter` for conditioning. Each one
  is checked at construction, so every call after that is total. Ships with a `signal_filters` demo
  and fixtures checked against SciPy. @kmolan (#249)
- **Polynomials.** A `polynomial` module: `Polynomial` evaluating value and derivatives in one pass,
  `RealRoots` in closed form up to the fourth power with `count_real_roots` / `real_roots_in` past
  it, `PiecewisePolynomial`, and `MultivariatePolynomial` / `MultivariateTerm` held as terms so size
  grows with term count rather than degree. Operations that grow — multiply, compose, divide — take
  the output size from the caller and report when it is too small, through the new
  `PolynomialError`. Allocation-free and `no_std`. Also adds `MinimumSnapPlanner` and
  `durations_from_average_speed` to `motion`, for a smooth trajectory through waypoints.
  @kmolan (#250)
- **LQR and geometric attitude control.** `Lqr` for optimal linear state feedback, with `gain`,
  `closed_loop`, `cost_to_go`, `control` / `control_tracking`, and `certify_stability` to confirm
  the loop it closes settles. `GeometricAttitudeController` for attitude control directly on
  rotations, and `thrust_command_from_acceleration` / `ThrustCommand` for how to point and how hard
  to push, which is what joins a position loop to an attitude loop. Underneath,
  `solve_discrete_riccati` and `solve_discrete_lyapunov` in `linear_algebra`, plus `ControlError`
  variants for the gains and inertias that do not describe a usable controller. Checked against
  SciPy and exercised in a `control_loops` demo. @kmolan (#256)
- **Unscented Kalman filter.** `UnscentedKalmanFilter` handles a curved model by pushing a spread of
  points through it and rebuilding the estimate from where they land, so the model is never
  differentiated and does not have to be smooth. Tuning through `with_scaling` and
  `with_regularization`, both of which reject a value that does not describe a usable spread with
  the new `EstimationError::InvalidTuning`. Checked against FilterPy. @kmolan (#78)
- **Error-state Kalman filter.** `ErrorStateKalmanFilter` with `NominalState`, `NominalStateFn`, and
  `ImuNoise` keeps position, velocity, orientation, and the two IMU biases as a nominal state that
  the filter only ever corrects by a small error, so orientation stays a true rotation through the
  update. Ships with an `error_state_estimation` demo and fixtures for an IMU trajectory. @kmolan (#260)
- **AHRS attitude filters.** `MadgwickFilter` and `MahonyFilter` hold orientation from a rate
  sensor, an accelerometer, and optionally a magnetometer, with `step` /
  `step_without_magnetometer`, tunable gains, and reference directions set by
  `with_reference_directions`. Ships with an `attitude_filter` demo. @kmolan (#262)
- **Orientation integrator.** `ExponentialMap` turns a body's orientation forward by the turn it
  makes over the step, so what comes back is still a true rotation with nothing to scale back —
  `attitude_step` at a steady turn rate, `attitude_step_with_angular_acceleration` and
  `integrate_attitude` using the rate half way through the step. `RigidBody::stepped` moves a whole
  free body one tick forward the same way. Both are coarser than `Rk4`, which is the trade for an
  orientation that never drifts. @kmolan (#261)
- **Rigid-body inertia and the free joint.** `SpatialInertia` for a body's mass, balance point, and
  resistance to spinning, and `FreeJointState` for the pose and velocity of a body free to move in
  all six directions, with a `SpatialError` for the mass properties that do not describe a usable
  body. @kmolan (#259)
- **Rotor lag.** `RotorLag` in `plant` carries the delay between a commanded thrust and the thrust a
  rotor actually makes, as a first-order lag over a fixed timestep, with `stepped`, `stepped_over`,
  and `rate` for use inside an integrator. A time constant or timestep that does not describe a
  usable rotor is rejected with `PlantError`. @kmolan (#265)
- **Occupancy mapping.** A `mapping` module holding what used to live in the demos: `OccupancyMap`
  for size, placement, blocked cells, and how far a beam travels, `MutableOccupancyMap` for marking
  points, lines, and circles, `DynamicOccupancyGrid` for large heap-backed maps under `alloc`, and
  `ScanGeometry` for the directions a forward-facing scan points. `MonteCarloLocalizer` with
  `BeamModel` and `InitialParticleCloud` moves into `estimation` alongside the `ConstantTurnAndSpeed`
  and `DirectMeasurement` models and `residual_with_wrapped_angles`. @kmolan (#270)
- **Symmetric eigendecomposition.** `Matrix::symmetric_eigendecomposition` gives the eigenvalues of
  a symmetric matrix, largest first, together with the directions belonging to them, by rotating
  away the off-diagonal entries a pair at a time. `clamped` raises every eigenvalue to a floor and
  rebuilds the matrix, which is what turns a covariance that has drifted below zero back into one a
  filter can keep using. A matrix that does not read the same across the diagonal is rejected with
  the new `LinalgError::NotSymmetric`. @kmolan (#255)
- **MuJoCo model loading.** A `multicalc-mjcf` crate reading one free-floating body out of an MJCF
  file, working the mass out from the shapes where the file does not state it, checked against
  MuJoCo's own compile of the same file. Ships with a `model_ingestion` demo. @kmolan (#241)
- `Vector2D` / `Vector3D` / `Vector6D` and `Matrix2D` / `Matrix3D` / `Matrix4D` / `Matrix6D`
  aliases for the vector and matrix sizes used most, so a call site writes `Vector3D<T>` rather
  than `Vector<3, T>`. Each names the same type as the long spelling, so the two mix freely and
  nothing existing has to change. @kmolan (#241)
- `Numeric` gains `cbrt`, `expm1`, `ln_1p`, `log2`, `log10`, `ceil`, `trunc`, `clamp`, `wrap_to_pi`,
  `to_radians`, `to_degrees`, and `is_infinite`, implemented for `Dual`, `HyperDual`, and `Jet`
  alongside the plain floats. @birchmd (#245)
- Add `Matrix` methods: `trace`, `frobenius_norm`, `from_diagonal` @birchmd (#191)
- Add `Vector` methods: `normalize`, `normalized`, `map` @birchmd (#191)
- Add impl Div<T> where T: Numeric for `Matrix` and `Vector` @birchmd (#191)
- Add `SO2` methods `norm` and `normalized` @elias-taufer (#239)
- `Quaternion::from_two_vectors`, `Quaternion::rotation_angle_to`, and `Quaternion::inverse_transform_point`. @TomPlanche (#214)
- Add `Default` trait implementation for spatial types `Quaternion`, `SO2`, `SO3`, `SE2`, `SE3`, `Twist`, `Wrench`. @elias-taufer (#244)
- `vector!` and `matrix!` take a repeat form, so `vector![1.0; 3]` and `matrix![[1.0; 2]; 2]` build
  a filled vector or matrix without spelling out every entry. @kirloo (#268)
- A `3d_drone_flight` showcase demo flying a lap in three dimensions, on the `x2` MuJoCo model,
  with the 3D IMU, magnetic compass, satellite navigation, and height rangefinder sims it needs.
  @kmolan (#274)
- Documentation for `Matrix::symmetric_positive_definite`. @kmolan (#236)

### Changed

- Apply `#[must_use]` consistently across `multicalc` (and `multicalc-mjcf`) on
  value-returning accessors, builders, and helpers, so discarded results warn under
  `unused_must_use`. Engine constructors and returns already covered by `Result` /
  `Vector` / `Matrix` stay unmarked. @rtmongold (#251)
- Apply `#[must_use]` consistently across demos and host tools (`testkit`, `qa`) on
  value-returning accessors, queries, and helpers, so discarded results warn under
  `unused_must_use`. Returns already covered by `Result` / `Vector` / `Matrix`
  stay unmarked; `embedded-smoke` is excluded. @rtmongold (#258)
- `RandomSource::standard_normal` is now generic, uses the Marsaglia polar method to avoid
  trigonometry functions, and caches values to save work. @kirloo (#223)
- The Lie-group small-angle switch now uses a threshold derived per series rather than one shared
  constant, so the left Jacobian of `SO3`, its inverse, and the `SE3` Q matrix each change over at
  the angle their own truncation error justifies. A `bootstrap_thresholds` run in `qa` sweeps the
  angle range to derive them, and the tests check both sides of each threshold against mpmath.
  @solus161 (#271)
- `GUIDE.md` is split into per-topic tutorials under `crates/multicalc/tutorials/`, so a reader
  lands on the one page they need. @kmolan (#263)

### Fixed

- LU factorization now distinguishes an exactly singular pivot from one that is negligible
  relative to the matrix, rejecting unreliable solves and inverses while preserving a nonzero
  determinant. @LunaMeerkats (#207)
- Matrix constructors for `SO2` and `SO3` now reject reflections, shears, and scaling, while `SE2`
  and `SE3` also reject non-homogeneous bottom rows and non-finite translations. @LunaMeerkats (#209)
- `Matrix::expm` now rejects non-finite inputs before entering its scaling loop. @LunaMeerkats (#202)
- `ResamplingScheme::resample_indices` now leaves output indices untouched for empty weights
  instead of panicking. @LunaMeerkats (#204)
- `zoh` and `van_loan` now reject negative or non-finite timesteps before constructing their
  augmented matrices. @LunaMeerkats (#203)
- Silence `unused_must_use` in `embedded-smoke`'s LQR identity check by discading the Lyapunov
  certificate after `expect`. @rtmongold (#272)
- Install QEMU per bare-metal matrix target so thumb legs do not apt-upgrade shared modules under
  a cached `qemu-system-arm` after Ubuntu QEMU bumps. @rtmongold (#273)
- Discard the filtered value in the `signal_filters` demo so it builds under `unused_must_use`.
  @kmolan (#253)

### Removed

- `SolveError::DidNotConverge` no longer carries a `residual` field, and the `Primal` bound it
  forced on the root-finding and optimization paths that return it is gone. @solus161 (#246)
- The `curve_fit_record` demo, the demos' CSV sink, and `demos/plot.py`, replaced by the Rerun
  sink the showcase demos use. @kmolan (#274)

## [0.9.0] - 2026-07-26

A feature release adding state estimation, feedback control, wheeled kinematics, and
waypoint paths, plus a prelude and one-call entry points for the calculus core.

### Added

- Const-evaluable solver constructors, AutoDiff `new()`, and Gaussian quadrature node
  tables / `nodes`. @rtmongold (#168)
- Add `Vector`/`Matrix` `get` / `get_mut`, `Matrix::try_row` / `try_column`, and
  `Matrix::as_mut_slice_rows`. @rtmongold (#185)
- **Kinematics.** A `kinematics` module with `DifferentialDrive`, a unicycle model, and
  dead-reckoning odometry, plus a `kinematics` demo. @kmolan (#170)
- **State estimation.** An `estimation` module with `KalmanFilter` and
  `ExtendedKalmanFilter` (the latter differentiating its nonlinear models for the
  Jacobians each step), a `CovarianceUpdate` choice for how the covariance is recomputed,
  cross-validation fixtures, and an `estimation` demo. @kmolan (#175)
- **Particle filter.** A bootstrap/SIR `ParticleFilter` with pluggable resampling and
  measurement likelihood, behind the `alloc` feature. @kmolan (#188)
- **Control.** A `control` module with `Pid`, a one-pole derivative filter
  (`OnePoleLowPass`), and the pure-pursuit path-following law. @kmolan (#179)
- **Follow-the-gap.** A reactive obstacle-avoidance controller in `control`, with an
  `avoidance` demo. @kmolan (#188)
- **Waypoint paths.** A `motion` module with `PolylinePath` and its arc-length,
  closest-point, and lookahead queries. @kmolan (#179)
- **Random numbers.** A `random` module with the `RandomSource` trait and the seedable
  `Pcg32` generator, giving uniform and normal draws without a heap or `std`. @kmolan (#188)
- **Prelude and one-call functions.** `multicalc::prelude` for the traits and short
  functions worth importing together, plus `derivative`, `second_derivative`, `partial`,
  and `integral`, which need no configured backend. @kmolan (#198)
- **General N×N determinant and inverse.** Sizes past 4×4 now factor through LU instead of
  being unsupported; small sizes keep their closed forms. @kirloo (#184)
- **3D surface flux integral.** `flux_integral_3d` and `flux_integral_3d_custom`.
  @mubasharameen485-cloud (#172)
- Property tests that LU and QR factorizations reconstruct their input matrix.
  @yvoolab (#189)
- A localization and obstacle-avoidance lap demo, with simulated lidar, an occupancy grid,
  a particle-filter localizer, latency benchmarks, and embedded smoke fixtures.
  @kmolan (#192)
- docs.rs now builds with all features so gated items appear in the published docs.
  @kmolan (#197)

### Fixed

- Iterative integrators return `IntegrateError::LimitsIllDefined` instead of `NaN`
  if `classify` fails after validation. @rtmongold (#171)
- RK45 now handles zero-dimensional states without producing NaN norms.
  @terminalchai (#174)
- 2×2/3×3/4×4 `Matrix::inverse` reject near-singular inputs via an
  `EPSILON`-scaled det check instead of exact `det == 0`. @rtmongold (#181)
- Spatial small-angle Taylor cutoffs use `30 · EPSILON` and `(30 · EPSILON)²`
  instead of fixed `1e-6` / `1e-12`. @rtmongold (#190)
- The iterative and Gaussian integrators check their samples and return
  `IntegrateError::NonFinite`, instead of letting a blown-up integrand propagate into a
  garbage result. @SAY-5 (#180)
- The multi-variable integrators bounds-check the variable index and return the new
  `IntegrateError::IndexOutOfRange`. @Devil1716 (#178)

### Changed

- Keep panicking `Index` / `IndexMut` as the ergonomic Matrix/Vector access path.
  Remove panicking `row` / `column` (use `try_row` / `try_column`). @rtmongold (#185)
- **Vector-field functions renamed and re-exported.** `curl::get_2d`,
  `line_integral::get_2d`, and the rest are now `curl_2d`, `line_integral_2d`, and so on,
  imported straight from `vector_field`. @kmolan (#199)
- **Kalman filter takes a `KalmanModel`.** The four model matrices are one named struct
  instead of four positional constructor arguments. @kmolan (#198)
- The crate root re-exports the differentiation, integration, and approximation types, so
  they can be named without their module paths. @kmolan (#198)
- Rewrote the test suite for readability: table-driven cases, named expectations, and
  shared helpers. @kmolan (#200)
- Golden fixture regeneration runs from a script in a local virtualenv with locked,
  hash-checked dependencies and a pinned timestamp, so a rerun produces the same bytes.
  @kmolan (#201)
- Dropped CI caching, which was causing flaky pipeline failures. @kmolan (#173)

## [0.8.0] - 2026-07-16

A feature release adding spatial math (quaternions, Lie groups, twists/wrenches),
ODE solvers, matrix-based discretization, and per-module error enums.

### Added

- `vector!` and `matrix!` macros for building [`Vector`] and [`Matrix`] literals,
  e.g. `vector![1.0, 2.0, 3.0]` and `matrix![[1.0, 2.0], [3.0, 4.0]]`. @rtmongold (#37)
- **Autodiff scalars example.** A runnable walkthrough (`examples/autodiff_scalars.rs`)
  that uses `Dual` and `HyperDual` directly (no derivator). @rtmongold (#106)
- Fixed `examples/README.md` table entry for `optimization_solvers` (was an orphan 
  bullet). @rtmongold (#117)
- **`Primal` scalar projection.** New `to_f64` / `to_f32` trait for edge use (viz, logging, etc.), kept separate from
  `Numeric`. `showcase/viz` now uses it instead of its private `Plottable` trait. @ProtoFN (#131)
- Property tests for linear/quadratic approximation invariants (exactness on
  matching-degree polynomials, metrics consistency). @rtmongold (#130)
- Property tests that autodiff and central finite-difference derivatives agree on random
  polynomial compositions. @rtmongold (#129)
- Opt-in Kahan compensated summation for iterative integration and approximation metrics
  via `.with_kahan_summation()`; pairwise remains the default. @rtmongold (#134)
- **RISC-V embedded smoke.** `embedded-smoke` runs on `riscv32imc-unknown-none-elf`
  under QEMU `virt`, gated with its own flash/stack budgets. @rtmongold (#140)
- **Quaternion type.** A `spatial::quaternion` module with unit-quaternion rotations.
  @kmolan (#128)
- **Lie groups.** A `spatial::lie` module with `SO(2)`, `SE(2)`, `SO(3)`, and `SE(3)`
  (exp/log maps, composition, and group action), plus an `examples/lie_groups.rs`
  walkthrough. @kmolan (#133)
- **Twists and wrenches.** `spatial::twist` and `spatial::wrench` screw-theory types.
  @kmolan (#137)
- **Discretization and matrix exponential.** A new `discretization` module and a
  `linear_algebra::expm` matrix exponential. @kmolan (#137)
- **ODE solvers.** A new `ode` module with a fixed-step `RK4` and an adaptive `RK45`
  integrator, plus an `examples/ode.rs` walkthrough and an `ode` benchmark. @kmolan (#135)
- **Extended `Numeric` trait.** Inverse-trig (`asin`/`acos`/`atan`/`atan2`), hyperbolic
  (`sinh`/`cosh`/`tanh`), and `copysign`/`floor`/`signum`/`hypot`/`powf`/`mul_add`/
  `recip`, so autodiff scalar types support them. @kmolan (#120)
- Property tests for numerical integration invariants. @kirloo (#122)
- **Showcase demos.** A 3D arm IK demo and a 2D arm IK demo (renamed from `ik_servo`),
  with a CSV/Rerun sink abstraction in the `demos` crate. @kmolan (#145)

### Changed

- **Per-module error enums.** Fallible operations now return family-specific enums
  (`LinalgError`, `DiffError`, `IntegrateError`, `SolveError`), all convertible into the
  `CalcError` umbrella, replacing the monolithic error codes. @kmolan (#136)
- Faster Jacobians for large inputs: the multi-variable Jacobian now uses a single column
  solve instead of per-column solves. @kmolan (#138)
- Reorganized the benchmark suites and harness. @kmolan (#143)
- Refreshed the crate README and updated its links and media. @kmolan (#144, #146, #147)
- Internal refactor of the QA test and oracle scaffolding. @kmolan (#141)
- Updated the ignored advisories in `deny.toml`. @kmolan (#142)

### Fixed

- Fixed misspelled `examples/` link labels in `optimization/README.md`. @rtmongold
- Corrected the `CONTRIBUTING.md` link from the README. @kirloo (#121)

## [0.7.2] - 2026-07-09

### Added

- **f32 pseudo-inverse identity tests.** The SVD pseudo-inverse is now checked against
  the Moore–Penrose conditions in f32, complementing the existing f64 coverage.
  @KSHITIZ6341 (#110)
- **Gauss-Newton example.** A runnable walkthrough (`examples/optimization_solvers.rs`)
  and accompanying docs for the Gauss-Newton solver. @tapheret2 (#108)
- A pull-request template and a workflow that greets first-time issue and PR authors.
- Two showcase demo GIFs (1 kHz IK servo, Newton fractal) in the crate README.

### Changed

- Refreshed crates.io metadata (description, keywords, categories) for discoverability.
- Renamed `CONTRIBUTIONS.md` to `CONTRIBUTING.md` and rewrote it with a host-only
  quickstart and contribution workflow.

## [0.7.1] - 2026-07-07

A tooling and infrastructure release. The library API is unchanged; the repository
is now a Cargo workspace with cross-validation, embedded, and visualization crates
alongside the core `multicalc` crate.

### Added

- **Workspace layout.** The repository is now a Cargo workspace; the library lives in
  `crates/multicalc`, with supporting crates and tools split out. (#90)
- **Embedded smoke tests.** A `no_std` firmware crate (`crates/embedded-smoke`) that
  builds and runs core APIs on Cortex-M targets, guarding embedded compatibility in CI.
  (#92, #100)
- **Oracle.** Cross-validation fixtures for linear algebra, optimization, and quadrature,
  generated from reference implementations, with tests checking multicalc against them.
  (#93)
- **multicalc-viz showcase.** Rerun-based visualization examples under `showcase/viz`
  (Fourier Ferris, gradient marbles, IK servo, Newton fractal, live/recorded curve fit),
  plus demo reels in the README. (#97)
- **Nightly CI and expanded build matrix.** A nightly workflow and additional target
  builds. (#94)

### Changed

- Benchmark suites are unified under a single `benchmarks` target: use criterion
  substring filters (`cargo bench -- linear_algebra`) instead of `--bench <suite>`.
  @rtmongold (#96)
- Improved the README project description and switched image sources to direct GitHub
  links so they render off-crates.io. (#91, #98)
- Miscellaneous CI cleanup. (#95)

## [0.7.0] - 2026-07-06

A feature release adding automatic differentiation, a linear-algebra core, nonlinear
optimization, and root finding, while staying strict `no_std`.

### Added

- **Automatic differentiation.** New `scalar` module with dual, hyper-dual, and Jet
  number types built on a shared numeric-traits abstraction. Autodiff is now the
  default backend for derivatives, gradients, Jacobians, and Hessians, with finite
  differences still available.
- **Linear algebra.** Fixed-size, const-generic `Vector` and `Matrix` types plus
  small-matrix solves: inverse, LU, Cholesky, QR, and SVD.
- **Optimization.** A nonlinear least-squares `optimization` module with Gauss-Newton,
  Levenberg-Marquardt, and trust-region solvers.
- **Root finding.** A `root_finding` module with bisection, Newton's method, and Newton
  for systems of equations.
- Pairwise summation utility for numerically stable sums, applied across iterative
  integration and approximation.
- An embedded curve-fitting example and an `embedded` feature marker that keeps the
  firmware example off host builds.
- A README for every source module, and benchmark suites split by area (calculus,
  linear algebra, optimization, root finding).

### Changed

- Autodiff replaces finite differences as the default differentiation method.
- Public integration tests moved from `src/**/test.rs` into top-level `tests/`, and
  `BENCHMARKS.md` was split into per-area files under `benches/`.

## [0.6.0] - 2026-06-28

A breaking rewrite focused on real-time latency, ease of use, maintainability, and strict `no_std`.

### Added

- Infinite and semi-infinite integration limits for the iterative integrators (use `f64::INFINITY` /
  `f64::NEG_INFINITY`), via a domain transform. Accurate for convergent, decaying integrands.
- A runnable example for every module under `examples/`, and `BENCHMARKS.md` with accuracy and
  latency figures.
- A criterion benchmark suite under `benches/`, plus deterministic work-count regression tests that
  fail if a latency optimization is reverted.
- `CalcError` implements `core::error::Error` and `Display`.

### Changed

- **`f64`-only API.** Dropped the `num_complex::ComplexFloat` generic; transcendental functions now
  come from `libm`, so the crate is genuinely `no_std`.
- Errors are a typed `CalcError` enum instead of `&'static str` strings.
- Functions and integrands are taken as generic `F: Fn(...)` (monomorphized) rather than `&dyn Fn`.
- Removed the redundant runtime "number of integrations" / "derivative order" arguments; these are
  now inferred from the const-generic array lengths.
- Renamed the solver types to `FiniteDifferenceSingle`/`Multi`, `IterativeSingle`/`Multi`, and
  `GaussianSingle`/`Multi`.
- Unified the vector-field calling convention: line and flux integrals now take
  `&[&dyn Fn(&[f64; N]) -> f64; N]`, matching curl and divergence.
- Gaussian quadrature takes the bare integrand; the tabulated weights carry the `e^{-x^2}` / `e^{-x}`
  weighting factor.
- Per-solver settings are now a plain-data `config` field (e.g. `solver.config.method = ...`) instead
  of getters and setters.
- Renamed the `heap` feature to `alloc`.
- Default iterative interval count is now 120 (a multiple of 12) so the Boole and Simpson rules stay
  exact.

### Fixed

- Gauss-Hermite and Gauss-Laguerre no longer double-apply the weighting function.
- Gauss-Laguerre multi-fold recursion (it read the Legendre table and failed to decrement the fold).
- The 3D line-integral z-component, and the reversed / equal / `NaN` limit checks (negative ranges
  such as `[-2.0, 1.0]` are now accepted).
- The linear and quadratic approximation formulas and their goodness-of-fit metrics.

### Removed

- The `num-complex` dependency, the `ComplexFloat` generic, and `f32` / complex-number support.

[Unreleased]: https://github.com/kmolan/multicalc-rust/compare/v0.11.0...HEAD
[0.11.0]: https://github.com/kmolan/multicalc-rust/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/kmolan/multicalc-rust/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/kmolan/multicalc-rust/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/kmolan/multicalc-rust/compare/v0.7.2...v0.8.0
[0.7.2]: https://github.com/kmolan/multicalc-rust/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/kmolan/multicalc-rust/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/kmolan/multicalc-rust/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/kmolan/multicalc-rust/releases/tag/v0.6.0
