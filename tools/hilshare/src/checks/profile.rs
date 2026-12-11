//! Split and difference checks: the parts of the budgeted checks, timed one by one. Each check
//! repeats its work, so that each figure is much larger than the system-call round trip.

use core::hint::black_box;

use multicalc::estimation::{
    ConstantTurnAndSpeed, ErrorStateKalmanFilter, ExtendedKalmanFilter, ImuNoise, NominalState,
};
use multicalc::linear_algebra::{Matrix, Vector, Vector3D};
use multicalc::mlp_inference::{Activation, Layer};
use multicalc::scalar::{Dual, Numeric, Primal, VectorFn};
use multicalc::spatial::SO3;

use super::{CheckOutcome, arm, close, drone, failed, mobile_and_policy};
use crate::cycles;
use crate::fixtures;
use crate::robotics_fixtures;

/// Calls of each `f32` primitive in one micro-check.
const PRIMITIVE_CALLS: usize = 100;
/// Repeats of each `f32` split check.
const REPEATS_F32: usize = 10;
/// The slot of the Franka hand.
const HAND: usize = 8;
/// The second policy layer in the parameter buffer: weights, then biases.
const SECOND_LAYER_WEIGHTS: usize =
    mobile_and_policy::OBSERVATION * mobile_and_policy::HIDDEN + mobile_and_policy::HIDDEN;
const SECOND_LAYER_BIASES: usize =
    SECOND_LAYER_WEIGHTS + mobile_and_policy::HIDDEN * mobile_and_policy::HIDDEN;
const SECOND_LAYER_END: usize = SECOND_LAYER_BIASES + mobile_and_policy::HIDDEN;
/// The `Dual` passes of the ESKF position update: one for each of the 15 error components.
const EXPONENTIAL_CALLS: usize = 15;

/// `PRIMITIVE_CALLS` calls of `single` over `inputs`, against the sum of `double`.
fn primitive(
    name: &'static str,
    inputs: [f32; PRIMITIVE_CALLS],
    single: impl Fn(f32) -> f32,
    double: impl Fn(f64) -> f64,
) -> CheckOutcome {
    let inputs = black_box(inputs);
    let start = cycles::read();
    let mut sum = 0.0_f32;
    for &input in &inputs {
        sum += black_box(single(input));
    }
    let sum = black_box(sum);
    let elapsed = cycles::read().wrapping_sub(start);
    let want: f64 = inputs.iter().map(|&input| double(f64::from(input))).sum();
    CheckOutcome {
        name,
        passed: close(f64::from(sum), want, 1e-4, 1e-4),
        cycles: elapsed,
        value: f64::from(sum),
    }
}

/// 100 `f32` `sin` calls over `[−10, 9.8]`, against the `f64` sum.
pub fn sin_f32() -> CheckOutcome {
    primitive(
        "sin_f32",
        core::array::from_fn(|index| -10.0 + 0.2 * index as f32),
        Numeric::sin,
        Numeric::sin,
    )
}

/// 100 `f32` `cos` calls over `[−10, 9.8]`, against the `f64` sum.
pub fn cos_f32() -> CheckOutcome {
    primitive(
        "cos_f32",
        core::array::from_fn(|index| -10.0 + 0.2 * index as f32),
        Numeric::cos,
        Numeric::cos,
    )
}

/// 100 `f32` `sqrt` calls over `[0.5, 37.13]`, against the `f64` sum.
pub fn sqrt_f32() -> CheckOutcome {
    primitive(
        "sqrt_f32",
        core::array::from_fn(|index| 0.5 + 0.37 * index as f32),
        Numeric::sqrt,
        Numeric::sqrt,
    )
}

/// 100 `f32` `tanh` calls over `[−5, 4.9]`, against the `f64` sum.
pub fn tanh_f32() -> CheckOutcome {
    primitive(
        "tanh_f32",
        core::array::from_fn(|index| -5.0 + 0.1 * index as f32),
        Numeric::tanh,
        Numeric::tanh,
    )
}

/// `repeats` Franka FK passes in `T`; the hand translation against FK in `f64`.
fn franka_forward_kinematics<T: Numeric + Primal>(
    name: &'static str,
    repeats: usize,
    bound: f64,
) -> CheckOutcome {
    let (Some(body), Some(reference)) = (arm::franka_body::<T>(false), arm::franka_body(false))
    else {
        return failed(name, 0);
    };
    let body = black_box(&body);
    let position = black_box(arm::franka_row::<T>(
        robotics_fixtures::FRANKA_DYNAMICS_POSITIONS,
    ));

    let start = cycles::read();
    let mut state = None;
    for _ in 0..repeats {
        state = black_box(body.tree().forward_kinematics(&position).ok());
    }
    let elapsed = cycles::read().wrapping_sub(start);

    let want = reference
        .tree()
        .forward_kinematics(&arm::franka_row::<f64>(
            robotics_fixtures::FRANKA_DYNAMICS_POSITIONS,
        ))
        .ok()
        .and_then(|state| state.pose(HAND));
    let (Some(got), Some(want)) = (state.and_then(|state| state.pose(HAND)), want) else {
        return failed(name, elapsed);
    };
    let (got, want) = (got.translation(), want.translation());
    CheckOutcome {
        name,
        passed: (0..3).all(|axis| close(got[axis].to_f64(), want[axis], bound, bound)),
        cycles: elapsed,
        value: got[0].to_f64(),
    }
}

/// `repeats` Franka RNEA passes in `T` from a solved state, against Pinocchio's `rnea`.
fn franka_inverse_dynamics_solved<T: Numeric + Primal>(
    name: &'static str,
    repeats: usize,
    abs: f64,
    rel: f64,
) -> CheckOutcome {
    let Some(body) = arm::franka_body::<T>(false) else {
        return failed(name, 0);
    };
    let body = black_box(&body);
    let Ok(state) = body.tree().forward_kinematics(&arm::franka_row::<T>(
        robotics_fixtures::FRANKA_DYNAMICS_POSITIONS,
    )) else {
        return failed(name, 0);
    };
    let state = black_box(state);
    let velocity = black_box(arm::franka_row::<T>(
        robotics_fixtures::FRANKA_DYNAMICS_VELOCITIES,
    ));
    let acceleration = black_box(arm::franka_row::<T>(
        robotics_fixtures::FRANKA_DYNAMICS_ACCELERATIONS,
    ));

    let start = cycles::read();
    let mut torque = None;
    for _ in 0..repeats {
        torque = black_box(body.inverse_dynamics(&state, &velocity, &acceleration).ok());
    }
    let elapsed = cycles::read().wrapping_sub(start);

    let Some(torque) = torque else {
        return failed(name, elapsed);
    };
    let passed = (0..arm::FRANKA_SLOTS).all(|slot| {
        close(
            torque[slot].to_f64(),
            robotics_fixtures::FRANKA_DYNAMICS_RIGID_BODY_TORQUES[slot],
            abs,
            rel,
        )
    });
    CheckOutcome {
        name,
        passed,
        cycles: elapsed,
        value: torque[2].to_f64(),
    }
}

/// `repeats` Franka CRBA passes in `T` from a solved state, against Pinocchio's `crba`.
fn franka_mass_matrix_solved<T: Numeric + Primal>(
    name: &'static str,
    repeats: usize,
    abs: f64,
    rel: f64,
) -> CheckOutcome {
    let Some(body) = arm::franka_body::<T>(false) else {
        return failed(name, 0);
    };
    let body = black_box(&body);
    let Ok(state) = body.tree().forward_kinematics(&arm::franka_row::<T>(
        robotics_fixtures::FRANKA_DYNAMICS_POSITIONS,
    )) else {
        return failed(name, 0);
    };
    let state = black_box(state);

    let start = cycles::read();
    let mut inertia = None;
    for _ in 0..repeats {
        inertia = black_box(body.joint_space_inertia(&state).ok());
    }
    let elapsed = cycles::read().wrapping_sub(start);

    let Some(inertia) = inertia else {
        return failed(name, elapsed);
    };
    let passed = (0..arm::FRANKA_SLOTS).all(|row| {
        (0..arm::FRANKA_SLOTS).all(|column| {
            close(
                inertia[(row, column)].to_f64(),
                robotics_fixtures::FRANKA_DYNAMICS_JOINT_SPACE_INERTIA[row][column],
                abs,
                rel,
            )
        })
    });
    CheckOutcome {
        name,
        passed,
        cycles: elapsed,
        value: inertia[(1, 1)].to_f64(),
    }
}

/// `repeats` Franka ABA passes in `T` from a solved state, given Pinocchio's rigid-body
/// torques, against Pinocchio's `aba`.
fn franka_forward_dynamics_solved<T: Numeric + Primal>(
    name: &'static str,
    repeats: usize,
    abs: f64,
    rel: f64,
) -> CheckOutcome {
    let Some(body) = arm::franka_body::<T>(false) else {
        return failed(name, 0);
    };
    let body = black_box(&body);
    let Ok(state) = body.tree().forward_kinematics(&arm::franka_row::<T>(
        robotics_fixtures::FRANKA_DYNAMICS_POSITIONS,
    )) else {
        return failed(name, 0);
    };
    let state = black_box(state);
    let velocity = black_box(arm::franka_row::<T>(
        robotics_fixtures::FRANKA_DYNAMICS_VELOCITIES,
    ));
    let torque = black_box(arm::franka_row::<T>(
        robotics_fixtures::FRANKA_DYNAMICS_RIGID_BODY_TORQUES,
    ));

    let start = cycles::read();
    let mut acceleration = None;
    for _ in 0..repeats {
        acceleration = black_box(body.forward_dynamics(&state, &velocity, &torque).ok());
    }
    let elapsed = cycles::read().wrapping_sub(start);

    let Some(acceleration) = acceleration else {
        return failed(name, elapsed);
    };
    let passed = (0..arm::FRANKA_SLOTS).all(|slot| {
        close(
            acceleration[slot].to_f64(),
            robotics_fixtures::FRANKA_DYNAMICS_FORWARD_ACCELERATIONS[slot],
            abs,
            rel,
        )
    });
    CheckOutcome {
        name,
        passed,
        cycles: elapsed,
        value: acceleration[1].to_f64(),
    }
}

/// Franka FK in `f32`, `REPEATS_F32` passes.
pub fn franka_forward_kinematics_f32() -> CheckOutcome {
    franka_forward_kinematics::<f32>("franka_forward_kinematics_f32", REPEATS_F32, 1e-4)
}

/// Franka FK in `f64`, one pass.
pub fn franka_forward_kinematics_f64() -> CheckOutcome {
    franka_forward_kinematics::<f64>("franka_forward_kinematics_f64", 1, 1e-12)
}

/// Franka RNEA in `f32` from a solved state, `REPEATS_F32` passes.
pub fn franka_inverse_dynamics_solved_f32() -> CheckOutcome {
    franka_inverse_dynamics_solved::<f32>(
        "franka_inverse_dynamics_solved_f32",
        REPEATS_F32,
        robotics_fixtures::FRANKA_DYNAMICS_F32_ABS,
        robotics_fixtures::FRANKA_DYNAMICS_F32_REL,
    )
}

/// Franka RNEA in `f64` from a solved state, one pass.
pub fn franka_inverse_dynamics_solved_f64() -> CheckOutcome {
    franka_inverse_dynamics_solved::<f64>(
        "franka_inverse_dynamics_solved_f64",
        1,
        robotics_fixtures::FRANKA_DYNAMICS_ABS,
        robotics_fixtures::FRANKA_DYNAMICS_REL,
    )
}

/// Franka CRBA in `f32` from a solved state, `REPEATS_F32` passes.
pub fn franka_mass_matrix_solved_f32() -> CheckOutcome {
    franka_mass_matrix_solved::<f32>(
        "franka_mass_matrix_solved_f32",
        REPEATS_F32,
        robotics_fixtures::FRANKA_DYNAMICS_F32_ABS,
        robotics_fixtures::FRANKA_DYNAMICS_F32_REL,
    )
}

/// Franka CRBA in `f64` from a solved state, one pass.
pub fn franka_mass_matrix_solved_f64() -> CheckOutcome {
    franka_mass_matrix_solved::<f64>(
        "franka_mass_matrix_solved_f64",
        1,
        robotics_fixtures::FRANKA_DYNAMICS_ABS,
        robotics_fixtures::FRANKA_DYNAMICS_REL,
    )
}

/// Franka ABA in `f32` from a solved state, `REPEATS_F32` passes.
pub fn franka_forward_dynamics_solved_f32() -> CheckOutcome {
    franka_forward_dynamics_solved::<f32>(
        "franka_forward_dynamics_solved_f32",
        REPEATS_F32,
        robotics_fixtures::FRANKA_DYNAMICS_F32_ABS,
        robotics_fixtures::FRANKA_DYNAMICS_F32_REL,
    )
}

/// Franka ABA in `f64` from a solved state, one pass.
pub fn franka_forward_dynamics_solved_f64() -> CheckOutcome {
    franka_forward_dynamics_solved::<f64>(
        "franka_forward_dynamics_solved_f64",
        1,
        robotics_fixtures::FRANKA_DYNAMICS_ABS,
        robotics_fixtures::FRANKA_DYNAMICS_REL,
    )
}

/// The ESKF of `drone_control_tick_f32`, at the hover point.
fn drone_filter() -> ErrorStateKalmanFilter<3, f32> {
    let hold = Vector::new(drone::HOLD);
    let still = Vector::<3, f32>::zeros();
    ErrorStateKalmanFilter::<3, f32>::new(
        NominalState::new(hold, still, SO3::identity(), still, still),
        Matrix::from_diagonal([0.01; 15]),
        ImuNoise {
            gyroscope_noise_density: 1e-3,
            accelerometer_noise_density: 1e-2,
            gyroscope_bias_random_walk: 1e-5,
            accelerometer_bias_random_walk: 1e-4,
        },
        Matrix::from_diagonal([0.25; 3]),
    )
}

/// The ESKF position is within `1e-5` of the hover point.
fn holds_position(filter: &ErrorStateKalmanFilter<3, f32>) -> bool {
    let position = filter.nominal_state().position();
    (0..3).all(|axis| {
        close(
            f64::from(position[axis]),
            f64::from(drone::HOLD[axis]),
            1e-5,
            0.0,
        )
    })
}

/// `REPEATS_F32` ESKF predicts of the drone tick at hover.
pub fn eskf_predict_f32() -> CheckOutcome {
    const NAME: &str = "eskf_predict_f32";
    let mut filter = drone_filter();
    let gyroscope_reading = black_box(Vector::<3, f32>::zeros());
    let accelerometer_reading = black_box(Vector::new([0.0, 0.0, drone::GRAVITY]));

    let start = cycles::read();
    let mut every_call_ok = true;
    for _ in 0..REPEATS_F32 {
        every_call_ok &=
            black_box(filter.predict(gyroscope_reading, accelerometer_reading, drone::TICK))
                .is_ok();
    }
    let elapsed = cycles::read().wrapping_sub(start);

    CheckOutcome {
        name: NAME,
        passed: every_call_ok && holds_position(&filter),
        cycles: elapsed,
        value: f64::from(filter.nominal_state().position()[2]),
    }
}

/// `REPEATS_F32` ESKF position updates of the drone tick at hover, after one predict.
pub fn eskf_update_f32() -> CheckOutcome {
    const NAME: &str = "eskf_update_f32";
    let mut filter = drone_filter();
    let still = Vector::<3, f32>::zeros();
    if filter
        .predict(still, Vector::new([0.0, 0.0, drone::GRAVITY]), drone::TICK)
        .is_err()
    {
        return failed(NAME, 0);
    }
    let hold = black_box(Vector::new(drone::HOLD));

    let start = cycles::read();
    let mut every_call_ok = true;
    for _ in 0..REPEATS_F32 {
        every_call_ok &= black_box(filter.update(&drone::RoomTracker, hold)).is_ok();
    }
    let elapsed = cycles::read().wrapping_sub(start);

    CheckOutcome {
        name: NAME,
        passed: every_call_ok && holds_position(&filter),
        cycles: elapsed,
        value: f64::from(filter.nominal_state().position()[2]),
    }
}

/// The EKF of `mobile_robot_tick_f32` after its seven early fixes, and its last fix.
fn mobile_filter() -> Option<(ExtendedKalmanFilter<5, 2, f32>, Vector<2, f32>)> {
    let narrow_matrix =
        |rows: [[f64; 5]; 5]| Matrix::new(rows.map(|row| row.map(|value| value as f32)));
    let mut filter = ExtendedKalmanFilter::<5, 2, f32>::new(
        Vector::new(fixtures::COORDINATED_TURN_INITIAL_STATE.map(|value| value as f32)),
        narrow_matrix(fixtures::COORDINATED_TURN_INITIAL_COVARIANCE),
        narrow_matrix(fixtures::COORDINATED_TURN_PROCESS_NOISE),
        Matrix::new(
            fixtures::COORDINATED_TURN_MEASUREMENT_NOISE.map(|row| row.map(|value| value as f32)),
        ),
    );
    let motion = coordinated_turn();
    let [early @ .., last] = fixtures::COORDINATED_TURN_MEASUREMENTS;
    for fix in early {
        filter.predict(&motion).ok()?;
        filter
            .update(
                &mobile_and_policy::GlobalPosition,
                Vector::new(fix.map(|value| value as f32)),
            )
            .ok()?;
    }
    Some((filter, Vector::new(last.map(|value| value as f32))))
}

/// The motion model of `mobile_robot_tick_f32`.
fn coordinated_turn() -> ConstantTurnAndSpeed {
    ConstantTurnAndSpeed {
        timestep: fixtures::COORDINATED_TURN_TIMESTEP,
    }
}

/// The EKF state is finite.
fn finite_state(filter: &ExtendedKalmanFilter<5, 2, f32>) -> bool {
    filter.state().is_finite()
}

/// `REPEATS_F32` EKF predicts of the mobile tick.
pub fn ekf_predict_f32() -> CheckOutcome {
    const NAME: &str = "ekf_predict_f32";
    let Some((mut filter, _)) = mobile_filter() else {
        return failed(NAME, 0);
    };
    let motion = black_box(coordinated_turn());

    let start = cycles::read();
    let mut every_call_ok = true;
    for _ in 0..REPEATS_F32 {
        every_call_ok &= black_box(filter.predict(&motion)).is_ok();
    }
    let elapsed = cycles::read().wrapping_sub(start);

    CheckOutcome {
        name: NAME,
        passed: every_call_ok && finite_state(&filter),
        cycles: elapsed,
        value: f64::from(filter.state()[0]),
    }
}

/// `REPEATS_F32` EKF position updates of the mobile tick.
pub fn ekf_update_f32() -> CheckOutcome {
    const NAME: &str = "ekf_update_f32";
    let Some((mut filter, last_fix)) = mobile_filter() else {
        return failed(NAME, 0);
    };
    let last_fix = black_box(last_fix);

    let start = cycles::read();
    let mut every_call_ok = true;
    for _ in 0..REPEATS_F32 {
        every_call_ok &=
            black_box(filter.update(&mobile_and_policy::GlobalPosition, last_fix)).is_ok();
    }
    let elapsed = cycles::read().wrapping_sub(start);

    CheckOutcome {
        name: NAME,
        passed: every_call_ok && finite_state(&filter),
        cycles: elapsed,
        value: f64::from(filter.state()[0]),
    }
}

/// `REPEATS_F32` passes of the 64×64 ReLU layer of the policy over `weights` and `biases`,
/// against the same layer over the `f64` parameters.
fn mlp_layer(name: &'static str, weights: &[f32], biases: &[f32]) -> CheckOutcome {
    const HIDDEN: usize = mobile_and_policy::HIDDEN;
    let (Ok(layer), Ok(reference)) = (
        Layer::<HIDDEN, HIDDEN, f32>::try_from_slices(weights, biases, Activation::Relu),
        Layer::<HIDDEN, HIDDEN, f64>::try_from_slices(
            &robotics_fixtures::MLP_POLICY_PARAMETERS[SECOND_LAYER_WEIGHTS..SECOND_LAYER_BIASES],
            &robotics_fixtures::MLP_POLICY_PARAMETERS[SECOND_LAYER_BIASES..SECOND_LAYER_END],
            Activation::Relu,
        ),
    ) else {
        return failed(name, 0);
    };
    let layer = black_box(layer);
    let input = black_box(Vector::<HIDDEN, f32>::from_fn(|index| 0.01 * index as f32));

    let start = cycles::read();
    let mut output = Vector::<HIDDEN, f32>::zeros();
    for _ in 0..REPEATS_F32 {
        output = black_box(layer.forward(input.view()));
    }
    let elapsed = cycles::read().wrapping_sub(start);

    let want =
        reference.forward(Vector::<HIDDEN, f64>::from_fn(|index| f64::from(input[index])).view());
    CheckOutcome {
        name,
        passed: (0..HIDDEN).all(|row| close(f64::from(output[row]), want[row], 1e-4, 1e-4)),
        cycles: elapsed,
        value: f64::from(output[0]),
    }
}

/// The 64×64 policy layer, its parameters read from flash.
pub fn mlp_layer_64x64_f32() -> CheckOutcome {
    const NAME: &str = "mlp_layer_64x64_f32";
    let parameters = &mobile_and_policy::POLICY_PARAMETERS_F32;
    let (Some(weights), Some(biases)) = (
        parameters.get(SECOND_LAYER_WEIGHTS..SECOND_LAYER_BIASES),
        parameters.get(SECOND_LAYER_BIASES..SECOND_LAYER_END),
    ) else {
        return failed(NAME, 0);
    };
    mlp_layer(NAME, weights, biases)
}

/// The 64×64 policy layer, its parameters copied to the stack. Less `mlp_layer_64x64_f32`, the
/// cost of the flash fetches.
pub fn mlp_layer_64x64_f32_ram() -> CheckOutcome {
    const NAME: &str = "mlp_layer_64x64_f32_ram";
    let Some(source) =
        mobile_and_policy::POLICY_PARAMETERS_F32.get(SECOND_LAYER_WEIGHTS..SECOND_LAYER_END)
    else {
        return failed(NAME, 0);
    };
    let mut copy = [0.0_f32; SECOND_LAYER_END - SECOND_LAYER_WEIGHTS];
    copy.copy_from_slice(source);
    let copy = black_box(copy);
    let (weights, biases) = copy.split_at(SECOND_LAYER_BIASES - SECOND_LAYER_WEIGHTS);
    mlp_layer(NAME, weights, biases)
}

/// `REPEATS_F32 × EXPONENTIAL_CALLS` calls of `SO3::exp` at `Dual<f32>`, one seeded component
/// each: the `Dual` passes of `eskf_update_f32`, less the rest of the update.
pub fn so3_exponential_dual_f32() -> CheckOutcome {
    const NAME: &str = "so3_exponential_dual_f32";
    let inputs: [Vector3D<Dual<f32>>; EXPONENTIAL_CALLS] =
        black_box(core::array::from_fn(|index| {
            let scale = index as f32;
            let values = [0.01 * scale, -0.02 * scale, 0.03 * scale];
            Vector::from_fn(|component| {
                if component == index % 3 {
                    Dual::variable(values[component])
                } else {
                    Dual::constant(values[component])
                }
            })
        }));

    let start = cycles::read();
    let mut rotations = [SO3::<Dual<f32>>::identity(); EXPONENTIAL_CALLS];
    for _ in 0..REPEATS_F32 {
        for (rotation, &input) in rotations.iter_mut().zip(&inputs) {
            *rotation = black_box(SO3::exp(input));
        }
    }
    let elapsed = cycles::read().wrapping_sub(start);

    let passed = rotations.iter().all(|rotation| {
        close(
            f64::from(rotation.quaternion().norm().value),
            1.0,
            1e-5,
            0.0,
        )
    });
    CheckOutcome {
        name: NAME,
        passed,
        cycles: elapsed,
        value: f64::from(rotations[EXPONENTIAL_CALLS - 1].quaternion().w().value),
    }
}

/// A linear model the size of `ConstantTurnAndSpeed`, with no trigonometry.
struct LinearTurn {
    timestep: f32,
}

impl VectorFn<5, 5> for LinearTurn {
    fn eval<S: Numeric>(&self, state: &[S; 5]) -> [S; 5] {
        let [x, y, heading, speed, turn_rate] = *state;
        let timestep = S::from_f64(f64::from(self.timestep));
        [
            x + speed * timestep,
            y + turn_rate * timestep,
            heading + turn_rate * timestep,
            speed,
            turn_rate,
        ]
    }
}

/// `REPEATS_F32` EKF ticks (predict with `motion`, position update) of the mobile tick.
fn ekf_tick<Motion: VectorFn<5, 5>>(name: &'static str, motion: &Motion) -> CheckOutcome {
    let Some((mut filter, last_fix)) = mobile_filter() else {
        return failed(name, 0);
    };
    let motion = black_box(motion);
    let last_fix = black_box(last_fix);

    let start = cycles::read();
    let mut every_call_ok = true;
    for _ in 0..REPEATS_F32 {
        every_call_ok &= black_box(filter.predict(motion)).is_ok();
        every_call_ok &=
            black_box(filter.update(&mobile_and_policy::GlobalPosition, last_fix)).is_ok();
    }
    let elapsed = cycles::read().wrapping_sub(start);

    CheckOutcome {
        name,
        passed: every_call_ok && finite_state(&filter),
        cycles: elapsed,
        value: f64::from(filter.state()[0]),
    }
}

/// The EKF tick with the CTRV model.
pub fn ekf_tick_constant_turn_f32() -> CheckOutcome {
    ekf_tick("ekf_tick_constant_turn_f32", &coordinated_turn())
}

/// The EKF tick with `LinearTurn`. Less `ekf_tick_constant_turn_f32`, the cost of the CTRV model
/// in the six `Dual` passes.
pub fn ekf_tick_linear_f32() -> CheckOutcome {
    ekf_tick(
        "ekf_tick_linear_f32",
        &LinearTurn {
            timestep: fixtures::COORDINATED_TURN_TIMESTEP as f32,
        },
    )
}
