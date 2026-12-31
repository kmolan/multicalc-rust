use crate::linear_algebra::{Matrix, Matrix3D, PivotedQr, Vector};
use crate::optimization::line_search::backtracking_line_search;
use crate::optimization::trust_region::determine_lambda_and_parameter_update;
use crate::scalar_fn;

// A full-rank 4x3 Jacobian and residual for the trust-region tests.
fn sample_jacobian() -> (Matrix<4, 3>, Vector<4>) {
    let j = Matrix::<4, 3>::new([
        [1.0, 2.0, 0.0],
        [0.0, 1.0, 3.0],
        [2.0, 1.0, 1.0],
        [1.0, 0.0, 2.0],
    ]);
    let residual = Vector::new([1.0, 2.0, 3.0, 4.0]);
    (j, residual)
}

#[test]
fn lmpar_accepts_gauss_newton_inside_region() {
    let (j, b) = sample_jacobian();
    let diag = [1.0, 1.0, 1.0];
    let dls = PivotedQr::decompose(j).unwrap().into_damped(b);

    // A trust region larger than the Gauss-Newton step keeps the step undamped.
    let result = determine_lambda_and_parameter_update(&dls, &diag, 100.0, 0.0);
    assert_eq!(result.lambda, 0.0);

    let (gauss_newton, _) = dls.solve_with_zero_diagonal();
    for i in 0..3 {
        assert!((result.step[i] - gauss_newton[i]).abs() < 1e-12);
    }
}

#[test]
fn lmpar_hits_trust_region_boundary() {
    let (j, b) = sample_jacobian();
    let diag = [1.0, 1.0, 1.0];
    let dls = PivotedQr::decompose(j).unwrap().into_damped(b);

    // Shrink the region below the Gauss-Newton length so damping is required.
    let (gauss_newton, _) = dls.solve_with_zero_diagonal();
    let delta = 0.5 * gauss_newton.norm();
    let result = determine_lambda_and_parameter_update(&dls, &diag, delta, 0.0);

    // Damping is positive and the step lands within 10% of the boundary.
    assert!(result.lambda > 0.0);
    let step_norm = result.step.norm();
    assert!((step_norm - delta).abs() <= 0.1 * delta);

    // The step solves the damped normal equations (JᵀJ + λI) p = Jᵀb (D = I here).
    let jtj = j.transpose() * j;
    let jtb = j.transpose() * b;
    let lhs = Matrix3D::from_fn(|row, col| {
        jtj[(row, col)] + if row == col { result.lambda } else { 0.0 }
    }) * result.step;
    for i in 0..3 {
        assert!((lhs[i] - jtb[i]).abs() < 1e-10);
    }
}

#[test]
fn lmpar_stronger_damping_shortens_step() {
    let (j, b) = sample_jacobian();
    let diag = [1.0, 1.0, 1.0];
    let dls = PivotedQr::decompose(j).unwrap().into_damped(b);
    let (gauss_newton, _) = dls.solve_with_zero_diagonal();

    // A tighter trust region yields a larger λ and a shorter step.
    let loose = determine_lambda_and_parameter_update(&dls, &diag, 0.6 * gauss_newton.norm(), 0.0);
    let tight = determine_lambda_and_parameter_update(&dls, &diag, 0.3 * gauss_newton.norm(), 0.0);
    assert!(tight.lambda > loose.lambda);
    assert!(tight.step.norm() < loose.step.norm());
}

#[test]
fn line_search_halves_to_the_armijo_condition() {
    // f(x) = x^2 from x = 1 along -f'(1) = -2: the full step only mirrors x, the half step is exact.
    let square = scalar_fn!(|point: &[f64; 1]| point[0] * point[0]);
    let mut evaluations = 0;
    let step = backtracking_line_search(&square, &[1.0], 1.0, &[-2.0], -4.0, 1.0, &mut evaluations)
        .unwrap();
    assert_eq!(step.length, 0.5);
    assert_eq!(step.point, [0.0]);
    assert_eq!(step.value, 0.0);
    assert_eq!(evaluations, 2);
}

#[test]
fn line_search_gives_up_when_every_trial_is_nan() {
    // sqrt(x) from x = 0 toward negative x is NaN at every step length.
    let root = scalar_fn!(|point: &[f64; 1]| point[0].sqrt());
    let mut evaluations = 0;
    let step = backtracking_line_search(&root, &[0.0], 0.0, &[-1.0], -1.0, 1.0, &mut evaluations);
    // It reports the shortest length it tried, after 60 halvings.
    assert_eq!(step.unwrap_err(), 0.5_f64.powi(60));
    assert_eq!(evaluations, 61);
}
