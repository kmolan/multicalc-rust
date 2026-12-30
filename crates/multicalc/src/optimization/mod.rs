//! Nonlinear least-squares and scalar-objective optimization.
//!
//! - [`LevenbergMarquardt`] — damped Gauss–Newton; the robust default.
//! - [`GaussNewton`] — the undamped sibling.
//! - [`GradientDescent`] — first-order descent on any scalar objective, a `ScalarFnN`.
//!
//! The first two minimize the sum of squared residuals of a `VectorFn`. Each solver reports a
//! [`MinimizationReport`] whose [`TerminationReason`] says which test converged; after a
//! least-squares fit, [`MinimizationReport::try_covariance`] says how well the data determine each
//! parameter. Derivatives are exact autodiff by default (or finite differences if a derivator is
//! supplied); failures come back as a [`SolveError`](crate::error::SolveError).
//!
//! The Levenberg-Marquardt driver ports MINPACK's `lmder`/`lmpar` (Moré, Garbow, Hillstrom; public
//! domain, netlib), following Moré (1978) and Nocedal & Wright, *Numerical Optimization*, ch. 4 and
//! 10 — a clean-room, fixed-size `no_std` reimplementation on this crate's own
//! [`Vector`](crate::linear_algebra::Vector) and [`Matrix`] types.

mod gauss_newton;
mod gradient_descent;
mod levenberg_marquardt;
pub(crate) mod line_search;
pub(crate) mod trust_region;

pub use gauss_newton::GaussNewton;
pub use gradient_descent::GradientDescent;
pub use levenberg_marquardt::LevenbergMarquardt;

use crate::error::LinalgError;
use crate::linear_algebra::Matrix;
use crate::scalar::Numeric;

/// Which convergence test stopped a solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TerminationReason {
    /// The objective stopped decreasing (relative reduction within `ftol`).
    Ftol,
    /// The parameter step became negligible (relative step within `xtol`).
    Xtol,
    /// The scaled gradient became negligible (within `gtol`), so a stationary point was reached. In
    /// least squares, the residual is then orthogonal to the Jacobian columns.
    Gtol,
}

/// The outcome of a solver run.
#[derive(Debug, Clone, Copy)]
#[must_use]
pub struct MinimizationReport<const N: usize, T = f64> {
    /// The parameter values at the final point.
    pub solution: [T; N],
    /// The final objective value: half the sum of squared residuals in least squares, or `f(x)`
    /// from [`GradientDescent`].
    pub objective_function: T,
    /// How many times the residual or objective function was evaluated.
    pub evaluations: usize,
    /// Why the solver stopped.
    pub termination: TerminationReason,
    /// The factor of the last Jacobian, which the covariance is computed from. Empty after
    /// [`GradientDescent`].
    factor: JacobianFactor<N, T>,
}

/// The part of a pivoted QR factorization `J·P = Q·R` that `(JᵀJ)⁻¹` depends on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct JacobianFactor<const N: usize, T> {
    /// Upper-triangular factor `R`.
    pub(crate) triangular: Matrix<N, N, T>,
    /// Pivot order: column `j` of `J·P` is column `permutation[j]` of `J`.
    pub(crate) permutation: [usize; N],
    /// The number of residuals, `J`'s row count.
    pub(crate) residual_count: usize,
}

impl<const N: usize, T: Numeric> JacobianFactor<N, T> {
    /// The factor of a solver with no residuals: zero rows, so every covariance is an error.
    fn none() -> Self {
        JacobianFactor {
            triangular: Matrix::from_fn(|_, _| T::ZERO),
            permutation: core::array::from_fn(|i| i),
            residual_count: 0,
        }
    }
}

impl<const N: usize, T: Numeric> MinimizationReport<N, T> {
    /// The covariance of the fitted parameters, `s²·(JᵀJ)⁻¹`, where `s²` is the sum of squared
    /// residuals divided by the number of residuals minus `N`.
    ///
    /// The square root of a diagonal entry is the standard error of that parameter. This assumes
    /// independent residuals of equal variance. If each residual is already divided by its known
    /// standard deviation, use [`Self::try_unscaled_covariance`].
    ///
    /// `J` is the last Jacobian the solver factorized. It belongs to the solution or to the point
    /// one step before it, so loose tolerances make the covariance less accurate.
    ///
    /// Returns [`LinalgError::Underdetermined`] if there are no more residuals than parameters,
    /// which leaves nothing to estimate `s²` from (always so after [`GradientDescent`]), and
    /// [`LinalgError::Singular`] if `J` is rank-deficient.
    ///
    /// ```
    /// use multicalc::optimization::LevenbergMarquardt;
    /// use multicalc::scalar::constant;
    /// use multicalc::scalar_fn_vec;
    ///
    /// // Fit y = a + b*t to (0, 1), (1, 3), (2, 4): a = 7/6, b = 3/2.
    /// let residuals = scalar_fn_vec!(|v: &[f64; 2]| [
    ///     constant(-1.0) + v[0],
    ///     constant(-3.0) + v[0] + v[1],
    ///     constant(-4.0) + v[0] + constant(2.0) * v[1],
    /// ]);
    /// let report = LevenbergMarquardt::new().minimize(&residuals, &[0.0, 0.0]).unwrap();
    /// let covariance = report.try_covariance().unwrap();
    /// assert!((covariance[(0, 0)] - 5.0 / 36.0).abs() < 1e-9);
    /// assert!((covariance[(1, 1)] - 1.0 / 12.0).abs() < 1e-9);
    /// ```
    pub fn try_covariance(&self) -> Result<Matrix<N, N, T>, LinalgError> {
        let degrees_of_freedom = self.factor.residual_count.saturating_sub(N);
        if degrees_of_freedom == 0 {
            return Err(LinalgError::Underdetermined);
        }
        let variance = T::TWO * self.objective_function / T::from_usize(degrees_of_freedom);
        let unscaled = self.try_unscaled_covariance()?;
        Ok(Matrix::from_fn(|row, col| variance * unscaled[(row, col)]))
    }

    /// The inverse `(JᵀJ)⁻¹` for the last Jacobian `J` the solver factorized. It is the parameter
    /// covariance when every residual has unit variance.
    ///
    /// Returns [`LinalgError::Singular`] after [`GradientDescent`], which has no `J`, or if `J` is
    /// rank-deficient, by the same test as
    /// [`PivotedQr::solve_least_squares`](crate::linear_algebra::PivotedQr::solve_least_squares).
    ///
    /// ```
    /// use multicalc::optimization::GaussNewton;
    /// use multicalc::scalar::constant;
    /// use multicalc::scalar_fn_vec;
    ///
    /// // The residuals 2x - 6 and y - 5 have JᵀJ = diag(4, 1).
    /// let residuals = scalar_fn_vec!(|v: &[f64; 2]| [
    ///     constant(-6.0) + constant(2.0) * v[0],
    ///     constant(-5.0) + v[1],
    /// ]);
    /// let report = GaussNewton::new().minimize(&residuals, &[0.0, 0.0]).unwrap();
    /// let unscaled = report.try_unscaled_covariance().unwrap();
    /// assert!((unscaled[(0, 0)] - 0.25).abs() < 1e-12);
    /// assert!((unscaled[(1, 1)] - 1.0).abs() < 1e-12);
    /// ```
    #[allow(clippy::indexing_slicing)]
    pub fn try_unscaled_covariance(&self) -> Result<Matrix<N, N, T>, LinalgError> {
        let JacobianFactor {
            triangular,
            permutation,
            residual_count,
        } = &self.factor;

        // Pivoting puts the largest diagonal entry first.
        let mut threshold = T::ZERO;
        let mut inverse = Matrix::<N, N, T>::from_fn(|_, _| T::ZERO);
        for col in 0..N {
            let pivot = triangular[(col, col)];
            if col == 0 {
                threshold = T::EPSILON * T::from_usize(N.max(*residual_count)) * pivot.abs();
            }
            if pivot.abs() <= threshold {
                return Err(LinalgError::Singular);
            }
            // Back-substitute R·R⁻¹ = I for this column.
            inverse[(col, col)] = T::ONE / pivot;
            for row in (0..col).rev() {
                let mut sum = T::ZERO;
                for k in (row + 1)..=col {
                    sum += triangular[(row, k)] * inverse[(k, col)];
                }
                inverse[(row, col)] = -sum / triangular[(row, row)];
            }
        }

        // (JᵀJ)⁻¹ = P·R⁻¹·R⁻ᵀ·Pᵀ.
        let mut unscaled = Matrix::<N, N, T>::from_fn(|_, _| T::ZERO);
        for i in 0..N {
            for j in 0..=i {
                let mut sum = T::ZERO;
                for k in i..N {
                    sum += inverse[(i, k)] * inverse[(j, k)];
                }
                unscaled[(permutation[i], permutation[j])] = sum;
                unscaled[(permutation[j], permutation[i])] = sum;
            }
        }
        Ok(unscaled)
    }
}

/// Whether every element of `values` is finite.
#[must_use]
pub(crate) fn is_finite<const K: usize, T: Numeric>(values: &[T; K]) -> bool {
    values.iter().all(|value| value.is_finite())
}

/// Assembles a report at the final point (objective is half the sum of squared residuals).
pub(crate) fn report<const N: usize, T: Numeric>(
    solution: [T; N],
    residual_norm: T,
    evaluations: usize,
    termination: TerminationReason,
    factor: JacobianFactor<N, T>,
) -> MinimizationReport<N, T> {
    MinimizationReport {
        solution,
        objective_function: T::HALF * residual_norm * residual_norm,
        evaluations,
        termination,
        factor,
    }
}

#[cfg(test)]
mod test;
