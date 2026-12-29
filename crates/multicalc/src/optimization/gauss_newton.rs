//! The Gauss-Newton least-squares solver.

use crate::error::SolveError;
use crate::linear_algebra::Vector;
use crate::linear_algebra::{PivotedQr, enorm, max};
use crate::numerical_derivative::AutoDiffMulti;
use crate::numerical_derivative::DerivatorMultiVariable;
use crate::numerical_derivative::Jacobian;
use crate::optimization::{
    JacobianFactor, MinimizationReport, TerminationReason, is_finite, report,
};
use crate::scalar::{Numeric, VectorFn};

/// Maximum step halvings per iteration when backtracking is enabled.
const MAX_BACKTRACK: usize = 20;

/// A Gauss-Newton least-squares solver — the undamped sibling of `LevenbergMarquardt`, fast when
/// the Jacobian is well conditioned near the solution.
///
/// It has no trust region, so on ill-conditioned or far-from-solution problems it can diverge or
/// fail on a rank-deficient step; use `LevenbergMarquardt` there, or enable backtracking. The
/// Jacobian defaults to exact autodiff ([`AutoDiffMulti`]).
///
/// # Examples
/// ```
/// use multicalc::optimization::GaussNewton;
/// use multicalc::numerical_derivative::AutoDiffMulti;
/// use multicalc::scalar::constant;
/// use multicalc::scalar_fn_vec;
///
/// // Fit y = a + b*t to points on y = 2t + 1; a linear residual is solved in one step.
/// let f = scalar_fn_vec!(|point: &[f64; 2]| [
///     constant(-1.0) + point[1],
///     constant(-3.0) + point[0] + point[1],
///     constant(-5.0) + constant(2.0) * point[0] + point[1],
/// ]);
/// let initial_guess = [0.0, 0.0];
///
/// let solver = GaussNewton::<AutoDiffMulti>::default();
/// let report = solver.minimize(&f, &initial_guess).unwrap();
/// assert!((report.solution[0] - 2.0).abs() < 1e-9);
/// assert!((report.solution[1] - 1.0).abs() < 1e-9);
/// ```
pub struct GaussNewton<D: DerivatorMultiVariable = AutoDiffMulti> {
    derivator: D,
    ftol: D::Scalar,
    xtol: D::Scalar,
    gtol: D::Scalar,
    patience: usize,
    backtracking: bool,
}

impl<D: DerivatorMultiVariable + Default> Default for GaussNewton<D> {
    fn default() -> Self {
        Self::from_derivator(D::default())
    }
}

impl GaussNewton<AutoDiffMulti> {
    /// A solver using exact autodiff derivatives.
    ///
    /// ```
    /// use multicalc::optimization::GaussNewton;
    ///
    /// const SOLVER: GaussNewton = GaussNewton::new();
    /// ```
    #[inline]
    pub const fn new() -> Self {
        Self::from_derivator(AutoDiffMulti::new())
    }
}

impl<D: DerivatorMultiVariable> GaussNewton<D> {
    /// Builds a solver with a specific differentiation backend and default settings:
    /// tolerances of `30·EPSILON`, patience `100`, backtracking off.
    pub const fn from_derivator(derivator: D) -> Self {
        let tol = D::Scalar::EPSILON_X30;
        GaussNewton {
            derivator,
            ftol: tol,
            xtol: tol,
            gtol: tol,
            patience: 100,
            backtracking: false,
        }
    }

    /// Sets the relative tolerance on the sum of squared residuals.
    #[must_use]
    pub const fn with_ftol(mut self, ftol: D::Scalar) -> Self {
        self.ftol = ftol;
        self
    }

    /// Sets the relative tolerance on the parameter step.
    #[must_use]
    pub const fn with_xtol(mut self, xtol: D::Scalar) -> Self {
        self.xtol = xtol;
        self
    }

    /// Sets the tolerance on the scaled gradient norm.
    #[must_use]
    pub const fn with_gtol(mut self, gtol: D::Scalar) -> Self {
        self.gtol = gtol;
        self
    }

    /// Sets the maximum number of iterations.
    #[must_use]
    pub const fn with_patience(mut self, patience: usize) -> Self {
        self.patience = patience;
        self
    }

    /// Enables a backtracking line search: if a full step does not reduce the residual norm, the
    /// step is halved until it does (or the safeguard gives up). Off by default.
    #[must_use]
    pub const fn with_backtracking(mut self, backtracking: bool) -> Self {
        self.backtracking = backtracking;
        self
    }

    /// Minimizes `‖f(x)‖²` starting from `initial_guess`.
    ///
    /// Errors: [`NonFinite`](SolveError::NonFinite) on a non-finite residual or Jacobian,
    /// [`Linalg`](SolveError::Linalg) wrapping [`Underdetermined`](crate::error::LinalgError::Underdetermined)
    /// if there are fewer residuals than parameters, [`Linalg`](SolveError::Linalg) wrapping
    /// [`Singular`](crate::error::LinalgError::Singular) if a step hits a rank-deficient Jacobian, or
    /// [`DidNotConverge`](SolveError::DidNotConverge) if the budget runs out.
    pub fn minimize<F, const N: usize, const M: usize>(
        &self,
        f: &F,
        initial_guess: &[D::Scalar; N],
    ) -> Result<MinimizationReport<N, D::Scalar>, SolveError>
    where
        D: Clone,
        F: VectorFn<N, M>,
    {
        let zero = D::Scalar::ZERO;
        let half = D::Scalar::HALF;

        let jacobian = Jacobian::from_derivator(self.derivator.clone());

        let mut x = *initial_guess;
        let mut residuals = f.eval(&x);
        if !is_finite(&residuals) {
            return Err(SolveError::NonFinite);
        }
        let mut fnorm = enorm(&residuals);
        let mut evaluations = 1usize;

        for _ in 0..self.patience {
            let j = jacobian.evaluate(f, &x)?;
            if !j.is_finite() {
                return Err(SolveError::NonFinite);
            }
            let pivoted_qr = PivotedQr::decompose(j)?;
            let factor = JacobianFactor {
                triangular: pivoted_qr.triangular(),
                permutation: pivoted_qr.permutation,
                residual_count: M,
            };

            // Already at a perfect fit.
            if fnorm == zero {
                return Ok(report(
                    x,
                    fnorm,
                    evaluations,
                    TerminationReason::Gtol,
                    factor,
                ));
            }

            // Gradient convergence: max over columns of |(Jᵀr)_c| / (fnorm · ‖columnₙ‖).
            let gradient = j.transpose() * Vector::new(residuals);
            let grad = *gradient.as_array();
            let mut gnorm = zero;
            for (col, &column_norm) in pivoted_qr.column_norms.iter().enumerate() {
                if column_norm != zero {
                    gnorm = max(gnorm, (grad[col] / (fnorm * column_norm)).abs());
                }
            }
            if gnorm <= self.gtol {
                return Ok(report(
                    x,
                    fnorm,
                    evaluations,
                    TerminationReason::Gtol,
                    factor,
                ));
            }

            // Gauss-Newton step (errors on a rank-deficient Jacobian).
            let step = pivoted_qr.solve_least_squares(Vector::new(residuals))?;
            let step_arr = *step.as_array();

            // Take a step, shrinking it (when backtracking) until it is finite and lowers the
            // cost. A non-finite or cost-increasing trial triggers another halving.
            let mut alpha = D::Scalar::ONE;
            let mut tries = 0;
            let (x_new, residuals_new, fnorm_new) = loop {
                let candidate: [D::Scalar; N] =
                    core::array::from_fn(|k| x[k] - alpha * step_arr[k]);
                let trial = f.eval(&candidate);
                evaluations += 1;
                let finite = is_finite(&trial);
                let candidate_fnorm = if finite {
                    enorm(&trial)
                } else {
                    D::Scalar::INFINITY
                };

                if !self.backtracking {
                    if !finite {
                        return Err(SolveError::NonFinite);
                    }
                    break (candidate, trial, candidate_fnorm);
                }
                if (finite && candidate_fnorm < fnorm) || tries >= MAX_BACKTRACK {
                    if !finite {
                        return Err(SolveError::NonFinite);
                    }
                    break (candidate, trial, candidate_fnorm);
                }
                alpha *= half;
                tries += 1;
            };

            let step_norm = alpha * enorm(step.as_array());
            let previous_fnorm = fnorm;
            x = x_new;
            residuals = residuals_new;
            fnorm = fnorm_new;
            let xnorm = enorm(&x);

            // Convergence on the step and on the cost reduction.
            if step_norm <= self.xtol * xnorm {
                return Ok(report(
                    x,
                    fnorm,
                    evaluations,
                    TerminationReason::Xtol,
                    factor,
                ));
            }
            if (previous_fnorm - fnorm).abs() <= self.ftol * previous_fnorm {
                return Ok(report(
                    x,
                    fnorm,
                    evaluations,
                    TerminationReason::Ftol,
                    factor,
                ));
            }
        }

        Err(SolveError::DidNotConverge { iters: evaluations })
    }
}
