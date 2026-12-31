//! The gradient-descent solver for scalar objectives.

use crate::error::SolveError;
use crate::linear_algebra::{enorm, max};
use crate::numerical_derivative::AutoDiffMulti;
use crate::numerical_derivative::DerivatorMultiVariable;
use crate::optimization::line_search::backtracking_line_search;
use crate::optimization::{JacobianFactor, MinimizationReport, TerminationReason};
use crate::scalar::{Numeric, ScalarFnN};

/// A gradient-descent solver for a scalar objective `f: Rⁿ → R`, for costs that are not a sum of
/// squared residuals.
///
/// Each iteration steps `x ← x − α·∇f(x)`, with `α` from a backtracking (Armijo) line search, so
/// there is no learning rate to tune. The gradient defaults to exact forward-mode autodiff
/// ([`AutoDiffMulti`]), which evaluates `f` once per variable.
///
/// Convergence is linear, at a rate set by the conditioning of `f`. A badly conditioned objective
/// such as Rosenbrock takes tens of thousands of iterations, far past the default budget. For a sum
/// of squared residuals, use `LevenbergMarquardt`.
///
/// # Examples
/// ```
/// use multicalc::optimization::GradientDescent;
/// use multicalc::scalar::constant;
/// use multicalc::scalar_fn;
///
/// // f(x, y) = (x - 1)^2 + 4y^2 + xy; the minimum is at (16/15, -2/15).
/// let objective = scalar_fn!(|point: &[f64; 2]| {
///     let offset = constant(-1.0) + point[0];
///     offset * offset + constant(4.0) * point[1] * point[1] + point[0] * point[1]
/// });
/// let report = GradientDescent::new().minimize(&objective, &[5.0, 5.0]).unwrap();
/// assert!((report.solution[0] - 16.0 / 15.0).abs() < 1e-6);
/// assert!((report.solution[1] + 2.0 / 15.0).abs() < 1e-6);
/// ```
pub struct GradientDescent<D: DerivatorMultiVariable = AutoDiffMulti> {
    derivator: D,
    ftol: D::Scalar,
    xtol: D::Scalar,
    gtol: D::Scalar,
    patience: usize,
}

impl<D: DerivatorMultiVariable + Default> Default for GradientDescent<D> {
    fn default() -> Self {
        Self::from_derivator(D::default())
    }
}

impl GradientDescent<AutoDiffMulti> {
    /// A solver using exact autodiff derivatives.
    ///
    /// ```
    /// use multicalc::optimization::GradientDescent;
    ///
    /// const SOLVER: GradientDescent = GradientDescent::new();
    /// ```
    #[inline]
    pub const fn new() -> Self {
        Self::from_derivator(AutoDiffMulti::new())
    }
}

impl<D: DerivatorMultiVariable> GradientDescent<D> {
    /// Builds a solver with a specific differentiation backend and default settings:
    /// tolerances of `30·EPSILON`, patience `1000`.
    pub const fn from_derivator(derivator: D) -> Self {
        let tol = D::Scalar::EPSILON_X30;
        GradientDescent {
            derivator,
            ftol: tol,
            xtol: tol,
            gtol: tol,
            patience: 1000,
        }
    }

    /// Sets the relative tolerance on the decrease of the objective in one step.
    #[must_use]
    pub const fn with_ftol(mut self, ftol: D::Scalar) -> Self {
        self.ftol = ftol;
        self
    }

    /// Sets the tolerance on the parameter step, relative to the size of `x` or to `1` when `x` is
    /// smaller, so it still holds near the origin.
    #[must_use]
    pub const fn with_xtol(mut self, xtol: D::Scalar) -> Self {
        self.xtol = xtol;
        self
    }

    /// Sets the tolerance on the gradient: the solver stops when `‖∇f‖·max(1, ‖x‖) ≤ gtol·|f|`, so
    /// the test does not depend on the units of `f`. Where the minimum value is `0`, this holds only
    /// at a zero gradient, and the step tolerance stops the solver instead.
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

    /// Minimizes `f` starting from `initial_guess`.
    ///
    /// The report's `evaluations` counts the evaluations of `f` itself, not the gradient passes.
    ///
    /// Errors: [`NonFinite`](SolveError::NonFinite) if `f` or its squared gradient norm is
    /// non-finite at an iterate, which is also how an objective with no lower bound can end,
    /// [`Diff`](SolveError::Diff) if the derivator fails, or
    /// [`DidNotConverge`](SolveError::DidNotConverge) if the iteration budget runs out, or the line
    /// search finds no acceptable step and its shortest trial is still longer than `xtol`.
    pub fn minimize<F: ScalarFnN<N>, const N: usize>(
        &self,
        f: &F,
        initial_guess: &[D::Scalar; N],
    ) -> Result<MinimizationReport<N, D::Scalar>, SolveError> {
        self.descend(f, initial_guess, |point| {
            let mut gradient = [D::Scalar::ZERO; N];
            for (i, slot) in gradient.iter_mut().enumerate() {
                *slot = self.derivator.first_partial_derivative(f, i, point)?;
            }
            Ok(gradient)
        })
    }

    fn descend<F: ScalarFnN<N>, const N: usize>(
        &self,
        f: &F,
        initial_guess: &[D::Scalar; N],
        mut gradient_at: impl FnMut(&[D::Scalar; N]) -> Result<[D::Scalar; N], SolveError>,
    ) -> Result<MinimizationReport<N, D::Scalar>, SolveError> {
        let zero = D::Scalar::ZERO;
        let one = D::Scalar::ONE;

        let mut x = *initial_guess;
        let mut value = f.eval(&x);
        if !value.is_finite() {
            return Err(SolveError::NonFinite);
        }
        let mut evaluations = 1usize;
        let mut step_length = zero;

        for iteration in 0..self.patience {
            let gradient = gradient_at(&x)?;
            let direction = gradient.map(|partial| -partial);
            let mut slope = zero;
            for (&partial, &component) in gradient.iter().zip(&direction) {
                slope += partial * component;
            }
            if !slope.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let gradient_norm = enorm(&gradient);
            if iteration == 0 {
                // The gradient's length says nothing about the distance to the minimum, so the
                // first trial moves by the size of x.
                step_length = max(one, enorm(&x)) / gradient_norm;
            }
            // The first-order change of f over a distance the size of x, against f itself.
            if gradient_norm * max(one, enorm(&x)) <= self.gtol * value.abs() {
                return Ok(scalar_report(
                    x,
                    value,
                    evaluations,
                    TerminationReason::Gtol,
                ));
            }

            let step = match backtracking_line_search(
                f,
                &x,
                value,
                &direction,
                slope,
                step_length,
                &mut evaluations,
            ) {
                Ok(step) => step,
                // Not even a negligible step lowers f, as where f rounds to its minimum value, so
                // x is already as close as the step tolerance asks.
                Err(shortest) if shortest * gradient_norm <= self.xtol * max(one, enorm(&x)) => {
                    return Ok(scalar_report(
                        x,
                        value,
                        evaluations,
                        TerminationReason::Xtol,
                    ));
                }
                Err(_) => break,
            };
            if !step.value.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let decrease = value - step.value;
            let previous_value = value;
            x = step.point;
            value = step.value;
            // Let the step grow again, because the search only shrinks it.
            step_length = D::Scalar::TWO * step.length;

            if step.length * gradient_norm <= self.xtol * max(one, enorm(&x)) {
                return Ok(scalar_report(
                    x,
                    value,
                    evaluations,
                    TerminationReason::Xtol,
                ));
            }
            if decrease <= self.ftol * previous_value.abs() {
                return Ok(scalar_report(
                    x,
                    value,
                    evaluations,
                    TerminationReason::Ftol,
                ));
            }
        }

        Err(SolveError::DidNotConverge { iters: evaluations })
    }
}

#[cfg(feature = "alloc")]
#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
impl<T: Numeric> GradientDescent<AutoDiffMulti<T>> {
    /// Same as [`minimize`](Self::minimize), but with the gradient from one reverse-mode pass
    /// instead of one forward-mode pass per variable. Use it for an objective of many variables;
    /// with few, recording the tape costs more than the passes it saves.
    ///
    /// Requires the `alloc` feature. One [`Tape`](crate::scalar::Tape) is reused across iterations.
    ///
    /// ```
    /// use multicalc::optimization::GradientDescent;
    /// use multicalc::scalar_fn;
    ///
    /// // f(x) = Σ (i + 1)·xᵢ², with its minimum at the origin.
    /// let objective = scalar_fn!(|point: &[f64; 8]| {
    ///     let mut sum = S::ZERO;
    ///     for (i, &x) in point.iter().enumerate() {
    ///         sum += S::from_usize(i + 1) * x * x;
    ///     }
    ///     sum
    /// });
    /// let report = GradientDescent::new()
    ///     .minimize_reverse_mode(&objective, &[1.0; 8])
    ///     .unwrap();
    /// assert!(report.solution.iter().all(|x| x.abs() < 1e-12));
    /// ```
    pub fn minimize_reverse_mode<F: ScalarFnN<N>, const N: usize>(
        &self,
        f: &F,
        initial_guess: &[T; N],
    ) -> Result<MinimizationReport<N, T>, SolveError> {
        let mut tape = crate::scalar::Tape::new();
        self.descend(f, initial_guess, |point| Ok(tape.gradient(f, point)))
    }
}

/// A report with no Jacobian behind it, so its covariance methods return an error.
fn scalar_report<const N: usize, T: Numeric>(
    solution: [T; N],
    objective_function: T,
    evaluations: usize,
    termination: TerminationReason,
) -> MinimizationReport<N, T> {
    MinimizationReport {
        solution,
        objective_function,
        evaluations,
        termination,
        factor: JacobianFactor::none(),
    }
}
