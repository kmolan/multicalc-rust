//! Backtracking line search for the scalar-objective solvers.

use crate::scalar::{Numeric, ScalarFnN};

/// Fraction of the decrease predicted by the slope that a step must achieve.
///
/// An exact step on a quadratic achieves one half, so this accepts a full quasi-Newton step. A much
/// smaller fraction also accepts steps near twice the exact length, which only bounce across the
/// valley.
const SUFFICIENT_DECREASE: f64 = 0.25;

/// Maximum step halvings in one search.
const MAX_HALVINGS: usize = 60;

/// A step accepted by [`backtracking_line_search`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct AcceptedStep<const N: usize, T> {
    /// The step length `α`.
    pub(crate) length: T,
    /// The new point `x + α·p`.
    pub(crate) point: [T; N],
    /// The objective at the new point.
    pub(crate) value: T,
}

/// Halves the step `α` from `initial_length` until it meets the Armijo condition
/// `f(x + α·p) ≤ f(x) + c·α·slope`, where `slope` is the directional derivative `∇f(x)·p < 0`.
///
/// A trial at `NaN` or positive infinity is rejected like an uphill one, so the search backs out of
/// a region where `f` is undefined. A trial at negative infinity is accepted, and the caller must
/// check for it. Adds the number of trials to `evaluations`. If the halvings run out, returns the
/// shortest step length tried, so the caller can tell a step too short to matter from a failure.
pub(crate) fn backtracking_line_search<F: ScalarFnN<N>, T: Numeric, const N: usize>(
    f: &F,
    point: &[T; N],
    value: T,
    direction: &[T; N],
    slope: T,
    initial_length: T,
    evaluations: &mut usize,
) -> Result<AcceptedStep<N, T>, T> {
    let required_slope = T::from_f64(SUFFICIENT_DECREASE) * slope;
    let mut length = initial_length;
    let mut halvings = 0;
    loop {
        let trial_point: [T; N] = core::array::from_fn(|i| point[i] + length * direction[i]);
        let trial = f.eval(&trial_point);
        *evaluations += 1;
        if trial <= value + length * required_slope {
            return Ok(AcceptedStep {
                length,
                point: trial_point,
                value: trial,
            });
        }
        if halvings == MAX_HALVINGS {
            return Err(length);
        }
        length *= T::HALF;
        halvings += 1;
    }
}
