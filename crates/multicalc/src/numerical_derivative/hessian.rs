use crate::error::DiffError;
use crate::linear_algebra::Matrix;
use crate::numerical_derivative::autodiff::AutoDiffMulti;
use crate::numerical_derivative::derivator::DerivatorMultiVariable;
use crate::scalar::{Numeric, ScalarFnN};

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

/// Computes the Hessian matrix of a scalar multi-variable function. The differentiation backend
/// defaults to autodiff ([`AutoDiffMulti`]); pass a finite-difference derivator explicitly to use
/// that instead.
pub struct Hessian<D: DerivatorMultiVariable = AutoDiffMulti> {
    derivator: D,
}

impl<D: DerivatorMultiVariable + Default> Default for Hessian<D> {
    fn default() -> Self {
        Hessian {
            derivator: D::default(),
        }
    }
}

impl Hessian<AutoDiffMulti> {
    /// A Hessian using exact autodiff derivatives.
    ///
    /// ```
    /// use multicalc::numerical_derivative::Hessian;
    ///
    /// const H: Hessian = Hessian::new();
    /// ```
    #[inline]
    pub const fn new() -> Self {
        Self::from_derivator(AutoDiffMulti::new())
    }
}

impl<D: DerivatorMultiVariable> Hessian<D> {
    /// Builds a Hessian from an explicit derivator. Use this to supply a custom derivator,
    /// either one from this crate or your own implementation of [`DerivatorMultiVariable`].
    pub const fn from_derivator(derivator: D) -> Self {
        Hessian { derivator }
    }

    /// Returns the Hessian matrix of `function` evaluated at `vector_of_points`.
    ///
    /// The result is the symmetric matrix of second partial derivatives, so entry `(i, j)`
    /// is `d²(function)/d(variable i) d(variable j)`. Only the upper triangle and diagonal
    /// are evaluated; the rest is mirrored, relying on the symmetry of the Hessian.
    ///
    /// # Arguments
    /// * `function` - the scalar function to differentiate.
    /// * `vector_of_points` - the point at which the derivatives are taken.
    ///
    /// # Errors
    /// [`DiffError::StepSizeZero`] if the derivator's step size is zero.
    ///
    /// # Examples
    /// ```
    /// use multicalc::numerical_derivative::Hessian;
    /// use multicalc::scalar::constant;
    /// use multicalc::scalar_fn;
    ///
    /// // f(x, y) = y*sin(x) + 2*x*e^y
    /// let function =
    ///     scalar_fn!(|args: &[f64; 2]| args[1] * args[0].sin() + constant(2.0) * args[0] * args[1].exp());
    /// let point = [1.0, 2.0];
    ///
    /// let hessian: Hessian = Hessian::default();
    /// let result = hessian.evaluate(&function, &point).unwrap();
    /// assert!(f64::abs(result[(0, 0)] - (-2.0 * f64::sin(1.0))) < 1e-12);
    /// ```
    pub fn evaluate<F: ScalarFnN<NUM_VARS>, const NUM_VARS: usize>(
        &self,
        function: &F,
        vector_of_points: &[D::Scalar; NUM_VARS],
    ) -> Result<Matrix<NUM_VARS, NUM_VARS, D::Scalar>, DiffError> {
        let mut result: Matrix<NUM_VARS, NUM_VARS, D::Scalar> =
            Matrix::from_fn(|_, _| <D::Scalar as Numeric>::ZERO);

        for row_index in 0..NUM_VARS {
            for col_index in row_index..NUM_VARS {
                let value = self.derivator.second_partial_derivative(
                    function,
                    &[row_index, col_index],
                    vector_of_points,
                )?;
                result[(row_index, col_index)] = value;
                // a Hessian is symmetric, so mirror instead of recomputing
                result[(col_index, row_index)] = value;
            }
        }

        Ok(result)
    }

    /// Same as [`Hessian::evaluate`] but returns a heap-allocated `Vec<Vec<_>>`, which avoids a
    /// stack overflow on large inputs. Requires the `alloc` feature (off by default).
    ///
    /// The result is the symmetric matrix of second partial derivatives, so entry `(i, j)`
    /// is `d²(function)/d(variable i) d(variable j)`. Only the upper triangle and diagonal
    /// are evaluated; the rest is mirrored, relying on the symmetry of the Hessian.
    ///
    /// # Arguments
    /// * `function` - the scalar function to differentiate.
    /// * `vector_of_points` - the point at which the derivatives are taken.
    ///
    /// # Errors
    /// [`DiffError::StepSizeZero`] if the derivator's step size is zero.
    ///
    /// # Examples
    /// ```
    /// use multicalc::numerical_derivative::Hessian;
    /// use multicalc::scalar::constant;
    /// use multicalc::scalar_fn;
    ///
    /// // f(x, y) = y*sin(x) + 2*x*e^y
    /// let function =
    ///     scalar_fn!(|args: &[f64; 2]| args[1] * args[0].sin() + constant(2.0) * args[0] * args[1].exp());
    ///
    /// let hessian: Hessian = Hessian::default();
    /// let result = hessian.evaluate_on_heap(&function, &[1.0, 2.0]).unwrap();
    ///
    /// // d²f/dx dy = cos(x) + 2*e^y, and the matrix is symmetric
    /// assert!(f64::abs(result[0][1] - (f64::cos(1.0) + 2.0 * f64::exp(2.0))) < 1e-12);
    /// assert_eq!(result[0][1], result[1][0]);
    /// ```
    #[cfg(feature = "alloc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
    pub fn evaluate_on_heap<F: ScalarFnN<NUM_VARS>, const NUM_VARS: usize>(
        &self,
        function: &F,
        vector_of_points: &[D::Scalar; NUM_VARS],
    ) -> Result<Vec<Vec<D::Scalar>>, DiffError> {
        let mut result: Vec<Vec<D::Scalar>> = vec![vec![D::Scalar::ZERO; NUM_VARS]; NUM_VARS];

        // the explicit indices are needed for the mirror write `result[col_index][row_index]`.
        #[allow(clippy::needless_range_loop)]
        for row_index in 0..NUM_VARS {
            for col_index in row_index..NUM_VARS {
                let value = self.derivator.second_partial_derivative(
                    function,
                    &[row_index, col_index],
                    vector_of_points,
                )?;
                result[row_index][col_index] = value;
                // a Hessian is symmetric, so mirror instead of recomputing
                result[col_index][row_index] = value;
            }
        }

        Ok(result)
    }
}
