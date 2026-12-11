//! Forward-mode dual numbers for exact first derivatives.
//!
//! A [`Dual`] carries a value and a derivative together. Evaluating a function on a
//! [`Dual::variable`] returns `f(x)` and `f'(x)` in one pass, exact to rounding and with
//! no allocation. Because `Dual` implements [`Numeric`], any function written generically
//! over `Numeric` can be differentiated by calling it with `Dual` instead of a plain float.

use core::cmp::Ordering;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::scalar::Numeric;

/// A dual number `value + deriv·ε`, where `ε² = 0`.
///
/// The arithmetic and [`Numeric`] methods propagate the derivative by the chain rule, so
/// `deriv` tracks the first derivative of whatever expression built the value.
#[derive(Debug, Clone, Copy)]
pub struct Dual<T: Numeric = f64> {
    /// The value, `f(x)`.
    pub value: T,
    /// The first derivative, `f'(x)`.
    pub deriv: T,
}

impl<T: Numeric> Dual<T> {
    /// A dual number with an explicit value and derivative.
    #[inline]
    #[must_use]
    pub fn new(value: T, deriv: T) -> Self {
        Dual { value, deriv }
    }

    /// A constant, whose derivative with respect to the variable is zero.
    #[inline]
    #[must_use]
    pub fn constant(value: T) -> Self {
        Dual {
            value,
            deriv: T::ZERO,
        }
    }

    /// The independent variable, seeded with derivative one.
    #[inline]
    #[must_use]
    pub fn variable(value: T) -> Self {
        Dual {
            value,
            deriv: T::ONE,
        }
    }
}

impl<T: Numeric> Add for Dual<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Dual {
            value: self.value + rhs.value,
            deriv: self.deriv + rhs.deriv,
        }
    }
}

impl<T: Numeric> Sub for Dual<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Dual {
            value: self.value - rhs.value,
            deriv: self.deriv - rhs.deriv,
        }
    }
}

impl<T: Numeric> Mul for Dual<T> {
    type Output = Self;
    /// Product rule: `(uv)' = u'v + uv'`.
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Dual {
            value: self.value * rhs.value,
            deriv: self.value * rhs.deriv + self.deriv * rhs.value,
        }
    }
}

impl<T: Numeric> Div for Dual<T> {
    type Output = Self;
    /// Quotient rule: `(u/v)' = (u'v − uv') / v²`. A zero divisor yields `inf`/`NaN`, as with
    /// plain floats.
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Dual {
            value: self.value / rhs.value,
            deriv: (self.deriv * rhs.value - self.value * rhs.deriv) / (rhs.value * rhs.value),
        }
    }
}

impl<T: Numeric> Neg for Dual<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Dual {
            value: -self.value,
            deriv: -self.deriv,
        }
    }
}

impl<T: Numeric> AddAssign for Dual<T> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<T: Numeric> SubAssign for Dual<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<T: Numeric> MulAssign for Dual<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<T: Numeric> DivAssign for Dual<T> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

// Comparison uses only the value, so ordering and equality of a `Dual` match the
// underlying scalar; the derivative does not take part. Two duals with equal value but
// different derivative therefore compare equal, so `Dual` is not suited as a map/set key.
impl<T: Numeric> PartialEq for Dual<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<T: Numeric> PartialOrd for Dual<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

impl<T: Numeric> Numeric for Dual<T> {
    const ZERO: Self = Dual {
        value: T::ZERO,
        deriv: T::ZERO,
    };
    const ONE: Self = Dual {
        value: T::ONE,
        deriv: T::ZERO,
    };
    const TWO: Self = Dual {
        value: T::TWO,
        deriv: T::ZERO,
    };
    const THREE: Self = Dual {
        value: T::THREE,
        deriv: T::ZERO,
    };
    const HALF: Self = Dual {
        value: T::HALF,
        deriv: T::ZERO,
    };
    const TEN: Self = Dual {
        value: T::TEN,
        deriv: T::ZERO,
    };
    const HUNDRED: Self = Dual {
        value: T::HUNDRED,
        deriv: T::ZERO,
    };
    const ONE_HUNDRED_EIGHTY: Self = Dual {
        value: T::ONE_HUNDRED_EIGHTY,
        deriv: T::ZERO,
    };
    const PI: Self = Dual {
        value: T::PI,
        deriv: T::ZERO,
    };
    const TWO_PI: Self = Dual {
        value: T::TWO_PI,
        deriv: T::ZERO,
    };
    const EPSILON: Self = Dual {
        value: T::EPSILON,
        deriv: T::ZERO,
    };
    const EPSILON_X4: Self = Dual {
        value: T::EPSILON_X4,
        deriv: T::ZERO,
    };
    const EPSILON_X30: Self = Dual {
        value: T::EPSILON_X30,
        deriv: T::ZERO,
    };
    const NAN: Self = Dual {
        value: T::NAN,
        deriv: T::ZERO,
    };
    const INFINITY: Self = Dual {
        value: T::INFINITY,
        deriv: T::ZERO,
    };
    const NEG_INFINITY: Self = Dual {
        value: T::NEG_INFINITY,
        deriv: T::ZERO,
    };
    const MAX: Self = Dual {
        value: T::MAX,
        deriv: T::ZERO,
    };
    const MIN_POSITIVE: Self = Dual {
        value: T::MIN_POSITIVE,
        deriv: T::ZERO,
    };

    type Constant = T;

    #[inline]
    fn from_f64(value: f64) -> Self {
        Dual::constant(T::from_f64(value))
    }
    #[inline]
    fn from_u64(value: u64) -> Self {
        Dual::constant(T::from_u64(value))
    }
    #[inline]
    fn from_usize(value: usize) -> Self {
        Dual::constant(T::from_usize(value))
    }

    /// Derivative of `|x|` is its sign; the subgradient at zero is taken as `+1`.
    #[inline]
    fn abs(self) -> Self {
        let deriv = if self.value < T::ZERO {
            -self.deriv
        } else {
            self.deriv
        };
        Dual {
            value: self.value.abs(),
            deriv,
        }
    }
    /// At `value == 0` the derivative is unbounded (`1/(2·0)`) and becomes `inf`/`NaN`.
    #[inline]
    fn sqrt(self) -> Self {
        let root = self.value.sqrt();
        Dual {
            value: root,
            deriv: self.deriv / (T::TWO * root),
        }
    }
    /// At `value == 0` the derivative is unbounded (`1/(3·0)`) and becomes `inf`/`NaN`.
    #[inline]
    fn cbrt(self) -> Self {
        let root = self.value.cbrt();
        Dual {
            value: root,
            deriv: self.deriv / (T::THREE * root * root),
        }
    }
    #[inline]
    fn sin(self) -> Self {
        // A constant needs one function; a non-finite value keeps the NaN derivative of the
        // full form.
        if self.deriv == T::ZERO && self.value.is_finite() {
            return Dual {
                value: self.value.sin(),
                deriv: T::ZERO,
            };
        }
        let (sine, cosine) = self.value.sin_cos();
        Dual {
            value: sine,
            deriv: cosine * self.deriv,
        }
    }
    #[inline]
    fn cos(self) -> Self {
        // A constant needs one function; a non-finite value keeps the NaN derivative of the
        // full form.
        if self.deriv == T::ZERO && self.value.is_finite() {
            return Dual {
                value: self.value.cos(),
                deriv: T::ZERO,
            };
        }
        let (sine, cosine) = self.value.sin_cos();
        Dual {
            value: cosine,
            deriv: -sine * self.deriv,
        }
    }
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        let (sine, cosine) = self.value.sin_cos();
        (
            Dual {
                value: sine,
                deriv: cosine * self.deriv,
            },
            Dual {
                value: cosine,
                deriv: -sine * self.deriv,
            },
        )
    }
    #[inline]
    fn tan(self) -> Self {
        let tan_val = self.value.tan();
        Dual {
            value: tan_val,
            deriv: (T::ONE + tan_val * tan_val) * self.deriv,
        }
    }
    #[inline]
    fn exp(self) -> Self {
        let exp_val = self.value.exp();
        Dual {
            value: exp_val,
            deriv: exp_val * self.deriv,
        }
    }
    #[inline]
    fn expm1(self) -> Self {
        let exp_val = self.value.exp();
        let em1 = self.value.expm1();
        Dual {
            value: em1,
            deriv: exp_val * self.deriv,
        }
    }
    /// Defined for `value > 0`; at `0` the value is `-inf` and the derivative unbounded.
    #[inline]
    fn log(self) -> Self {
        Dual {
            value: self.value.log(),
            deriv: self.deriv / self.value,
        }
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Dual {
            value: self.value.ln_1p(),
            deriv: self.deriv / (self.value + T::ONE),
        }
    }

    #[inline]
    fn log2(self) -> Self {
        Self {
            value: self.value.log2(),
            deriv: self.deriv / self.value / T::TWO.log(),
        }
    }

    #[inline]
    fn log10(self) -> Self {
        Self {
            value: self.value.log10(),
            deriv: self.deriv / self.value / T::TEN.log(),
        }
    }

    /// Four-quadrant arctangent. With `y = self` and `x = other`, the derivative is
    /// `(x·y′ − y·x′) / (x² + y²)`.
    #[inline]
    fn atan2(self, other: Self) -> Self {
        let denom = self.value * self.value + other.value * other.value;
        Dual {
            value: self.value.atan2(other.value),
            deriv: (other.value * self.deriv - self.value * other.deriv) / denom,
        }
    }
    /// Magnitude of `self` with the sign of `sign`. The derivative follows `self`, flipping
    /// sign when `self` and `sign` disagree; the sign argument carries no derivative.
    #[inline]
    fn copysign(self, sign: Self) -> Self {
        let same = (self.value < T::ZERO) == (sign.value < T::ZERO);
        Dual {
            value: self.value.copysign(sign.value),
            deriv: if same { self.deriv } else { -self.deriv },
        }
    }
    /// Largest integer `<= self`. A step function, so the derivative is zero.
    #[inline]
    fn floor(self) -> Self {
        Dual {
            value: self.value.floor(),
            deriv: T::ZERO,
        }
    }

    /// Largest integer `>= self`. A step function, so the derivative is zero.
    #[inline]
    fn ceil(self) -> Self {
        Dual {
            value: self.value.ceil(),
            deriv: T::ZERO,
        }
    }

    /// Nearest integer, ties away from zero. A step function, so the derivative is zero.
    #[inline]
    fn round(self) -> Self {
        Dual {
            value: self.value.round(),
            deriv: T::ZERO,
        }
    }

    /// Rounds towards zero, effectively removing the decimal part.
    /// A step function, so the derivative is zero.
    #[inline]
    fn trunc(self) -> Self {
        Dual {
            value: self.value.trunc(),
            deriv: T::ZERO,
        }
    }

    /// Restrict a value to the interval `[min, max]`. Inside this range
    /// it is the identity function, so nothing changes. Outside this range
    /// it is a constant function (equal to either `min` or `max`), so the derivative
    /// is equal to zero.
    #[inline]
    fn clamp(self, min: Self::Constant, max: Self::Constant) -> Self {
        if self.value < min {
            Self {
                value: min,
                deriv: T::ZERO,
            }
        } else if max < self.value {
            Self {
                value: max,
                deriv: T::ZERO,
            }
        } else {
            self
        }
    }

    /// Reflects the value only; the derivative is not inspected.
    #[inline]
    fn is_nan(self) -> bool {
        self.value.is_nan()
    }
    /// Reflects the value only; a finite value can still carry a non-finite derivative
    /// (e.g. from `sqrt(0)` or `ln(0)`).
    #[inline]
    fn is_finite(self) -> bool {
        self.value.is_finite()
    }
    /// Reflects the value only; an infinite value can still carry a finite derivative.
    #[inline]
    fn is_infinite(self) -> bool {
        self.value.is_infinite()
    }
}
