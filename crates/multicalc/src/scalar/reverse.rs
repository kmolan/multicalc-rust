//! Tape-based reverse-mode automatic differentiation for exact first-order gradients.
//!
//! Forward-mode [`Dual`](crate::scalar::Dual) numbers compute one directional derivative per
//! evaluation, so an `N`-input gradient takes `N` passes. Reverse mode records every arithmetic
//! and [`Numeric`] operation onto a [`Tape`] during a single forward evaluation, then sweeps the
//! tape backward from the output to accumulate every partial derivative in one pass — O(1)
//! evaluations regardless of input count.
//!
//! Because [`TapeVar`] implements [`Numeric`], any generic `Numeric` function (including
//! [`ScalarFnN`](crate::scalar::ScalarFnN) and `scalar_fn!`) can be differentiated in reverse
//! mode without rewriting it. Requires the `alloc` feature.

use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::cmp::Ordering;
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::scalar::{Numeric, ScalarFnN};

/// One recorded operation on a [`Tape`].
#[derive(Debug, Clone, Copy)]
enum Node<T: Numeric> {
    /// An independent input variable registered with [`Tape::var`].
    Leaf,
    /// A single-argument operation (or a binary operation with one constant operand).
    Unary { parent: usize, partial: T },
    /// A two-argument operation where both operands live on the tape.
    Binary {
        left: usize,
        right: usize,
        partial_left: T,
        partial_right: T,
    },
}

/// Recording tape (Wengert list) for reverse-mode automatic differentiation.
///
/// Register inputs with [`Tape::var`], [`Tape::vars`], or [`Tape::vars_array`], evaluate a
/// generic [`Numeric`] expression to produce an output [`TapeVar`], and call
/// [`TapeVar::backward`] to obtain all partial derivatives in one reverse sweep. Call
/// [`Tape::clear`] between optimization iterations to reuse the backing allocation.
///
/// ```
/// use multicalc::{Numeric, Tape};
///
/// let tape = Tape::new();
/// let x = tape.var(2.0_f64);
/// let y = tape.var(3.0_f64);
/// // f(x, y) = x^2 * y + sin(x)
/// let out = x * x * y + x.sin();
/// let adjoints = out.backward();
///
/// assert!((out.value() - (12.0 + 2.0_f64.sin())).abs() < 1e-12);
/// assert!((adjoints.deriv(x) - (12.0 + 2.0_f64.cos())).abs() < 1e-12);
/// assert!((adjoints.deriv(y) - 4.0).abs() < 1e-12);
/// ```
pub struct Tape<T: Numeric = f64> {
    nodes: RefCell<Vec<Node<T>>>,
}

impl<T: Numeric> fmt::Debug for Tape<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Tape")
            .field("len", &self.len())
            .finish()
    }
}

impl<T: Numeric> Default for Tape<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Numeric> Tape<T> {
    /// Creates an empty tape.
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape: Tape<f64> = Tape::new();
    /// assert!(tape.is_empty());
    /// ```
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Tape {
            nodes: RefCell::new(Vec::new()),
        }
    }

    /// Creates an empty tape with pre-allocated capacity for `capacity` nodes.
    ///
    /// Returns `None` if reserving `capacity` nodes fails (for example, if the requested capacity
    /// overflows or the allocator cannot satisfy the request).
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape: Tape<f64> = Tape::try_with_capacity(64).unwrap();
    /// assert!(tape.is_empty());
    /// assert!(Tape::<f64>::try_with_capacity(usize::MAX).is_none());
    /// ```
    #[inline]
    #[must_use]
    pub fn try_with_capacity(capacity: usize) -> Option<Self> {
        let mut nodes = Vec::new();
        nodes.try_reserve_exact(capacity).ok()?;
        Some(Tape {
            nodes: RefCell::new(nodes),
        })
    }

    /// Reserves capacity for at least `additional` more nodes to be recorded without reallocating.
    ///
    /// Returns `None` if reserving fails (for example, on capacity overflow or allocation failure).
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let mut tape: Tape<f64> = Tape::new();
    /// assert!(tape.try_reserve(64).is_some());
    /// assert!(tape.try_reserve(usize::MAX).is_none());
    /// ```
    #[inline]
    #[must_use]
    pub fn try_reserve(&mut self, additional: usize) -> Option<()> {
        self.nodes.get_mut().try_reserve(additional).ok()
    }

    /// Registers one independent variable on the tape.
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape = Tape::new();
    /// let x = tape.var(4.0_f64);
    /// assert_eq!(x.value(), 4.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn var(&self, value: T) -> TapeVar<'_, T> {
        self.push_node(value, Node::Leaf)
    }

    /// Registers a slice of independent variables on the tape.
    ///
    /// ```
    /// use multicalc::{Numeric, Tape};
    ///
    /// let tape = Tape::new();
    /// let vars = tape.vars(&[1.0_f64, 2.0, 3.0]);
    /// let sum_sq = vars[0] * vars[0] + vars[1] * vars[1] + vars[2] * vars[2];
    /// let grad = sum_sq.backward().gradient(&vars);
    /// assert_eq!(grad, vec![2.0, 4.0, 6.0]);
    /// ```
    #[must_use]
    pub fn vars(&self, values: &[T]) -> Vec<TapeVar<'_, T>> {
        let mut vars = Vec::with_capacity(values.len());
        for &value in values {
            vars.push(self.var(value));
        }
        vars
    }

    /// Registers a fixed-size array of independent variables on the tape without allocating a
    /// `Vec` for the handles.
    ///
    /// ```
    /// use multicalc::{ScalarFnN, Tape, scalar_fn};
    ///
    /// let function = scalar_fn!(|point: &[f64; 2]| point[0] * point[1] + point[0]);
    /// let tape = Tape::new();
    /// let vars = tape.vars_array(&[2.0_f64, 5.0]);
    /// let out = function.eval(&vars);
    /// let grad = out.backward().gradient_array(&vars);
    /// assert_eq!(grad, [6.0, 2.0]);
    /// ```
    #[inline]
    #[must_use]
    pub fn vars_array<const N: usize>(&self, values: &[T; N]) -> [TapeVar<'_, T>; N] {
        core::array::from_fn(|index| self.var(values[index]))
    }

    /// Number of recorded nodes currently on the tape.
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape = Tape::new();
    /// let x = tape.var(2.0_f64);
    /// let _ = x * x;
    /// assert_eq!(tape.len(), 2);
    /// ```
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.try_borrow().map_or(0, |nodes| nodes.len())
    }

    /// Returns `true` if no nodes have been recorded on the tape.
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape: Tape<f64> = Tape::new();
    /// assert!(tape.is_empty());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears all recorded nodes while keeping the allocated buffer for reuse.
    ///
    /// Because every [`TapeVar`] borrows `&Tape`, the compiler ensures no variables from a
    /// previous pass remain live when `clear` is called.
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let mut tape = Tape::new();
    /// {
    ///     let x = tape.var(3.0_f64);
    ///     let _ = (x * x).backward().deriv(x);
    /// }
    /// tape.clear();
    /// assert!(tape.is_empty());
    /// ```
    #[inline]
    pub fn clear(&mut self) {
        self.nodes.get_mut().clear();
    }

    /// Evaluates `function` at `point` and returns `(value, gradient)` in one forward evaluation
    /// and one reverse sweep, reusing this tape's backing storage.
    ///
    /// ```
    /// use multicalc::{Tape, scalar_fn};
    ///
    /// let function = scalar_fn!(|point: &[f64; 2]| point[0] * point[0] * point[1]);
    /// let mut tape = Tape::new();
    /// let (value, grad) = tape.value_and_gradient(&function, &[3.0_f64, 4.0]);
    /// assert!((value - 36.0).abs() < 1e-12);
    /// assert!((grad[0] - 24.0).abs() < 1e-12);
    /// assert!((grad[1] - 9.0).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn value_and_gradient<F: ScalarFnN<NUM_VARS>, const NUM_VARS: usize>(
        &mut self,
        function: &F,
        point: &[T; NUM_VARS],
    ) -> (T, [T; NUM_VARS]) {
        self.clear();
        let vars = self.vars_array(point);
        let output = function.eval(&vars);
        let adjoints = self.backward_checked(output);
        (output.value(), adjoints.gradient_array(&vars))
    }

    /// Computes the gradient of `function` at `point` in one forward evaluation and one reverse
    /// sweep, reusing this tape's backing storage.
    ///
    /// ```
    /// use multicalc::{Tape, scalar_fn};
    ///
    /// let function = scalar_fn!(|point: &[f64; 2]| point[0] * point[0] * point[1]);
    /// let mut tape = Tape::new();
    /// let grad = tape.gradient(&function, &[3.0_f64, 4.0]);
    /// assert!((grad[0] - 24.0).abs() < 1e-12);
    /// assert!((grad[1] - 9.0).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn gradient<F: ScalarFnN<NUM_VARS>, const NUM_VARS: usize>(
        &mut self,
        function: &F,
        point: &[T; NUM_VARS],
    ) -> [T; NUM_VARS] {
        self.value_and_gradient(function, point).1
    }

    /// Evaluates a slice-based objective `function` at `point` and returns `(value, gradient)` in
    /// one forward evaluation and one reverse sweep, reusing this tape's backing storage.
    ///
    /// Use this for many-input optimization objectives whose input length is determined at runtime.
    /// If `function` mixes variables from another [`Tape`] or returns a variable tracked on a
    /// different tape, every gradient entry is `NaN` so callers can detect the invalid objective.
    ///
    /// ```
    /// use multicalc::{Numeric, Tape};
    ///
    /// let mut tape = Tape::new();
    /// let point = [1.0_f64, 2.0, 3.0, 4.0];
    /// let (value, grad) = tape.value_and_gradient_slice(&point, |vars| {
    ///     vars.iter().copied().fold(Numeric::ZERO, |acc, v| acc + v * v)
    /// });
    /// assert!((value - 30.0).abs() < 1e-12);
    /// assert_eq!(grad, vec![2.0, 4.0, 6.0, 8.0]);
    /// ```
    #[must_use]
    pub fn value_and_gradient_slice<'tape, F>(
        &'tape mut self,
        point: &[T],
        function: F,
    ) -> (T, Vec<T>)
    where
        F: FnOnce(&[TapeVar<'tape, T>]) -> TapeVar<'tape, T>,
    {
        self.clear();
        let tape: &'tape Tape<T> = &*self;
        let vars = tape.vars(point);
        let output = function(&vars);
        let adjoints = tape.backward_checked(output);
        (output.value(), adjoints.gradient(&vars))
    }

    /// Computes the gradient of a slice-based objective `function` at `point` in one forward
    /// evaluation and one reverse sweep, reusing this tape's backing storage.
    ///
    /// If `function` mixes variables from another [`Tape`] or returns a variable tracked on a
    /// different tape, every gradient entry is `NaN`.
    ///
    /// ```
    /// use multicalc::{Numeric, Tape};
    ///
    /// let mut tape = Tape::new();
    /// let point = [1.0_f64, 2.0, 3.0];
    /// let grad = tape.gradient_slice(&point, |vars| {
    ///     vars.iter().copied().fold(Numeric::ZERO, |acc, v| acc + v * v)
    /// });
    /// assert_eq!(grad, vec![2.0, 4.0, 6.0]);
    /// ```
    #[must_use]
    pub fn gradient_slice<'tape, F>(&'tape mut self, point: &[T], function: F) -> Vec<T>
    where
        F: FnOnce(&[TapeVar<'tape, T>]) -> TapeVar<'tape, T>,
    {
        self.value_and_gradient_slice(point, function).1
    }

    #[inline]
    fn push_node(&self, value: T, node: Node<T>) -> TapeVar<'_, T> {
        let Ok(mut nodes) = self.nodes.try_borrow_mut() else {
            return TapeVar::poisoned();
        };
        let index = nodes.len();
        nodes.push(node);
        TapeVar {
            value,
            origin: Origin::Tracked { tape: self, index },
        }
    }

    #[inline]
    fn push_unary(&self, value: T, parent: usize, partial: T) -> TapeVar<'_, T> {
        self.push_node(value, Node::Unary { parent, partial })
    }

    #[inline]
    fn push_binary(
        &self,
        value: T,
        left: usize,
        right: usize,
        partial_left: T,
        partial_right: T,
    ) -> TapeVar<'_, T> {
        self.push_node(
            value,
            Node::Binary {
                left,
                right,
                partial_left,
                partial_right,
            },
        )
    }

    fn backward_checked<'tape>(&'tape self, output: TapeVar<'tape, T>) -> Adjoints<'tape, T> {
        match output.origin {
            Origin::Constant => Adjoints::constant(),
            Origin::Poisoned => Adjoints::poisoned(),
            Origin::Tracked { tape, index } => {
                if core::ptr::eq(self, tape) {
                    self.backward_from(index, T::ONE)
                } else {
                    // Output is tracked on a different tape than the inputs registered here.
                    Adjoints::poisoned()
                }
            }
        }
    }

    fn backward_from(&self, output_index: usize, seed: T) -> Adjoints<'_, T> {
        let Ok(nodes) = self.nodes.try_borrow() else {
            return Adjoints::poisoned();
        };
        if output_index >= nodes.len() {
            return Adjoints::poisoned();
        }

        let length = output_index + 1;
        let mut values = vec![T::ZERO; length];
        let mut active = vec![false; length];
        if let Some(slot) = values.get_mut(output_index) {
            *slot = seed;
        }
        if let Some(flag) = active.get_mut(output_index) {
            *flag = true;
        }

        for index in (0..=output_index).rev() {
            // Skip unreachable nodes so dead branches neither waste work nor compute `0 * inf`.
            // Checking reachability rather than `adjoint == T::ZERO` preserves nonzero tangent
            // payloads when `T` is `Dual`, `HyperDual`, or `Jet` (whose `PartialEq` checks only
            // the primal component).
            if !active.get(index).copied().unwrap_or(false) {
                continue;
            }
            let adjoint = values.get(index).copied().unwrap_or(T::ZERO);
            match nodes.get(index) {
                Some(&Node::Leaf) | None => {}
                Some(&Node::Unary { parent, partial }) => {
                    if let Some(slot) = values.get_mut(parent) {
                        *slot += adjoint * partial;
                    }
                    if let Some(flag) = active.get_mut(parent) {
                        *flag = true;
                    }
                }
                Some(&Node::Binary {
                    left,
                    right,
                    partial_left,
                    partial_right,
                }) => {
                    if let Some(slot) = values.get_mut(left) {
                        *slot += adjoint * partial_left;
                    }
                    if let Some(flag) = active.get_mut(left) {
                        *flag = true;
                    }
                    if let Some(slot) = values.get_mut(right) {
                        *slot += adjoint * partial_right;
                    }
                    if let Some(flag) = active.get_mut(right) {
                        *flag = true;
                    }
                }
            }
        }

        Adjoints {
            state: AdjointState::Tracked { tape: self, values },
        }
    }
}

/// Provenance of a [`TapeVar`]: constant, tracked on one [`Tape`], or poisoned by a cross-tape
/// mismatch.
enum Origin<'tape, T: Numeric> {
    Constant,
    Tracked { tape: &'tape Tape<T>, index: usize },
    Poisoned,
}

impl<T: Numeric> Copy for Origin<'_, T> {}

impl<T: Numeric> Clone for Origin<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// A scalar value tracked on a [`Tape`] for reverse-mode automatic differentiation.
///
/// Operations on `TapeVar` record their local partial derivatives on the tape and return a new
/// `TapeVar` carrying the primal value. Constants created with [`TapeVar::constant`] or
/// [`Numeric::from_f64`] carry no tape reference and fold without allocating nodes.
///
/// **Behavior notes:**
/// - `PartialEq` and `PartialOrd` compare only the primal value, matching [`Dual`](crate::scalar::Dual).
/// - `is_nan`, `is_finite`, and `is_infinite` reflect the primal value only.
/// - Combining two active variables from *different* [`Tape`] instances does not panic; it returns
///   a poisoned `NaN` variable whose [`backward`](Self::backward) pass yields `NaN` derivatives so
///   the mismatch is always detectable through gradient-only APIs as well.
///
/// ```
/// use multicalc::{Numeric, Tape};
///
/// let tape = Tape::new();
/// let x = tape.var(1.5_f64);
/// let out = (x * x).exp();
/// let adjoints = out.backward();
/// assert!((adjoints.deriv(x) - 2.0 * 1.5 * (1.5_f64 * 1.5).exp()).abs() < 1e-11);
/// ```
pub struct TapeVar<'tape, T: Numeric = f64> {
    value: T,
    origin: Origin<'tape, T>,
}

impl<T: Numeric> Copy for TapeVar<'_, T> {}

impl<T: Numeric> Clone for TapeVar<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Numeric> fmt::Debug for TapeVar<'_, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut builder = formatter.debug_struct("TapeVar");
        builder.field("value", &self.value);
        match self.origin {
            Origin::Constant => builder.field("index", &None::<usize>),
            Origin::Tracked { index, .. } => builder.field("index", &Some(index)),
            Origin::Poisoned => builder.field("poisoned", &true),
        }
        .finish()
    }
}

impl<'tape, T: Numeric> TapeVar<'tape, T> {
    /// A constant not attached to any tape, whose derivative is zero.
    ///
    /// ```
    /// use multicalc::TapeVar;
    ///
    /// let value: TapeVar<'_, f64> = TapeVar::constant(5.0);
    /// assert_eq!(value.value(), 5.0);
    /// ```
    #[inline]
    #[must_use]
    pub const fn constant(value: T) -> Self {
        TapeVar {
            value,
            origin: Origin::Constant,
        }
    }

    #[inline]
    const fn poisoned() -> Self {
        TapeVar {
            value: T::NAN,
            origin: Origin::Poisoned,
        }
    }

    #[inline]
    fn is_poisoned(self) -> bool {
        matches!(self.origin, Origin::Poisoned)
    }

    #[inline]
    fn has_tape_conflict(self, other: Self) -> bool {
        match (self.origin, other.origin) {
            (Origin::Poisoned, _) | (_, Origin::Poisoned) => true,
            (
                Origin::Tracked {
                    tape: left_tape, ..
                },
                Origin::Tracked {
                    tape: right_tape, ..
                },
            ) => !core::ptr::eq(left_tape, right_tape),
            _ => false,
        }
    }

    /// Returns the primal scalar value `f(x)`.
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape = Tape::new();
    /// let x = tape.var(3.0_f64);
    /// assert_eq!((x * x).value(), 9.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn value(&self) -> T {
        self.value
    }

    /// Sweeps the tape backward from this variable with unit seed (`1`), returning the partial
    /// derivatives of this variable with respect to every earlier variable on the tape.
    ///
    /// If `self` is a constant (not attached to a tape), all queried derivatives are zero.
    /// If `self` was poisoned by a cross-tape mismatch, all queried derivatives are `NaN`.
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape = Tape::new();
    /// let x = tape.var(2.0_f64);
    /// let y = tape.var(5.0_f64);
    /// let adjoints = (x * y).backward();
    /// assert_eq!(adjoints.deriv(x), 5.0);
    /// assert_eq!(adjoints.deriv(y), 2.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn backward(&self) -> Adjoints<'tape, T> {
        self.backward_with_seed(T::ONE)
    }

    /// Sweeps the tape backward from this variable with an explicit `seed` adjoint, computing the
    /// scaled gradient `seed · ∇self` (useful for vector-Jacobian products).
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape = Tape::new();
    /// let x = tape.var(2.0_f64);
    /// let y = tape.var(5.0_f64);
    /// let adjoints = (x * y).backward_with_seed(3.0);
    /// assert_eq!(adjoints.deriv(x), 15.0);
    /// assert_eq!(adjoints.deriv(y), 6.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn backward_with_seed(&self, seed: T) -> Adjoints<'tape, T> {
        match self.origin {
            Origin::Constant => Adjoints::constant(),
            Origin::Tracked { tape, index } => tape.backward_from(index, seed),
            Origin::Poisoned => Adjoints::poisoned(),
        }
    }
}

#[derive(Clone)]
enum AdjointState<'tape, T: Numeric> {
    Constant,
    Tracked {
        tape: &'tape Tape<T>,
        values: Vec<T>,
    },
    Poisoned,
}

/// Partial derivatives accumulated by a reverse sweep on a [`Tape`].
///
/// Query individual variables with [`Adjoints::deriv`], or collect a full gradient vector with
/// [`Adjoints::gradient`] or [`Adjoints::gradient_array`].
///
/// ```
/// use multicalc::Tape;
///
/// let tape = Tape::new();
/// let vars = tape.vars_array(&[2.0_f64, 3.0]);
/// let out = vars[0] * vars[1] + vars[1] * vars[1];
/// let adjoints = out.backward();
/// assert_eq!(adjoints.gradient_array(&vars), [3.0, 8.0]);
/// ```
#[derive(Clone)]
pub struct Adjoints<'tape, T: Numeric = f64> {
    state: AdjointState<'tape, T>,
}

impl<T: Numeric> fmt::Debug for Adjoints<'_, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut builder = formatter.debug_struct("Adjoints");
        match &self.state {
            AdjointState::Constant => builder.field("len", &0usize),
            AdjointState::Tracked { values, .. } => builder.field("len", &values.len()),
            AdjointState::Poisoned => builder.field("poisoned", &true),
        }
        .finish()
    }
}

impl<'tape, T: Numeric> Adjoints<'tape, T> {
    #[inline]
    fn constant() -> Self {
        Adjoints {
            state: AdjointState::Constant,
        }
    }

    #[inline]
    fn poisoned() -> Self {
        Adjoints {
            state: AdjointState::Poisoned,
        }
    }

    /// Returns the partial derivative `∂output / ∂var`.
    ///
    /// Returns `NaN` if the differentiated output or `var` was poisoned by a cross-tape mismatch.
    /// Returns zero if `var` is a constant, belongs to a different tape from a valid output, or
    /// was recorded after the differentiated output.
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape = Tape::new();
    /// let x = tape.var(2.0_f64);
    /// let unused = tape.var(7.0_f64);
    /// let adjoints = (x * x).backward();
    /// assert_eq!(adjoints.deriv(x), 4.0);
    /// assert_eq!(adjoints.deriv(unused), 0.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn deriv(&self, var: TapeVar<'tape, T>) -> T {
        match (&self.state, var.origin) {
            (AdjointState::Poisoned, _) | (_, Origin::Poisoned) => T::NAN,
            (
                AdjointState::Tracked {
                    tape: self_tape,
                    values,
                },
                Origin::Tracked {
                    tape: var_tape,
                    index,
                },
            ) if core::ptr::eq(*self_tape, var_tape) => {
                values.get(index).copied().unwrap_or(T::ZERO)
            }
            _ => T::ZERO,
        }
    }

    /// Collects the partial derivative for each variable in `vars` into a `Vec`.
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape = Tape::new();
    /// let vars = tape.vars(&[1.0_f64, 2.0, 3.0]);
    /// let out = vars[0] * vars[1] * vars[2];
    /// assert_eq!(out.backward().gradient(&vars), vec![6.0, 3.0, 2.0]);
    /// ```
    #[must_use]
    pub fn gradient(&self, vars: &[TapeVar<'tape, T>]) -> Vec<T> {
        let mut grad = Vec::with_capacity(vars.len());
        for &var in vars {
            grad.push(self.deriv(var));
        }
        grad
    }

    /// Collects the partial derivative for each variable in `vars` into a fixed-size array.
    ///
    /// ```
    /// use multicalc::Tape;
    ///
    /// let tape = Tape::new();
    /// let vars = tape.vars_array(&[1.0_f64, 2.0, 3.0]);
    /// let out = vars[0] * vars[1] * vars[2];
    /// assert_eq!(out.backward().gradient_array(&vars), [6.0, 3.0, 2.0]);
    /// ```
    #[inline]
    #[must_use]
    pub fn gradient_array<const N: usize>(&self, vars: &[TapeVar<'tape, T>; N]) -> [T; N] {
        core::array::from_fn(|index| self.deriv(vars[index]))
    }
}

#[inline]
fn record_unary<'tape, T: Numeric>(
    input: TapeVar<'tape, T>,
    value: T,
    partial: T,
) -> TapeVar<'tape, T> {
    match input.origin {
        Origin::Constant => TapeVar::constant(value),
        Origin::Tracked { tape, index } => tape.push_unary(value, index, partial),
        Origin::Poisoned => TapeVar::poisoned(),
    }
}

#[inline]
fn record_binary<'tape, T: Numeric>(
    lhs: TapeVar<'tape, T>,
    rhs: TapeVar<'tape, T>,
    value: T,
    partial_left: T,
    partial_right: T,
) -> TapeVar<'tape, T> {
    match (lhs.origin, rhs.origin) {
        (Origin::Poisoned, _) | (_, Origin::Poisoned) => TapeVar::poisoned(),
        (Origin::Constant, Origin::Constant) => TapeVar::constant(value),
        (Origin::Tracked { tape, index }, Origin::Constant) => {
            tape.push_unary(value, index, partial_left)
        }
        (Origin::Constant, Origin::Tracked { tape, index }) => {
            tape.push_unary(value, index, partial_right)
        }
        (
            Origin::Tracked {
                tape: left_tape,
                index: left_index,
            },
            Origin::Tracked {
                tape: right_tape,
                index: right_index,
            },
        ) => {
            if core::ptr::eq(left_tape, right_tape) {
                left_tape.push_binary(value, left_index, right_index, partial_left, partial_right)
            } else {
                // Mixing variables from distinct tapes is invalid; poison so both value and
                // gradients surface NaN without panicking.
                TapeVar::poisoned()
            }
        }
    }
}

impl<'tape, T: Numeric> Add for TapeVar<'tape, T> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        record_binary(self, rhs, self.value + rhs.value, T::ONE, T::ONE)
    }
}

impl<'tape, T: Numeric> Sub for TapeVar<'tape, T> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        record_binary(self, rhs, self.value - rhs.value, T::ONE, -T::ONE)
    }
}

impl<'tape, T: Numeric> Mul for TapeVar<'tape, T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        record_binary(self, rhs, self.value * rhs.value, rhs.value, self.value)
    }
}

impl<'tape, T: Numeric> Div for TapeVar<'tape, T> {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        record_binary(
            self,
            rhs,
            self.value / rhs.value,
            T::ONE / rhs.value,
            -self.value / (rhs.value * rhs.value),
        )
    }
}

impl<'tape, T: Numeric> Neg for TapeVar<'tape, T> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        record_unary(self, -self.value, -T::ONE)
    }
}

impl<T: Numeric> AddAssign for TapeVar<'_, T> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<T: Numeric> SubAssign for TapeVar<'_, T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<T: Numeric> MulAssign for TapeVar<'_, T> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<T: Numeric> DivAssign for TapeVar<'_, T> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

// Comparisons inspect only the primal value, matching `Dual`.
impl<T: Numeric> PartialEq for TapeVar<'_, T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<T: Numeric> PartialOrd for TapeVar<'_, T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

impl<'tape, T: Numeric> Numeric for TapeVar<'tape, T> {
    const ZERO: Self = TapeVar::constant(T::ZERO);
    const ONE: Self = TapeVar::constant(T::ONE);
    const TWO: Self = TapeVar::constant(T::TWO);
    const THREE: Self = TapeVar::constant(T::THREE);
    const HALF: Self = TapeVar::constant(T::HALF);
    const TEN: Self = TapeVar::constant(T::TEN);
    const HUNDRED: Self = TapeVar::constant(T::HUNDRED);
    const ONE_HUNDRED_EIGHTY: Self = TapeVar::constant(T::ONE_HUNDRED_EIGHTY);
    const PI: Self = TapeVar::constant(T::PI);
    const TWO_PI: Self = TapeVar::constant(T::TWO_PI);
    const EPSILON: Self = TapeVar::constant(T::EPSILON);
    const EPSILON_X4: Self = TapeVar::constant(T::EPSILON_X4);
    const EPSILON_X30: Self = TapeVar::constant(T::EPSILON_X30);
    const NAN: Self = TapeVar::constant(T::NAN);
    const INFINITY: Self = TapeVar::constant(T::INFINITY);
    const NEG_INFINITY: Self = TapeVar::constant(T::NEG_INFINITY);
    const MAX: Self = TapeVar::constant(T::MAX);
    const MIN_POSITIVE: Self = TapeVar::constant(T::MIN_POSITIVE);

    type Constant = T;

    #[inline]
    fn from_f64(value: f64) -> Self {
        TapeVar::constant(T::from_f64(value))
    }

    #[inline]
    fn from_u64(value: u64) -> Self {
        TapeVar::constant(T::from_u64(value))
    }

    #[inline]
    fn from_usize(value: usize) -> Self {
        TapeVar::constant(T::from_usize(value))
    }

    /// Derivative of `|x|` is its sign; the subgradient at zero is taken as `+1`.
    #[inline]
    fn abs(self) -> Self {
        let partial = if self.value < T::ZERO {
            -T::ONE
        } else {
            T::ONE
        };
        record_unary(self, self.value.abs(), partial)
    }

    /// At `value == 0` the derivative is unbounded (`1/(2·0)`) and becomes `inf`/`NaN`.
    #[inline]
    fn sqrt(self) -> Self {
        let root = self.value.sqrt();
        record_unary(self, root, T::ONE / (T::TWO * root))
    }

    /// At `value == 0` the derivative is unbounded (`1/(3·0)`) and becomes `inf`/`NaN`.
    #[inline]
    fn cbrt(self) -> Self {
        let root = self.value.cbrt();
        record_unary(self, root, T::ONE / (T::THREE * root * root))
    }

    #[inline]
    fn sin(self) -> Self {
        record_unary(self, self.value.sin(), self.value.cos())
    }

    #[inline]
    fn cos(self) -> Self {
        record_unary(self, self.value.cos(), -(self.value.sin()))
    }

    #[inline]
    fn tan(self) -> Self {
        let tan_val = self.value.tan();
        record_unary(self, tan_val, T::ONE + tan_val * tan_val)
    }

    #[inline]
    fn exp(self) -> Self {
        let exp_val = self.value.exp();
        record_unary(self, exp_val, exp_val)
    }

    #[inline]
    fn expm1(self) -> Self {
        record_unary(self, self.value.expm1(), self.value.exp())
    }

    /// Defined for `value > 0`; at `0` the value is `-inf` and the derivative unbounded.
    #[inline]
    fn log(self) -> Self {
        record_unary(self, self.value.log(), T::ONE / self.value)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        record_unary(self, self.value.ln_1p(), T::ONE / (self.value + T::ONE))
    }

    #[inline]
    fn log2(self) -> Self {
        record_unary(
            self,
            self.value.log2(),
            T::ONE / (self.value * T::TWO.log()),
        )
    }

    #[inline]
    fn log10(self) -> Self {
        record_unary(
            self,
            self.value.log10(),
            T::ONE / (self.value * T::TEN.log()),
        )
    }

    /// Four-quadrant arctangent. With `y = self` and `x = other`, `∂/∂y = x/(x²+y²)` and
    /// `∂/∂x = −y/(x²+y²)`.
    #[inline]
    fn atan2(self, other: Self) -> Self {
        let denom = self.value * self.value + other.value * other.value;
        record_binary(
            self,
            other,
            self.value.atan2(other.value),
            other.value / denom,
            -self.value / denom,
        )
    }

    /// Magnitude of `self` with the sign of `sign`. The derivative follows `self`, flipping
    /// sign when `self` and `sign` disagree; the sign argument carries no derivative.
    #[inline]
    fn copysign(self, sign: Self) -> Self {
        if self.has_tape_conflict(sign) {
            return TapeVar::poisoned();
        }
        let same = (self.value < T::ZERO) == (sign.value < T::ZERO);
        record_unary(
            self,
            self.value.copysign(sign.value),
            if same { T::ONE } else { -T::ONE },
        )
    }

    #[inline]
    fn floor(self) -> Self {
        if self.is_poisoned() {
            return TapeVar::poisoned();
        }
        TapeVar::constant(self.value.floor())
    }

    #[inline]
    fn ceil(self) -> Self {
        if self.is_poisoned() {
            return TapeVar::poisoned();
        }
        TapeVar::constant(self.value.ceil())
    }

    #[inline]
    fn round(self) -> Self {
        if self.is_poisoned() {
            return TapeVar::poisoned();
        }
        TapeVar::constant(self.value.round())
    }

    #[inline]
    fn trunc(self) -> Self {
        if self.is_poisoned() {
            return TapeVar::poisoned();
        }
        TapeVar::constant(self.value.trunc())
    }

    #[inline]
    fn clamp(self, min: Self::Constant, max: Self::Constant) -> Self {
        if self.is_poisoned() {
            return TapeVar::poisoned();
        }
        if self.value < min {
            TapeVar::constant(min)
        } else if max < self.value {
            TapeVar::constant(max)
        } else {
            self
        }
    }

    #[inline]
    fn signum(self) -> Self {
        if self.is_poisoned() {
            return TapeVar::poisoned();
        }
        if self.value < T::ZERO {
            -Self::ONE
        } else if self.value > T::ZERO {
            Self::ONE
        } else {
            Self::ZERO
        }
    }

    #[inline]
    fn max(self, other: Self) -> Self {
        if self.has_tape_conflict(other) {
            return TapeVar::poisoned();
        }
        if self > other { self } else { other }
    }

    #[inline]
    fn min(self, other: Self) -> Self {
        if self.has_tape_conflict(other) {
            return TapeVar::poisoned();
        }
        if self < other { self } else { other }
    }

    #[inline]
    fn atan(self) -> Self {
        record_unary(
            self,
            self.value.atan(),
            T::ONE / (T::ONE + self.value * self.value),
        )
    }

    #[inline]
    fn asin(self) -> Self {
        record_unary(
            self,
            self.value.asin(),
            T::ONE / (T::ONE - self.value * self.value).sqrt(),
        )
    }

    #[inline]
    fn acos(self) -> Self {
        record_unary(
            self,
            self.value.acos(),
            -T::ONE / (T::ONE - self.value * self.value).sqrt(),
        )
    }

    #[inline]
    fn sinh(self) -> Self {
        record_unary(self, self.value.sinh(), self.value.cosh())
    }

    #[inline]
    fn cosh(self) -> Self {
        record_unary(self, self.value.cosh(), self.value.sinh())
    }

    #[inline]
    fn tanh(self) -> Self {
        let tanh_val = self.value.tanh();
        // Compute sech^2(x) = (2 / (1 + e^(-2|x|)))^2 * e^(-2|x|) so moderate-to-large |x|
        // neither cancels against a saturated tanh(x) == +-1 (e.g. 10.0_f32) nor overflows cosh^2.
        let exp_neg_two = (-(T::TWO * self.value.abs())).exp();
        let two_over = T::TWO / (T::ONE + exp_neg_two);
        let sech_sq = two_over * two_over * exp_neg_two;
        record_unary(self, tanh_val, sech_sq)
    }

    #[inline]
    fn hypot(self, other: Self) -> Self {
        if self.has_tape_conflict(other) {
            return TapeVar::poisoned();
        }
        let hypotenuse = self.value.hypot(other.value);
        if hypotenuse == T::ZERO {
            TapeVar::constant(T::ZERO)
        } else {
            record_binary(
                self,
                other,
                hypotenuse,
                self.value / hypotenuse,
                other.value / hypotenuse,
            )
        }
    }

    #[inline]
    fn powf(self, n: Self) -> Self {
        let value = self.value.powf(n.value);
        let partial_base = || {
            if n.value == T::ZERO {
                T::ZERO
            } else {
                n.value * self.value.powf(n.value - T::ONE)
            }
        };
        let partial_exp = || {
            // For base == 0 and positive exponent, 0^q is identically 0 in a neighborhood of n,
            // so ∂(0^n)/∂n = 0 rather than 0 * ln(0) = NaN.
            if self.value == T::ZERO && n.value > T::ZERO {
                T::ZERO
            } else {
                value * self.value.log()
            }
        };
        match (self.origin, n.origin) {
            (Origin::Poisoned, _) | (_, Origin::Poisoned) => TapeVar::poisoned(),
            (Origin::Constant, Origin::Constant) => TapeVar::constant(value),
            (Origin::Tracked { tape, index }, Origin::Constant) => {
                tape.push_unary(value, index, partial_base())
            }
            (Origin::Constant, Origin::Tracked { tape, index }) => {
                tape.push_unary(value, index, partial_exp())
            }
            (
                Origin::Tracked {
                    tape: left_tape,
                    index: left_index,
                },
                Origin::Tracked {
                    tape: right_tape,
                    index: right_index,
                },
            ) => {
                if core::ptr::eq(left_tape, right_tape) {
                    left_tape.push_binary(
                        value,
                        left_index,
                        right_index,
                        partial_base(),
                        partial_exp(),
                    )
                } else {
                    TapeVar::poisoned()
                }
            }
        }
    }

    #[inline]
    fn safe_div(self, other: Self) -> Self {
        if self.has_tape_conflict(other) {
            return TapeVar::poisoned();
        }
        if other == Self::ZERO {
            if self.is_nan() {
                return Self::NAN;
            } else if self < Self::ZERO {
                return Self::NEG_INFINITY;
            } else if Self::ZERO < self {
                return Self::INFINITY;
            } else {
                return Self::NAN;
            }
        }
        self / other
    }

    #[inline]
    fn is_nan(self) -> bool {
        self.value.is_nan()
    }

    #[inline]
    fn is_finite(self) -> bool {
        self.value.is_finite()
    }

    #[inline]
    fn is_infinite(self) -> bool {
        self.value.is_infinite()
    }
}
