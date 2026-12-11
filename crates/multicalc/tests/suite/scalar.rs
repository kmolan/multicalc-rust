// Tests for the scalar number system: Dual, HyperDual, Jet, and the function abstraction.

mod numeric_methods {
    use multicalc::scalar::Numeric;
    use multicalc_testkit::tol::{Tol, assert_scalar_close};
    use proptest::prelude::*;

    const TOL: f64 = 1e-12;

    #[test]
    fn f64_value_goldens() {
        // atan2 across quadrants and the axes, vs std.
        for &(y, x) in &[
            (-2.0_f64, 3.0),
            (1.0, -1.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (-1.0, 0.0),
        ] {
            assert!((Numeric::atan2(y, x) - y.atan2(x)).abs() < TOL);
        }
        assert_eq!(Numeric::copysign(3.0_f64, -1.0), -3.0);
        assert_eq!(Numeric::copysign(-3.0_f64, 1.0), 3.0);
        assert_eq!(Numeric::floor(2.7_f64), 2.0);
        assert_eq!(Numeric::floor(-2.1_f64), -3.0);
        assert_eq!(Numeric::ceil(2.7_f64), 3.0);
        assert_eq!(Numeric::ceil(-2.1_f64), -2.0);
        assert_eq!(Numeric::trunc(2.7_f64), 2.0);
        assert_eq!(Numeric::trunc(-2.1_f64), -2.0);
        assert!((Numeric::asin(0.5_f64) - 0.5_f64.asin()).abs() < TOL);
        assert!((Numeric::acos(0.5_f64) - 0.5_f64.acos()).abs() < TOL);
        assert!((Numeric::atan(0.7_f64) - 0.7_f64.atan()).abs() < TOL);
        assert!((Numeric::sinh(1.1_f64) - 1.1_f64.sinh()).abs() < TOL);
        assert!((Numeric::cosh(1.1_f64) - 1.1_f64.cosh()).abs() < TOL);
        assert!((Numeric::tanh(1.1_f64) - 1.1_f64.tanh()).abs() < TOL);
        assert!((Numeric::hypot(3.0_f64, 4.0) - 5.0).abs() < TOL);
        assert!((Numeric::powf(2.0_f64, 3.5) - 2.0_f64.powf(3.5)).abs() < TOL);
        assert!((Numeric::exp(3.0_f64) - 3.0_f64.exp()).abs() < TOL);
        assert!((Numeric::expm1(0.03_f64) - f64::exp_m1(0.03)).abs() < TOL);
        assert!((Numeric::log(7.0_f64) - 7.0_f64.ln()).abs() < TOL);
        assert!((Numeric::ln_1p(0.05_f64) - 0.05_f64.ln_1p()).abs() < TOL);
        assert!((Numeric::log2(7.0_f64) - 7.0_f64.log2()).abs() < TOL);
        assert!((Numeric::log10(7.0_f64) - 7.0_f64.log10()).abs() < TOL);
        assert_eq!(Numeric::mul_add(2.0_f64, 3.0, 1.0), 7.0);
        assert_eq!(Numeric::sqrt(4.0_f64), 2.0);
        assert_eq!(Numeric::cbrt(8.0_f64), 2.0);
        assert_eq!(Numeric::recip(4.0_f64), 0.25);
        assert_eq!(Numeric::signum(-3.0_f64), -1.0);
        assert!(Numeric::signum(f64::NAN).is_nan());
        assert_eq!(Numeric::max(2.0_f64, 5.0), 5.0);
        assert_eq!(Numeric::min(2.0_f64, 5.0), 2.0);
        // max/min return the non-NaN operand, matching the primitive f64 methods.
        assert_eq!(Numeric::max(f64::NAN, 5.0), 5.0);
        assert_eq!(Numeric::min(5.0, f64::NAN), 5.0);
    }

    #[test]
    fn hypot_no_overflow() {
        // naive sqrt(a²+b²) would overflow; the scaled form must stay finite and correct.
        let big = 1e200_f64;
        let hypotenuse = Numeric::hypot(big, big);
        assert!(hypotenuse.is_finite());
        assert!((hypotenuse - big * 2.0_f64.sqrt()).abs() / hypotenuse < 1e-12);
    }

    #[test]
    fn f32_identities() {
        // f32 checked via identities, not value goldens.
        let x = 0.6_f32;
        assert!(
            (Numeric::cosh(x) * Numeric::cosh(x) - Numeric::sinh(x) * Numeric::sinh(x) - 1.0).abs()
                < 1e-4
        ); // cosh² − sinh² = 1
        assert!((Numeric::tanh(x) - Numeric::sinh(x) / Numeric::cosh(x)).abs() < 1e-5);
        assert!((Numeric::powf(3.0_f32, 2.0) - 9.0).abs() < 1e-3);
        // cos(atan2(y, x))·hypot(y, x) = x
        let opposite = 0.7_f32;
        let adjacent = 1.3_f32;
        assert!(
            (Numeric::atan2(opposite, adjacent).cos() * Numeric::hypot(opposite, adjacent)
                - adjacent)
                .abs()
                < 1e-4
        );
    }

    #[test]
    fn edge_cases() {
        // atan2 at the origin matches float atan2; no panic.
        assert_eq!(Numeric::atan2(0.0_f64, 0.0), 0.0_f64.atan2(0.0));
        // asin/acos outside [-1, 1] yield NaN rather than panicking.
        assert!(Numeric::asin(2.0_f64).is_nan());
        assert!(Numeric::acos(-2.0_f64).is_nan());
        // degenerate hypot and zero-exponent powf.
        assert_eq!(Numeric::hypot(0.0_f64, 0.0), 0.0);
        assert_eq!(Numeric::powf(5.0_f64, 0.0), 1.0);
        // copysign carries a signed zero.
        assert!(Numeric::copysign(0.0_f64, -1.0).is_sign_negative());
        // floor on an exact integer and a negative.
        assert_eq!(Numeric::floor(-3.0_f64), -3.0);
        assert_eq!(Numeric::floor(-2.1_f64), -3.0);
        // ceil on an exact integer and a negative.
        assert_eq!(Numeric::ceil(-3.0_f64), -3.0);
        assert_eq!(Numeric::ceil(-2.1_f64), -2.0);
        // trunc on an exact integer and a negative.
        assert_eq!(Numeric::trunc(-3.0_f64), -3.0);
        assert_eq!(Numeric::trunc(-2.1_f64), -2.0);
        // -pi wraps to pi
        assert_eq!((-f64::PI).wrap_to_pi(), f64::PI);
        // pi wraps to -pi
        assert_eq!(f64::PI.wrap_to_pi(), -f64::PI);
        // 2π wraps to 0
        assert_eq!(f64::TWO_PI.wrap_to_pi(), 0.0);
    }

    fn check_wrap_to_pi(x: f64) {
        let y = x.wrap_to_pi();
        assert!((-f64::PI..=f64::PI).contains(&y));
    }

    fn check_deg_rad_roundtrip(x: f64) {
        // to_degrees and to_radians are inverse functions of each other.

        let tol = Tol {
            abs: 1e-12,
            rel: 1e-8,
        };
        assert_scalar_close(x.to_degrees().to_radians(), x, tol);
        assert_scalar_close(x.to_radians().to_degrees(), x, tol);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn wrap_to_pi(x in (-5_000_f64)..5_000_f64) {
            check_wrap_to_pi(x);
        }

        #[test]
        fn deg_rad_roundtrip(x in prop::num::f64::NORMAL) {
            check_deg_rad_roundtrip(x);
        }
    }
}

mod primal {
    use multicalc::scalar::Primal;
    use multicalc::{Dual, HyperDual, Jet};

    #[test]
    fn projects_floats_and_autodiff_primals() {
        assert_eq!(2.0_f64.to_f64(), 2.0);
        assert_eq!(2.0_f32.to_f64(), 2.0);

        assert_eq!(Dual::new(2.0, 99.0).to_f64(), 2.0);
        assert_eq!(HyperDual::new(2.0, 1.0, 1.0, 1.0).to_f64(), 2.0);
        assert_eq!(Jet::<f64, 2>::variable(2.0).to_f64(), 2.0);

        let nested = Dual::new(
            HyperDual::new(2.0, 1.0, 1.0, 1.0),
            HyperDual::new(99.0, 3.0, 3.0, 3.0),
        );
        assert_eq!(nested.to_f64(), 2.0);
        assert_eq!(nested.to_f32(), 2.0);
    }
}

mod dual {
    use multicalc::scalar::Dual;
    use multicalc::scalar::Numeric;

    // Dual results are exact to rounding, so the tolerances are tight.
    const TOL: f64 = 1e-12;
    const TOL_F32: f32 = 1e-5;

    #[test]
    fn powi_carries_the_power_rule() {
        // f(x) = x^3, f'(x) = 3x^2; at x = 2 -> 8 and 12
        let cubed = Dual::variable(2.0_f64).powi(3);
        assert!(f64::abs(cubed.value - 8.0) < TOL);
        assert!(f64::abs(cubed.deriv - 12.0) < TOL);
    }

    #[test]
    fn a_sum_of_terms_differentiates_termwise() {
        // f(x) = 3x^2 + 2x, f'(x) = 6x + 2; at x = 2 -> 16 and 14
        let x = Dual::variable(2.0_f64);
        let sum = Dual::constant(3.0) * x * x + Dual::constant(2.0) * x;
        assert!(f64::abs(sum.value - 16.0) < TOL);
        assert!(f64::abs(sum.deriv - 14.0) < TOL);
    }

    #[test]
    fn a_negative_power_differentiates_correctly() {
        // f(x) = x^-2, f'(x) = -2 x^-3; at x = 2 -> 0.25 and -0.25
        let inverse_square = Dual::variable(2.0_f64).powi(-2);
        assert!(f64::abs(inverse_square.value - 0.25) < TOL);
        assert!(f64::abs(inverse_square.deriv - (-0.25)) < TOL);
    }

    #[test]
    fn sqrt_value_and_derivative() {
        // f(x) = sqrt(x), f'(x) = 1/(2 sqrt(x)); at x = 4 -> 2 and 0.25
        let root = Dual::variable(4.0_f64).sqrt();
        assert!(f64::abs(root.value - 2.0) < TOL);
        assert!(f64::abs(root.deriv - 0.25) < TOL);
    }

    #[test]
    fn cbrt_value_and_derivative() {
        // f(x) = cbrt(x), f'(x) = 1/(3 x^(2/3)); at x = 27 -> 3 and 1/27
        let root = Dual::variable(27.0_f64).cbrt();
        assert!(f64::abs(root.value - 3.0) < TOL);
        assert!(f64::abs(root.deriv - 1.0 / 27.0) < TOL);
    }

    #[test]
    fn sin_cos_and_tan_derivatives() {
        let x = 0.7_f64;
        let sine = Dual::variable(x).sin();
        assert!(f64::abs(sine.value - f64::sin(x)) < TOL);
        assert!(f64::abs(sine.deriv - f64::cos(x)) < TOL);

        let cosine = Dual::variable(x).cos();
        assert!(f64::abs(cosine.value - f64::cos(x)) < TOL);
        assert!(f64::abs(cosine.deriv - (-f64::sin(x))) < TOL);

        let tangent = Dual::variable(x).tan();
        assert!(f64::abs(tangent.value - f64::tan(x)) < TOL);
        assert!(f64::abs(tangent.deriv - (1.0 + f64::tan(x) * f64::tan(x))) < TOL);
    }

    #[test]
    fn exp_and_ln_derivatives() {
        let x = 1.3_f64;
        let exponential = Dual::variable(x).exp();
        assert!(f64::abs(exponential.value - f64::exp(x)) < TOL);
        assert!(f64::abs(exponential.deriv - f64::exp(x)) < TOL);

        let x = 0.03_f64;
        let em1 = Dual::variable(x).expm1();
        assert!(f64::abs(em1.value - f64::exp_m1(x)) < TOL);
        assert!(f64::abs(em1.deriv - f64::exp(x)) < TOL);

        // f(x) = ln(x), f'(x) = 1/x; at x = 2 -> ln 2 and 0.5
        let logarithm = Dual::variable(2.0_f64).log();
        assert!(f64::abs(logarithm.value - f64::ln(2.0)) < TOL);
        assert!(f64::abs(logarithm.deriv - 0.5) < TOL);

        // f(x) = ln(1 + x), f'(x) = 1/(1 + x); at x = -0.2 -> ln 0.8 and 1.25
        let logarithm = Dual::variable(-0.2_f64).ln_1p();
        assert!(f64::abs(logarithm.value - f64::ln(0.8)) < TOL);
        assert!(f64::abs(logarithm.deriv - 1.25) < TOL);

        // f(x) = log10(x), f'(x) = 1/(ln(10) * x); at x = 7 -> log10 7 and 1/(7 * ln(10))
        let log10 = Dual::variable(7.0).log10();
        assert!(f64::abs(log10.value - f64::log10(7.0)) < TOL);
        assert!(f64::abs(log10.deriv - (7.0 * 10.0_f64.ln()).recip()) < TOL);

        // f(x) = log2(x), f'(x) = 1/(ln(2) * x); at x = 7 -> log2 7 and 1/(7 * ln(2))
        let log2 = Dual::variable(7.0).log2();
        assert!(f64::abs(log2.value - f64::log2(7.0)) < TOL);
        assert!(f64::abs(log2.deriv - (7.0 * 2.0_f64.ln()).recip()) < TOL);
    }

    #[test]
    fn test_infinite_value_finite_derivative() {
        // In the limit x -> INFINITY, ln(x) -> INFINITY while d/dx (ln x) -> 0.
        let x = f64::INFINITY;
        let y = Dual::variable(x).log();
        assert!(y.is_infinite());
        assert!(y.deriv.is_finite());
    }

    #[test]
    fn the_chain_rule_holds_through_exp_of_sin() {
        // f(x) = exp(sin(x)), f'(x) = cos(x) exp(sin(x))
        let x = 0.6_f64;
        let chained = Dual::variable(x).sin().exp();
        assert!(f64::abs(chained.value - f64::exp(f64::sin(x))) < TOL);
        assert!(f64::abs(chained.deriv - f64::cos(x) * f64::exp(f64::sin(x))) < TOL);
    }

    #[test]
    fn a_rational_function_uses_the_quotient_rule() {
        // f(x) = x / (1 + x^2), f'(x) = (1 - x^2) / (1 + x^2)^2
        let x = 1.5_f64;
        let variable = Dual::variable(x);
        let rational = variable / (Dual::constant(1.0) + variable * variable);
        let denominator = (1.0 + x * x) * (1.0 + x * x);
        assert!(f64::abs(rational.value - x / (1.0 + x * x)) < TOL);
        assert!(f64::abs(rational.deriv - (1.0 - x * x) / denominator) < TOL);
    }

    #[test]
    fn a_product_uses_the_product_rule() {
        // f(x) = sin(x) cos(x), f'(x) = cos^2(x) - sin^2(x)
        let x = 0.9_f64;
        let variable = Dual::variable(x);
        let product = variable.sin() * variable.cos();
        assert!(f64::abs(product.value - f64::sin(x) * f64::cos(x)) < TOL);
        let expected = f64::cos(x) * f64::cos(x) - f64::sin(x) * f64::sin(x);
        assert!(f64::abs(product.deriv - expected) < TOL);
    }

    #[test]
    fn abs_differentiates_to_the_sign() {
        // derivative of |x| is +1 for x > 0 and -1 for x < 0
        let positive = Dual::variable(2.0_f64).abs();
        assert!(f64::abs(positive.value - 2.0) < TOL);
        assert!(f64::abs(positive.deriv - 1.0) < TOL);

        let negative = Dual::variable(-2.0_f64).abs();
        assert!(f64::abs(negative.value - 2.0) < TOL);
        assert!(f64::abs(negative.deriv - (-1.0)) < TOL);
    }

    #[test]
    fn max_and_min_carry_the_selected_branch_derivative() {
        // max/min pick a branch by value and carry that branch's derivative.
        let variable = Dual::variable(3.0_f64); // value 3, deriv 1
        let constant = Dual::constant(5.0_f64); // value 5, deriv 0
        let higher = variable.max(constant);
        assert!(f64::abs(higher.value - 5.0) < TOL && f64::abs(higher.deriv) < TOL);
        let lower = variable.min(constant);
        assert!(f64::abs(lower.value - 3.0) < TOL && f64::abs(lower.deriv - 1.0) < TOL);
    }

    #[test]
    fn generic_over_numeric() {
        // The same function runs with a plain float or with a Dual.
        fn poly<T: Numeric>(value: T) -> T {
            value.powi(3) + T::from_f64(2.0) * value
        }

        let x = 1.7_f64;
        let plain = poly(x);
        let dual = poly(Dual::variable(x));
        assert!(f64::abs(dual.value - plain) < TOL);
        // f'(x) = 3x^2 + 2
        assert!(f64::abs(dual.deriv - (3.0 * x * x + 2.0)) < TOL);
    }

    #[test]
    fn seeding_one_variable_gives_its_partial_derivative() {
        // f(x, y) = x^2 * y + sin(x)
        fn function<T: Numeric>(point: &[T; 2]) -> T {
            point[0] * point[0] * point[1] + point[0].sin()
        }

        let x = 1.0_f64;
        let y = 2.0_f64;

        // seed x: df/dx = 2xy + cos(x)
        let partial_x = function(&[Dual::variable(x), Dual::constant(y)]).deriv;
        assert!(f64::abs(partial_x - (2.0 * x * y + f64::cos(x))) < TOL);

        // seed y: df/dy = x^2
        let partial_y = function(&[Dual::constant(x), Dual::variable(y)]).deriv;
        assert!(f64::abs(partial_y - x * x) < TOL);
    }

    #[test]
    fn generic_over_f32() {
        // Dual is generic over the scalar; here it carries f32.
        let cubed = Dual::variable(2.0_f32).powi(3);
        assert!(f32::abs(cubed.value - 8.0) < TOL_F32);
        assert!(f32::abs(cubed.deriv - 12.0) < TOL_F32);
    }

    #[test]
    fn the_zeroth_power_has_no_derivative() {
        // x^0 = 1, derivative 0
        let zeroth_power = Dual::variable(3.0_f64).powi(0);
        assert!(f64::abs(zeroth_power.value - 1.0) < TOL);
        assert!(f64::abs(zeroth_power.deriv) < TOL);
    }

    #[test]
    fn a_constant_has_zero_derivative() {
        // a constant carries no derivative through any operation
        let constant = Dual::constant(1.3_f64);
        let combined = constant.exp() * constant.sin() + constant.powi(2);
        assert!(f64::abs(combined.deriv) < TOL);
    }

    #[test]
    fn sqrt_at_zero_has_an_infinite_derivative() {
        // the derivative of sqrt at 0 is unbounded, while the value stays finite
        let root = Dual::variable(0.0_f64).sqrt();
        assert!(f64::abs(root.value) < TOL);
        assert!(root.deriv.is_infinite());
        // is_finite reflects the value only, so it still reports finite here
        assert!(root.is_finite());
    }

    #[test]
    fn ln_at_zero_blows_up() {
        // ln(0) = -inf with an unbounded derivative
        let logarithm = Dual::variable(0.0_f64).log();
        assert!(logarithm.value.is_infinite() && logarithm.value < 0.0);
        assert!(logarithm.deriv.is_infinite() && logarithm.deriv > 0.0);
    }

    #[test]
    fn atan2_derivative_in_its_first_argument() {
        // f(y) = atan2(y, x), x constant: f'(y) = x/(x²+y²)
        let y = 1.0_f64;
        let x = 2.0_f64;
        let angle = Dual::variable(y).atan2(Dual::constant(x));
        assert!(f64::abs(angle.value - y.atan2(x)) < TOL);
        assert!(f64::abs(angle.deriv - x / (x * x + y * y)) < TOL);
    }

    #[test]
    fn inverse_trig_derivatives() {
        let x = 0.3_f64;
        let arcsine = Dual::variable(x).asin();
        assert!(f64::abs(arcsine.value - x.asin()) < TOL);
        assert!(f64::abs(arcsine.deriv - 1.0 / (1.0 - x * x).sqrt()) < TOL); // asin' = 1/√(1−x²)
        let arccosine = Dual::variable(x).acos();
        assert!(f64::abs(arccosine.deriv + 1.0 / (1.0 - x * x).sqrt()) < TOL); // acos' = −asin'
        let arctangent = Dual::variable(x).atan();
        assert!(f64::abs(arctangent.deriv - 1.0 / (1.0 + x * x)) < TOL); // atan' = 1/(1+x²)
    }

    #[test]
    fn hyperbolic_derivatives() {
        let x = 0.8_f64;
        let sinh = Dual::variable(x).sinh();
        assert!(f64::abs(sinh.deriv - x.cosh()) < TOL); // sinh' = cosh
        let cosh = Dual::variable(x).cosh();
        assert!(f64::abs(cosh.deriv - x.sinh()) < TOL); // cosh' = sinh
        let tanh = Dual::variable(x).tanh();
        assert!(f64::abs(tanh.deriv - (1.0 - x.tanh() * x.tanh())) < 1e-10); // tanh' = 1−tanh²
    }

    #[test]
    fn powf_recip_and_hypot_derivatives() {
        let x = 2.0_f64;
        let power = Dual::variable(x).powf(Dual::constant(3.5)); // d/dx x^3.5 = 3.5 x^2.5
        assert!(f64::abs(power.deriv - 3.5 * x.powf(2.5)) < 1e-10);
        let reciprocal = Dual::variable(x).recip(); // d/dx 1/x = −1/x²
        assert!(f64::abs(reciprocal.deriv + 0.25) < TOL);
        // hypot(x, 4) with x variable: d/dx = x/hypot
        let hypotenuse = Dual::variable(3.0_f64).hypot(Dual::constant(4.0));
        assert!(f64::abs(hypotenuse.value - 5.0) < TOL);
        assert!(f64::abs(hypotenuse.deriv - 3.0 / 5.0) < TOL);
    }

    #[test]
    fn floor_has_zero_derivative() {
        let floored = Dual::variable(2.7_f64).floor();
        assert!(f64::abs(floored.value - 2.0) < TOL);
        assert!(f64::abs(floored.deriv) < TOL);
    }

    #[test]
    fn ceil_has_zero_derivative() {
        let ceiled = Dual::variable(2.7_f64).ceil();
        assert!(f64::abs(ceiled.value - 3.0) < TOL);
        assert!(f64::abs(ceiled.deriv) < TOL);
    }

    #[test]
    fn trunc_has_zero_derivative() {
        let truncated = Dual::variable(2.7_f64).trunc();
        assert!(f64::abs(truncated.value - 2.0) < TOL);
        assert!(f64::abs(truncated.deriv) < TOL);
    }

    #[test]
    fn clamp_derivative() {
        let min: f64 = 0.0;
        let max: f64 = 1.0;

        // Values above max are replaced with max and zero derivative
        let clamped = Dual::variable(2.7_f64).clamp(min, max);
        assert_eq!(clamped.value, max);
        assert_eq!(clamped.deriv, 0.0);

        // Values below min are replaced with min and zero derivative
        let clamped = Dual::variable(-2.7_f64).clamp(min, max);
        assert_eq!(clamped.value, min);
        assert_eq!(clamped.deriv, 0.0);

        // Values in range are unchanged.
        let x = Dual::variable(0.5_f64);
        let clamped = x.clamp(min, max);
        assert_eq!(x, clamped);
    }

    #[test]
    fn copysign_carries_the_sign_into_the_derivative() {
        let same = Dual::variable(3.0_f64).copysign(Dual::constant(1.0));
        assert!(f64::abs(same.value - 3.0) < TOL && f64::abs(same.deriv - 1.0) < TOL);
        let flip = Dual::variable(3.0_f64).copysign(Dual::constant(-1.0));
        assert!(f64::abs(flip.value + 3.0) < TOL && f64::abs(flip.deriv + 1.0) < TOL);
    }

    #[test]
    fn atan2_derivatives_match_the_closed_form_across_the_plane() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        // d/dy atan2(y, x) = x/(x²+y²); d/dx atan2(y, x) = −y/(x²+y²). Sweep both, all
        // quadrants and near the axes, comparing AD to the closed form.
        let mut rng = StdRng::seed_from_u64(0xA7A2);
        for _ in 0..1000 {
            let y: f64 = rng.gen_range(-5.0..5.0);
            let x: f64 = rng.gen_range(-5.0..5.0);
            let denominator = x * x + y * y;
            if denominator < 1e-6 {
                continue; // origin is the documented singularity
            }
            // seed y (x constant): expect x/denominator
            let seeded_y = Dual::variable(y).atan2(Dual::constant(x));
            assert!(f64::abs(seeded_y.value - y.atan2(x)) < TOL);
            assert!(f64::abs(seeded_y.deriv - x / denominator) < 1e-9);
            // seed x (y constant): expect −y/denominator
            let seeded_x = Dual::constant(y).atan2(Dual::variable(x));
            assert!(f64::abs(seeded_x.deriv + y / denominator) < 1e-9);
        }
    }
}

mod hyper_dual {
    use multicalc::scalar::HyperDual;
    use multicalc::scalar::Numeric;

    // Hyper-dual results are exact to rounding, so the tolerances are tight.
    const TOL: f64 = 1e-12;
    const TOL_F32: f32 = 1e-3;

    #[test]
    fn a_cubic_carries_both_derivative_directions() {
        // f(x) = x^3 -> f'(x) = 3x^2, f''(x) = 6x; at x = 3: 27, 27, 18
        let cubed = HyperDual::variable(3.0_f64).powi(3);
        assert!(f64::abs(cubed.real - 27.0) < TOL);
        assert!(f64::abs(cubed.eps1 - 27.0) < TOL);
        assert!(f64::abs(cubed.eps2 - 27.0) < TOL);
        assert!(f64::abs(cubed.eps1eps2 - 18.0) < TOL);
    }

    #[test]
    fn powi_second_derivative() {
        // f(x) = x^4 -> f'(x) = 4x^3, f''(x) = 12x^2; at x = 2: 16, 32, 48
        let quartic = HyperDual::variable(2.0_f64).powi(4);
        assert!(f64::abs(quartic.real - 16.0) < TOL);
        assert!(f64::abs(quartic.eps1 - 32.0) < TOL);
        assert!(f64::abs(quartic.eps1eps2 - 48.0) < TOL);
    }

    #[test]
    fn sqrt_second_derivative() {
        // f(x) = sqrt(x) -> f' = 1/(2 * sqrt(x)), f'' = -1/(4 * x^3/2)
        let x = 3.7_f64;
        let root_x = f64::sqrt(x);
        let sqrt = HyperDual::variable(x).sqrt();
        assert!(f64::abs(sqrt.real - root_x) < TOL);
        assert!(f64::abs(sqrt.eps1 - 0.5 / root_x) < TOL);
        assert!(f64::abs(sqrt.eps1eps2 - (-0.25 / (x * root_x))) < TOL);
    }

    #[test]
    fn cbrt_second_derivative() {
        // f(x) = cbrt(x) -> f' = 1/(3 * x^2/3), f'' = -2/(9 * x^5/3)
        let x = 3.7_f64;
        let root_x = f64::cbrt(x);
        let cbrt = HyperDual::variable(x).cbrt();
        assert!(f64::abs(cbrt.real - root_x) < TOL);
        assert!(f64::abs(cbrt.eps1 - 1.0 / (3.0 * root_x * root_x)) < TOL);
        assert!(f64::abs(cbrt.eps1eps2 - (-2.0 * root_x / (9.0 * x * x))) < TOL);
    }

    #[test]
    fn sin_second_derivative() {
        // f(x) = sin(x) -> f' = cos(x), f'' = -sin(x)
        let x = 0.7_f64;
        let sine = HyperDual::variable(x).sin();
        assert!(f64::abs(sine.real - f64::sin(x)) < TOL);
        assert!(f64::abs(sine.eps1 - f64::cos(x)) < TOL);
        assert!(f64::abs(sine.eps1eps2 - (-f64::sin(x))) < TOL);
    }

    #[test]
    fn log_second_derivative() {
        // f(x) = ln(x) -> f' = 1/x, f'' = -1/x^2
        let x = 7.0;
        let logarithm = HyperDual::variable(x).log();
        assert!(f64::abs(logarithm.real - f64::ln(x)) < TOL);
        assert!(f64::abs(logarithm.eps1 - x.recip()) < TOL);
        assert!(f64::abs(logarithm.eps1eps2 - (-1.0 / (x * x))) < TOL);

        // f(x) = log2(x) -> f' = 1/(ln2 * x), f'' = -1/(ln2 * x^2)
        let ln2 = 2.0_f64.ln();
        let log2 = HyperDual::variable(x).log2();
        assert!(f64::abs(log2.real - f64::log2(x)) < TOL);
        assert!(f64::abs(log2.eps1 - x.recip() / ln2) < TOL);
        assert!(f64::abs(log2.eps1eps2 - (-1.0 / (ln2 * x * x))) < TOL);

        // f(x) = log10(x) -> f' = 1/(ln10 * x), f'' = -1/(ln10 * x^2)
        let ln10 = 10.0_f64.ln();
        let log10 = HyperDual::variable(x).log10();
        assert!(f64::abs(log10.real - f64::log10(x)) < TOL);
        assert!(f64::abs(log10.eps1 - x.recip() / ln10) < TOL);
        assert!(f64::abs(log10.eps1eps2 - (-1.0 / (ln10 * x * x))) < TOL);

        // f(x) = ln(1 + x) -> f' = 1/(1 + x), f'' = -1/(1 + x)^2
        let x = 0.03;
        let xp1 = x + 1.0;
        let logarithm_1p = HyperDual::variable(x).ln_1p();
        assert!(f64::abs(logarithm_1p.real - f64::ln_1p(x)) < TOL);
        assert!(f64::abs(logarithm_1p.eps1 - xp1.recip()) < TOL);
        assert!(f64::abs(logarithm_1p.eps1eps2 - (-1.0 / (xp1 * xp1))) < TOL);
    }

    #[test]
    fn test_infinite_value_finite_derivative() {
        // In the limit x -> INFINITY, ln(x) -> INFINITY while d/dx (ln x) -> 0.
        let x = f64::INFINITY;
        let y = HyperDual::variable(x).log();
        assert!(y.is_infinite());
        assert!(y.eps1.is_finite());
        assert!(y.eps1eps2.is_finite());
    }

    #[test]
    fn exp_is_its_own_second_derivative() {
        // f(x) = exp(x) is its own derivative to all orders
        let x = 1.3_f64;
        let exponential = HyperDual::variable(x).exp();
        assert!(f64::abs(exponential.real - f64::exp(x)) < TOL);
        assert!(f64::abs(exponential.eps1 - f64::exp(x)) < TOL);
        assert!(f64::abs(exponential.eps1eps2 - f64::exp(x)) < TOL);

        // f(x) = exp(x) - 1 derivatives match those of exp(x)
        let x = 0.03_f64;
        let exponential = HyperDual::variable(x).expm1();
        assert!(f64::abs(exponential.real - f64::exp_m1(x)) < TOL);
        assert!(f64::abs(exponential.eps1 - f64::exp(x)) < TOL);
        assert!(f64::abs(exponential.eps1eps2 - f64::exp(x)) < TOL);
    }

    #[test]
    fn reciprocal_second_derivative() {
        // f(x) = 1/x -> f' = -1/x^2, f'' = 2/x^3; at x = 2: 0.5, -0.25, 0.25
        let reciprocal = HyperDual::constant(1.0_f64) / HyperDual::variable(2.0_f64);
        assert!(f64::abs(reciprocal.real - 0.5) < TOL);
        assert!(f64::abs(reciprocal.eps1 - (-0.25)) < TOL);
        assert!(f64::abs(reciprocal.eps1eps2 - 0.25) < TOL);
    }

    #[test]
    fn floor_has_zero_derivative() {
        let floored = HyperDual::variable(2.7_f64).floor();
        assert!(f64::abs(floored.real - 2.0) < TOL);
        assert!(f64::abs(floored.eps1) < TOL);
        assert!(f64::abs(floored.eps1eps2) < TOL);
    }

    #[test]
    fn ceil_has_zero_derivative() {
        let ceiled = HyperDual::variable(2.7_f64).ceil();
        assert!(f64::abs(ceiled.real - 3.0) < TOL);
        assert!(f64::abs(ceiled.eps1) < TOL);
        assert!(f64::abs(ceiled.eps1eps2) < TOL);
    }

    #[test]
    fn trunc_has_zero_derivative() {
        let truncated = HyperDual::variable(2.7_f64).trunc();
        assert!(f64::abs(truncated.real - 2.0) < TOL);
        assert!(f64::abs(truncated.eps1) < TOL);
        assert!(f64::abs(truncated.eps1eps2) < TOL);
    }

    #[test]
    fn clamp_derivative() {
        let min: f64 = 0.0;
        let max: f64 = 1.0;

        // Values above max are replaced with max and zero derivative
        let clamped = HyperDual::variable(2.7_f64).clamp(min, max);
        assert_eq!(clamped.real, max);
        assert_eq!(clamped.eps1, 0.0);
        assert_eq!(clamped.eps1eps2, 0.0);

        // Values below min are replaced with min and zero derivative
        let clamped = HyperDual::variable(-2.7_f64).clamp(min, max);
        assert_eq!(clamped.real, min);
        assert_eq!(clamped.eps1, 0.0);
        assert_eq!(clamped.eps1eps2, 0.0);

        // Values in range are unchanged.
        let x = HyperDual::variable(0.5_f64);
        let clamped = x.clamp(min, max);
        assert_eq!(x, clamped);
    }

    #[test]
    fn seeding_two_directions_gives_the_full_hessian() {
        // f(x, y) = x^2 * y + sin(x)
        // grad  = [2xy + cos x, x^2]
        // H     = [[2y - sin x, 2x], [2x, 0]]
        fn function<T: Numeric>(point: &[T; 2]) -> T {
            point[0] * point[0] * point[1] + point[0].sin()
        }

        let x = 1.0_f64;
        let y = 2.0_f64;

        // diagonal Hxx and the x-gradient: seed x on both directions, y constant
        let seeded_x = function(&[HyperDual::variable(x), HyperDual::constant(y)]);
        assert!(f64::abs(seeded_x.eps1 - (2.0 * x * y + f64::cos(x))) < TOL); // df/dx
        assert!(f64::abs(seeded_x.eps1eps2 - (2.0 * y - f64::sin(x))) < TOL); // d2f/dx2

        // diagonal Hyy and the y-gradient: seed y on both directions, x constant
        let seeded_y = function(&[HyperDual::constant(x), HyperDual::variable(y)]);
        assert!(f64::abs(seeded_y.eps1 - x * x) < TOL); // df/dy
        assert!(f64::abs(seeded_y.eps1eps2) < TOL); // d2f/dy2 = 0

        // mixed Hxy: seed x on direction 1, y on direction 2
        let mixed = function(&[
            HyperDual::new(x, 1.0, 0.0, 0.0),
            HyperDual::new(y, 0.0, 1.0, 0.0),
        ]);
        assert!(f64::abs(mixed.eps1eps2 - 2.0 * x) < TOL);

        // symmetry: swapping the directions gives the same mixed partial
        let mixed_swapped = function(&[
            HyperDual::new(x, 0.0, 1.0, 0.0),
            HyperDual::new(y, 1.0, 0.0, 0.0),
        ]);
        assert!(f64::abs(mixed.eps1eps2 - mixed_swapped.eps1eps2) < TOL);
    }

    #[test]
    fn generic_over_numeric() {
        // The same function runs with a plain float or with a HyperDual.
        fn polynomial<T: Numeric>(value: T) -> T {
            value.powi(3) + T::from_f64(2.0) * value
        }

        let x = 1.7_f64;
        let plain = polynomial(x);
        let hyper_dual = polynomial(HyperDual::variable(x));
        assert!(f64::abs(hyper_dual.real - plain) < TOL);
        assert!(f64::abs(hyper_dual.eps1 - (3.0 * x * x + 2.0)) < TOL); // f'
        assert!(f64::abs(hyper_dual.eps1eps2 - 6.0 * x) < TOL); // f''
    }

    #[test]
    fn generic_over_f32() {
        // HyperDual is generic over the scalar; here it carries f32.
        let quartic = HyperDual::variable(2.0_f32).powi(4);
        assert!(f32::abs(quartic.real - 16.0) < TOL_F32);
        assert!(f32::abs(quartic.eps1 - 32.0) < TOL_F32);
        assert!(f32::abs(quartic.eps1eps2 - 48.0) < TOL_F32);
    }

    #[test]
    fn the_zeroth_power_has_no_derivatives() {
        // x^0 = 1 with all derivatives 0
        let zeroth_power = HyperDual::variable(3.0_f64).powi(0);
        assert!(f64::abs(zeroth_power.real - 1.0) < TOL);
        assert!(f64::abs(zeroth_power.eps1) < TOL);
        assert!(f64::abs(zeroth_power.eps1eps2) < TOL);
    }

    #[test]
    fn a_constant_has_zero_derivatives() {
        // a constant carries no derivative through any operation
        let constant = HyperDual::constant(1.3_f64);
        let combined = constant.exp() * constant.sin() + constant.powi(2);
        assert!(f64::abs(combined.eps1) < TOL);
        assert!(f64::abs(combined.eps2) < TOL);
        assert!(f64::abs(combined.eps1eps2) < TOL);
    }

    #[test]
    fn sqrt_at_zero_blows_up() {
        // the derivative of sqrt at 0 is unbounded, while the value stays finite
        let root = HyperDual::variable(0.0_f64).sqrt();
        assert!(f64::abs(root.real) < TOL);
        assert!(root.eps1.is_infinite());
        // is_finite reflects the real part only
        assert!(root.is_finite());
    }

    #[test]
    fn ln_at_zero_blows_up() {
        // ln(0) = -inf with an unbounded first derivative
        let logarithm = HyperDual::variable(0.0_f64).log();
        assert!(logarithm.real.is_infinite() && logarithm.real < 0.0);
        assert!(logarithm.eps1.is_infinite() && logarithm.eps1 > 0.0);
    }

    #[test]
    fn atan2_second_derivative() {
        // f(y) = atan2(y, x), x constant: f' = x/(x²+y²), f'' = −2xy/(x²+y²)²
        let y = 1.0_f64;
        let x = 2.0_f64;
        let angle = HyperDual::variable(y).atan2(HyperDual::constant(x));
        let denominator = x * x + y * y;
        assert!(f64::abs(angle.real - y.atan2(x)) < TOL);
        assert!(f64::abs(angle.eps1 - x / denominator) < TOL);
        assert!(f64::abs(angle.eps1eps2 - (-2.0 * x * y) / (denominator * denominator)) < TOL);
    }

    #[test]
    fn atan2_mixed_partial_derivative() {
        // ∂²/∂y∂x atan2(y, x) = (y²−x²)/(x²+y²)²; seed y on dir 1, x on dir 2.
        let y = 1.0_f64;
        let x = 2.0_f64;
        let angle = HyperDual::new(y, 1.0, 0.0, 0.0).atan2(HyperDual::new(x, 0.0, 1.0, 0.0));
        let denominator = x * x + y * y;
        assert!(f64::abs(angle.eps1eps2 - (y * y - x * x) / (denominator * denominator)) < TOL);
    }
}

mod jet {
    use multicalc::scalar::Jet;
    use multicalc::scalar::{Dual, Numeric};

    const TOL: f64 = 1e-9;
    const TOL_F32: f32 = 1e-3;

    #[test]
    fn every_derivative_of_exp_is_exp() {
        // every derivative of exp(x) is exp(x)
        let x = 0.4_f64;
        let exponential = Jet::<f64, 6>::variable(x).exp();
        for order in 0..6 {
            assert!(f64::abs(exponential.derivative(order) - f64::exp(x)) < TOL);
        }

        // every non-trivial derivative of exp(x) - 1 is exp(x)
        let exponential = Jet::<f64, 6>::variable(x).expm1();
        assert!(f64::abs(exponential.derivative(0) - f64::exp_m1(x)) < TOL);
        for order in 1..6 {
            assert!(f64::abs(exponential.derivative(order) - f64::exp(x)) < TOL);
        }
    }

    #[test]
    fn a_quartic_terminates_after_four_derivatives() {
        // f(x) = x^4: f'=4x^3, f''=12x^2, f'''=24x, f''''=24, f'''''=0
        let x = 2.0_f64;
        let quartic = Jet::<f64, 6>::variable(x).powi(4);
        assert!(f64::abs(quartic.value() - 16.0) < TOL);
        assert!(f64::abs(quartic.derivative(1) - 32.0) < TOL);
        assert!(f64::abs(quartic.derivative(2) - 48.0) < TOL);
        assert!(f64::abs(quartic.derivative(3) - 48.0) < TOL);
        assert!(f64::abs(quartic.derivative(4) - 24.0) < TOL);
        assert!(f64::abs(quartic.derivative(5)) < TOL);
    }

    #[test]
    fn sin_derivatives_cycle_through_four_terms() {
        // derivatives of sin cycle: sin, cos, -sin, -cos, sin
        let x = 0.6_f64;
        let sine = Jet::<f64, 5>::variable(x).sin();
        assert!(f64::abs(sine.derivative(0) - f64::sin(x)) < TOL);
        assert!(f64::abs(sine.derivative(1) - f64::cos(x)) < TOL);
        assert!(f64::abs(sine.derivative(2) - (-f64::sin(x))) < TOL);
        assert!(f64::abs(sine.derivative(3) - (-f64::cos(x))) < TOL);
        assert!(f64::abs(sine.derivative(4) - f64::sin(x)) < TOL);
    }

    #[test]
    fn reciprocal_derivatives_follow_the_factorial_rule() {
        // f(x) = 1/(1+x): f^(k) = (-1)^k k! / (1+x)^(k+1)
        let x = 0.3_f64;
        let denominator = Jet::<f64, 5>::constant(1.0) + Jet::variable(x);
        let reciprocal = Jet::<f64, 5>::constant(1.0) / denominator;
        let mut sign = 1.0;
        let mut factorial = 1.0;
        for order in 0..5 {
            if order >= 1 {
                factorial *= order as f64;
            }
            let expected = sign * factorial / (1.0 + x).powi(order as i32 + 1);
            assert!(f64::abs(reciprocal.derivative(order) - expected) < TOL);
            sign = -sign;
        }
    }

    #[test]
    fn sqrt_derivatives_to_third_order() {
        // f(x) = sqrt(x): f'=1/(2√x), f''=-1/(4 x^{3/2}), f'''=3/(8 x^{5/2})
        let x = 1.7_f64;
        let root = Jet::<f64, 4>::variable(x).sqrt();
        assert!(f64::abs(root.derivative(0) - f64::sqrt(x)) < TOL);
        assert!(f64::abs(root.derivative(1) - 1.0 / (2.0 * f64::sqrt(x))) < TOL);
        assert!(f64::abs(root.derivative(2) - (-1.0 / (4.0 * x * f64::sqrt(x)))) < TOL);
        assert!(f64::abs(root.derivative(3) - 3.0 / (8.0 * x * x * f64::sqrt(x))) < TOL);
    }

    #[test]
    fn cbrt_derivatives_to_third_order() {
        // f(x) = cbrt(x): f'=1/(3 * x^{2/3}), f''=-2/(9 x^{5/3}), f'''=10/(27 x^{8/3})
        let x = 1.7_f64;
        let root_x = f64::cbrt(x);
        let cbrt = Jet::<f64, 4>::variable(x).cbrt();
        assert!(f64::abs(cbrt.derivative(0) - root_x) < TOL);
        assert!(f64::abs(cbrt.derivative(1) - 1.0 / (3.0 * root_x * root_x)) < TOL);
        assert!(f64::abs(cbrt.derivative(2) - (-2.0 * root_x / (9.0 * x * x))) < TOL);
        assert!(f64::abs(cbrt.derivative(3) - 10.0 * root_x / (27.0 * x * x * x)) < TOL);
    }

    #[test]
    fn ln_derivatives_to_third_order() {
        // f(x) = ln(x): f'=1/x, f''=-1/x^2, f'''=2/x^3
        let x = 2.0_f64;
        let logarithm = Jet::<f64, 4>::variable(x).log();
        assert!(f64::abs(logarithm.derivative(0) - f64::ln(x)) < TOL);
        assert!(f64::abs(logarithm.derivative(1) - 1.0 / x) < TOL);
        assert!(f64::abs(logarithm.derivative(2) - (-1.0 / (x * x))) < TOL);
        assert!(f64::abs(logarithm.derivative(3) - 2.0 / (x * x * x)) < TOL);

        // f(x) = log2(x): f'=1/(ln2 * x), f''=-1/(ln2 * x^2), f'''=2/(ln2 * x^3)
        let ln2 = 2.0_f64.ln();
        let logarithm = Jet::<f64, 4>::variable(x).log2();
        assert!(f64::abs(logarithm.derivative(0) - f64::log2(x)) < TOL);
        assert!(f64::abs(logarithm.derivative(1) - x.recip() / ln2) < TOL);
        assert!(f64::abs(logarithm.derivative(2) - (-1.0 / (ln2 * x * x))) < TOL);
        assert!(f64::abs(logarithm.derivative(3) - 2.0 / (ln2 * x * x * x)) < TOL);

        // f(x) = log10(x): f'=1/(ln10 * x), f''=-1/(ln10 * x^2), f'''=2/(ln10 * x^3)
        let ln10 = 10.0_f64.ln();
        let logarithm = Jet::<f64, 4>::variable(x).log10();
        assert!(f64::abs(logarithm.derivative(0) - f64::log10(x)) < TOL);
        assert!(f64::abs(logarithm.derivative(1) - x.recip() / ln10) < TOL);
        assert!(f64::abs(logarithm.derivative(2) - (-1.0 / (ln10 * x * x))) < TOL);
        assert!(f64::abs(logarithm.derivative(3) - 2.0 / (ln10 * x * x * x)) < TOL);

        // f(x) = ln(1 + x): f'=1/(1 + x), f''=-1/(1 + x)^2, f'''=2/(1 + x)^3
        let x = 0.123_f64;
        let xp1 = x + 1.0;
        let logarithm = Jet::<f64, 4>::variable(x).ln_1p();
        assert!(f64::abs(logarithm.derivative(0) - f64::ln_1p(x)) < TOL);
        assert!(f64::abs(logarithm.derivative(1) - 1.0 / xp1) < TOL);
        assert!(f64::abs(logarithm.derivative(2) - (-1.0 / (xp1 * xp1))) < TOL);
        assert!(f64::abs(logarithm.derivative(3) - 2.0 / (xp1 * xp1 * xp1)) < TOL);
    }

    #[test]
    fn test_infinite_value_finite_derivative() {
        // In the limit x -> INFINITY, ln(x) -> INFINITY while d/dx (ln x) -> 0.
        let x = f64::INFINITY;
        let y = Jet::<f64, 4>::variable(x).log();
        assert!(y.is_infinite());
        assert!(y.derivative(1).is_finite());
        assert!(y.derivative(2).is_finite());
        assert!(y.derivative(3).is_finite());
    }

    #[test]
    fn tan_derivatives_to_second_order() {
        // f(x) = tan(x): f' = 1+tan^2, f'' = 2 tan (1+tan^2)
        let x = 0.5_f64;
        let tangent = f64::tan(x);
        let jet = Jet::<f64, 3>::variable(x).tan();
        assert!(f64::abs(jet.derivative(0) - tangent) < TOL);
        assert!(f64::abs(jet.derivative(1) - (1.0 + tangent * tangent)) < TOL);
        assert!(f64::abs(jet.derivative(2) - 2.0 * tangent * (1.0 + tangent * tangent)) < TOL);
    }

    #[test]
    fn matches_dual_at_first_order() {
        // Jet<T,2> carries the same first derivative as Dual.
        fn function<T: Numeric>(value: T) -> T {
            value.sin() * value.exp() + value.powi(3)
        }
        let x = 0.8_f64;
        let jet = function(Jet::<f64, 2>::variable(x));
        let dual = function(Dual::<f64>::variable(x));
        assert!(f64::abs(jet.value() - dual.value) < TOL);
        assert!(f64::abs(jet.coeffs[1] - dual.deriv) < TOL);
    }

    #[test]
    fn generic_over_numeric() {
        // The same function runs with a plain float or with a Jet.
        fn polynomial<T: Numeric>(value: T) -> T {
            value.powi(3) + T::from_f64(2.0) * value
        }
        let x = 1.5_f64;
        let plain = polynomial(x);
        let jet = polynomial(Jet::<f64, 4>::variable(x));
        assert!(f64::abs(jet.value() - plain) < TOL);
        assert!(f64::abs(jet.derivative(1) - (3.0 * x * x + 2.0)) < TOL); // f'
        assert!(f64::abs(jet.derivative(2) - 6.0 * x) < TOL); // f''
        assert!(f64::abs(jet.derivative(3) - 6.0) < TOL); // f'''
    }

    #[test]
    fn generic_over_f32() {
        // Jet is generic over the scalar; here it carries f32.
        let cubed = Jet::<f32, 4>::variable(2.0).powi(3);
        assert!(f32::abs(cubed.derivative(0) - 8.0) < TOL_F32);
        assert!(f32::abs(cubed.derivative(1) - 12.0) < TOL_F32);
        assert!(f32::abs(cubed.derivative(2) - 12.0) < TOL_F32);
        assert!(f32::abs(cubed.derivative(3) - 6.0) < TOL_F32);
    }

    #[test]
    fn a_single_coefficient_behaves_like_a_bare_scalar() {
        // N = 1 carries only the value and behaves like the bare scalar.
        let product = Jet::<f64, 1>::constant(2.0) * Jet::<f64, 1>::constant(3.0);
        assert!(f64::abs(product.value() - 6.0) < TOL);
        assert!(f64::abs(Jet::<f64, 1>::constant(1.0).exp().value() - f64::exp(1.0)) < TOL);
    }

    #[test]
    fn a_constant_has_zero_higher_coefficients() {
        let constant = Jet::<f64, 4>::constant(2.0);
        for coefficient in &constant.coeffs[1..] {
            assert!(f64::abs(*coefficient) < TOL);
        }
    }

    #[test]
    fn floor_has_zero_derivative() {
        let floored = Jet::<f64, 4>::variable(2.7_f64).floor();
        assert!(f64::abs(floored.derivative(0) - 2.0) < TOL);
        assert!(f64::abs(floored.derivative(1)) < TOL);
        assert!(f64::abs(floored.derivative(2)) < TOL);
        assert!(f64::abs(floored.derivative(3)) < TOL);
    }

    #[test]
    fn ceil_has_zero_derivative() {
        let ceiled = Jet::<f64, 4>::variable(2.7_f64).ceil();
        assert!(f64::abs(ceiled.derivative(0) - 3.0) < TOL);
        assert!(f64::abs(ceiled.derivative(1)) < TOL);
        assert!(f64::abs(ceiled.derivative(2)) < TOL);
        assert!(f64::abs(ceiled.derivative(3)) < TOL);
    }

    #[test]
    fn trunc_has_zero_derivative() {
        let truncated = Jet::<f64, 4>::variable(2.7_f64).trunc();
        assert!(f64::abs(truncated.derivative(0) - 2.0) < TOL);
        assert!(f64::abs(truncated.derivative(1)) < TOL);
        assert!(f64::abs(truncated.derivative(2)) < TOL);
        assert!(f64::abs(truncated.derivative(3)) < TOL);
    }

    #[test]
    fn clamp_derivative() {
        let min: f64 = 0.0;
        let max: f64 = 1.0;

        // Values above max are replaced with max and zero derivative
        let clamped = Jet::<f64, 4>::variable(2.7_f64).clamp(min, max);
        assert_eq!(clamped.derivative(0), max);
        for i in 1..4 {
            assert_eq!(clamped.derivative(i), 0.0);
        }

        // Values below min are replaced with min and zero derivative
        let clamped = Jet::<f64, 4>::variable(-2.7_f64).clamp(min, max);
        assert_eq!(clamped.derivative(0), min);
        for i in 1..4 {
            assert_eq!(clamped.derivative(i), 0.0);
        }

        // Values in range are unchanged.
        let x = Jet::<f64, 4>::variable(0.5_f64);
        let clamped = x.clamp(min, max);
        assert_eq!(x, clamped);
    }

    #[test]
    fn sqrt_at_zero_blows_up() {
        // the derivative of sqrt at 0 is unbounded, while the value stays finite
        let root = Jet::<f64, 3>::variable(0.0).sqrt();
        assert!(f64::abs(root.value()) < TOL);
        assert!(root.coeffs[1].is_infinite());
        // is_finite reflects the value only
        assert!(root.is_finite());
    }

    #[test]
    fn atan2_derivatives_to_third_order() {
        // atan2(y, 1) = atan(y): f'=1/(1+y²), f''=−2y/(1+y²)², f'''=(6y²−2)/(1+y²)³
        let y = 0.5_f64;
        let jet = Jet::<f64, 4>::variable(y).atan2(Jet::constant(1.0));
        let denominator = 1.0 + y * y;
        assert!(f64::abs(jet.derivative(0) - y.atan()) < TOL);
        assert!(f64::abs(jet.derivative(1) - 1.0 / denominator) < TOL);
        assert!(f64::abs(jet.derivative(2) - (-2.0 * y) / (denominator * denominator)) < TOL);
        assert!(
            f64::abs(
                jet.derivative(3) - (6.0 * y * y - 2.0) / (denominator * denominator * denominator)
            ) < TOL
        );
    }

    #[test]
    fn atan2_matches_dual_at_first_order() {
        let y = 1.3_f64;
        let x = 0.7_f64;
        let jet = Jet::<f64, 2>::variable(y).atan2(Jet::constant(x));
        let dual = Dual::variable(y).atan2(Dual::constant(x));
        assert!(f64::abs(jet.value() - dual.value) < TOL);
        assert!(f64::abs(jet.coeffs[1] - dual.deriv) < TOL);
    }

    #[test]
    #[should_panic(expected = "coefficient index 4 out of bounds for Jet of order 3")]
    fn coefficient_out_of_bounds_panics() {
        let jet = Jet::<f64, 4>::constant(1.0);
        let _ = jet.coefficient(4);
    }

    #[test]
    #[should_panic(expected = "derivative index 4 out of bounds for Jet of order 3")]
    fn derivative_out_of_bounds_panics() {
        let jet = Jet::<f64, 4>::constant(1.0);
        let _ = jet.derivative(4);
    }
}

mod function {
    use multicalc::scalar::{Dual, HyperDual, Jet, Numeric};
    use multicalc::scalar::{ScalarFn, ScalarFnN, VectorFn, constant};
    use multicalc::{scalar_fn, scalar_fn_vec};

    // f(x) = 4x^3 - 3x^2, hand-written over the scalar.
    struct Cubic;
    impl ScalarFn for Cubic {
        fn eval<S: Numeric>(&self, x: S) -> S {
            S::from_f64(4.0) * x * x * x - S::from_f64(3.0) * x * x
        }
    }

    #[test]
    fn one_function_drives_every_backend() {
        let cubic = Cubic;
        // plain f64 (finite-difference path): 4*8 - 3*4 = 20
        assert!(f64::abs(cubic.eval(2.0_f64) - 20.0) < 1e-12);
        // Dual: f'(x) = 12x^2 - 6x = 36 at x = 2
        assert!(f64::abs(cubic.eval(Dual::variable(2.0_f64)).deriv - 36.0) < 1e-12);
        // HyperDual: f''(x) = 24x - 6 = 42 at x = 2
        assert!(f64::abs(cubic.eval(HyperDual::variable(2.0_f64)).eps1eps2 - 42.0) < 1e-12);
        // Jet: f'''(x) = 24
        assert!(f64::abs(cubic.eval(Jet::<f64, 4>::variable(2.0_f64)).derivative(3) - 24.0) < 1e-9);
    }

    // g(x, y, z) = y*sin(x) + 2*x*e^z, hand-written over the scalar.
    struct Mixed;
    impl ScalarFnN<3> for Mixed {
        fn eval<S: Numeric>(&self, point: &[S; 3]) -> S {
            point[1] * point[0].sin() + S::from_f64(2.0) * point[0] * point[2].exp()
        }
    }

    #[test]
    fn multivariable_partial_via_seeding() {
        let mixed = Mixed;
        let point = [1.0_f64, 2.0, 0.5];
        let expected = 2.0 * f64::sin(1.0) + 2.0 * f64::exp(0.5);
        assert!(f64::abs(mixed.eval(&point) - expected) < 1e-12);

        // partial dg/dx via Dual seeding of index 0:
        // dg/dx = y*cos(x) + 2*e^z = 2*cos(1) + 2*e^0.5
        let seeded = [
            Dual::variable(1.0_f64),
            Dual::constant(2.0),
            Dual::constant(0.5),
        ];
        let expected_dx = 2.0 * f64::cos(1.0) + 2.0 * f64::exp(0.5);
        assert!(f64::abs(mixed.eval(&seeded).deriv - expected_dx) < 1e-12);
    }

    #[test]
    fn macro_single_var() {
        // f(x) = 4x^3 - 3x^2, authored via the macro.
        let cubic = scalar_fn!(|x| constant(4.0) * x * x * x - constant(3.0) * x * x);
        assert!(f64::abs(cubic.eval(2.0_f64) - 20.0) < 1e-12);
        assert!(f64::abs(cubic.eval(Dual::variable(2.0_f64)).deriv - 36.0) < 1e-12);
        assert!(f64::abs(cubic.eval(HyperDual::variable(2.0_f64)).eps1eps2 - 42.0) < 1e-12);
        assert!(f64::abs(cubic.eval(Jet::<f64, 4>::variable(2.0_f64)).derivative(3) - 24.0) < 1e-9);
    }

    #[test]
    fn macro_single_var_typed_param() {
        let scaled_sine = scalar_fn!(|x: f64| constant(2.0) * x.sin());
        assert!(f64::abs(scaled_sine.eval(0.5_f64) - 2.0 * f64::sin(0.5)) < 1e-12);
    }

    #[test]
    fn macro_multivariable() {
        let mixed = scalar_fn!(|point: &[f64; 3]| point[1] * point[0].sin()
            + constant(2.0) * point[0] * point[2].exp());
        let point = [1.0_f64, 2.0, 0.5];
        let expected = 2.0 * f64::sin(1.0) + 2.0 * f64::exp(0.5);
        assert!(f64::abs(mixed.eval(&point) - expected) < 1e-12);
    }

    #[test]
    fn macro_vector_valued() {
        // f(x, y) = [x*y, sin(y)]
        let function = scalar_fn_vec!(|point: &[f64; 2]| [point[0] * point[1], point[1].sin()]);
        let outputs = function.eval(&[3.0_f64, 0.5]);
        assert!(f64::abs(outputs[0] - 1.5) < 1e-12);
        assert!(f64::abs(outputs[1] - f64::sin(0.5)) < 1e-12);

        // a Jacobian column via Dual: d/dx [x*y, sin(y)] = [y, 0] at (3, 0.5)
        let seeded = [Dual::variable(3.0_f64), Dual::constant(0.5)];
        let column = function.eval(&seeded);
        assert!(f64::abs(column[0].deriv - 0.5) < 1e-12);
        assert!(f64::abs(column[1].deriv) < 1e-12);
    }
}

#[cfg(feature = "alloc")]
mod reverse {
    use core::cell::Cell;

    use multicalc::numerical_derivative::{
        AutoDiffMulti, DerivatorMultiVariable, FiniteDifferenceMulti, Jacobian, gradient,
        value_and_gradient,
    };
    use multicalc::scalar::{Dual, Numeric, Primal, ScalarFnN, Tape, TapeVar, VectorFn, constant};
    use multicalc::{scalar_fn, scalar_fn_vec};
    use multicalc_testkit::problems::RosenbrockObjective;
    use proptest::prelude::*;

    const TOL: f64 = 1e-12;

    #[test]
    fn reverse_gradient_matches_forward_mode_and_finite_differences() {
        let function = scalar_fn!(|point: &[f64; 3]| point[1] * point[0].sin()
            + point[0] * point[1].cos()
            + point[0] * point[1] * point[2].exp());
        let point = [1.0_f64, 2.0, 0.5];

        let (value, reverse_grad) = value_and_gradient(&function, &point);
        assert!((value - function.eval(&point)).abs() < TOL);
        assert_eq!(gradient(&function, &point), reverse_grad);

        let forward = AutoDiffMulti::default();
        let finite_diff = FiniteDifferenceMulti::default();
        for (index, &rev_deriv) in reverse_grad.iter().enumerate() {
            let expected_forward = forward
                .first_partial_derivative(&function, index, &point)
                .unwrap();
            let expected_fd = finite_diff
                .first_partial_derivative(&function, index, &point)
                .unwrap();
            assert!((rev_deriv - expected_forward).abs() < TOL);
            assert!((rev_deriv - expected_fd).abs() < 1e-5);
        }

        // Tape and TapeVar direct usage + Primal projection
        let tape = Tape::new();
        let vars = tape.vars_array(&point);
        let out = function.eval(&vars);
        assert!((out.to_f64() - value).abs() < TOL);
        let adjoints = out.backward();
        for index in 0..3 {
            assert!((adjoints.deriv(vars[index]) - reverse_grad[index]).abs() < TOL);
        }
        let _: TapeVar<'_, f64> = vars[0];
    }

    macro_rules! check_unary_op {
        ($x:expr, |$v:ident| $body:expr, $tol:expr) => {{
            let dual_out = {
                let $v = Dual::variable($x);
                $body
            };
            let tape = Tape::new();
            let var = tape.var($x);
            let rev_out = {
                let $v = var;
                $body
            };
            let rev_deriv = rev_out.backward().deriv(var);
            assert!(
                (rev_out.value() - dual_out.value).abs() < $tol,
                "value mismatch for {}: rev={} dual={}",
                stringify!($body),
                rev_out.value(),
                dual_out.value
            );
            assert!(
                (rev_deriv - dual_out.deriv).abs() < $tol,
                "deriv mismatch for {}: rev={} dual={}",
                stringify!($body),
                rev_deriv,
                dual_out.deriv
            );
        }};
    }

    macro_rules! check_binary_op {
        ($x:expr, $y:expr, |$a:ident, $b:ident| $body:expr, $tol:expr) => {{
            let dual_dx = {
                let $a = Dual::variable($x);
                let $b = Dual::constant($y);
                $body
            };
            let dual_dy = {
                let $a = Dual::constant($x);
                let $b = Dual::variable($y);
                $body
            };
            let tape = Tape::new();
            let var_a = tape.var($x);
            let var_b = tape.var($y);
            let rev_out = {
                let $a = var_a;
                let $b = var_b;
                $body
            };
            let adjoints = rev_out.backward();
            assert!(
                (rev_out.value() - dual_dx.value).abs() < $tol,
                "value mismatch for {}: rev={} dual={}",
                stringify!($body),
                rev_out.value(),
                dual_dx.value
            );
            assert!(
                (adjoints.deriv(var_a) - dual_dx.deriv).abs() < $tol,
                "dx mismatch for {}: rev={} dual={}",
                stringify!($body),
                adjoints.deriv(var_a),
                dual_dx.deriv
            );
            assert!(
                (adjoints.deriv(var_b) - dual_dy.deriv).abs() < $tol,
                "dy mismatch for {}: rev={} dual={}",
                stringify!($body),
                adjoints.deriv(var_b),
                dual_dy.deriv
            );
        }};
    }

    #[test]
    fn all_unary_and_binary_numeric_ops_match_dual() {
        // Arithmetic with constants on both sides and unary negation
        check_unary_op!(1.7_f64, |x| -x, TOL);
        check_unary_op!(1.7_f64, |x| x + Numeric::from_f64(2.5), TOL);
        check_unary_op!(1.7_f64, |x| constant(2.5) + x, TOL);
        check_unary_op!(1.7_f64, |x| x - Numeric::from_f64(2.5), TOL);
        check_unary_op!(1.7_f64, |x| constant(2.5) - x, TOL);
        check_unary_op!(1.7_f64, |x| x * Numeric::from_f64(2.5), TOL);
        check_unary_op!(1.7_f64, |x| constant(2.5) * x, TOL);
        check_unary_op!(1.7_f64, |x| x / Numeric::from_f64(2.5), TOL);
        check_unary_op!(1.7_f64, |x| constant(2.5) / x, TOL);

        // Compound assignment operators
        check_binary_op!(
            1.7_f64,
            2.3_f64,
            |a, b| {
                let mut acc = a;
                acc += b;
                acc *= a;
                acc -= b;
                acc /= a + b;
                acc
            },
            TOL
        );

        // Elementary & transcendental unary ops
        check_unary_op!(2.3_f64, |x| x.abs(), TOL);
        check_unary_op!(-2.3_f64, |x| x.abs(), TOL);
        check_unary_op!(0.0_f64, |x| x.abs(), TOL);
        check_unary_op!(3.5_f64, |x| x.sqrt(), TOL);
        check_unary_op!(27.0_f64, |x| x.cbrt(), TOL);
        check_unary_op!(-8.0_f64, |x| x.cbrt(), TOL);
        check_unary_op!(0.7_f64, |x| x.sin(), TOL);
        check_unary_op!(0.7_f64, |x| x.cos(), TOL);
        check_unary_op!(0.7_f64, |x| x.tan(), TOL);
        check_unary_op!(1.3_f64, |x| x.exp(), TOL);
        check_unary_op!(0.03_f64, |x| x.expm1(), TOL);
        check_unary_op!(2.4_f64, |x| x.log(), TOL);
        check_unary_op!(0.25_f64, |x| x.ln_1p(), TOL);
        check_unary_op!(7.0_f64, |x| x.log2(), TOL);
        check_unary_op!(7.0_f64, |x| x.log10(), TOL);
        check_unary_op!(0.4_f64, |x| x.atan(), TOL);
        check_unary_op!(0.4_f64, |x| x.asin(), TOL);
        check_unary_op!(0.4_f64, |x| x.acos(), TOL);
        check_unary_op!(0.8_f64, |x| x.sinh(), TOL);
        check_unary_op!(0.8_f64, |x| x.cosh(), TOL);
        check_unary_op!(0.8_f64, |x| x.tanh(), 1e-10);
        check_unary_op!(2.5_f64, |x| x.recip(), TOL);
        check_unary_op!(2.0_f64, |x| x.powi(4), TOL);
        check_unary_op!(2.0_f64, |x| x.powi(0), TOL);
        check_unary_op!(2.0_f64, |x| x.powi(-3), TOL);
        check_unary_op!(7.5_f64, |x| x.wrap_to_pi(), TOL);
        check_unary_op!(45.0_f64, |x| x.to_radians(), TOL);
        check_unary_op!(0.7_f64, |x| x.to_degrees(), TOL);

        // Step & clamping ops
        check_unary_op!(2.7_f64, |x| x.floor(), TOL);
        check_unary_op!(2.7_f64, |x| x.ceil(), TOL);
        check_unary_op!(2.7_f64, |x| x.round(), TOL);
        check_unary_op!(2.7_f64, |x| x.trunc(), TOL);
        check_unary_op!(2.7_f64, |x| x.signum(), TOL);
        check_unary_op!(-2.7_f64, |x| x.signum(), TOL);
        check_unary_op!(0.5_f64, |x| x.clamp(0.0, 1.0), TOL);
        check_unary_op!(2.5_f64, |x| x.clamp(0.0, 1.0), TOL);
        check_unary_op!(-2.5_f64, |x| x.clamp(0.0, 1.0), TOL);

        // Binary ops
        check_binary_op!(1.5_f64, 2.5_f64, |a, b| a + b, TOL);
        check_binary_op!(1.5_f64, 2.5_f64, |a, b| a - b, TOL);
        check_binary_op!(1.5_f64, 2.5_f64, |a, b| a * b, TOL);
        check_binary_op!(1.5_f64, 2.5_f64, |a, b| a / b, TOL);
        check_binary_op!(1.5_f64, 2.5_f64, |a, b| a.safe_div(b), TOL);
        check_binary_op!(1.5_f64, 2.5_f64, |a, b| a.max(b), TOL);
        check_binary_op!(1.5_f64, 2.5_f64, |a, b| a.min(b), TOL);
        check_binary_op!(3.0_f64, -1.0_f64, |a, b| a.copysign(b), TOL);
        check_binary_op!(3.0_f64, 1.0_f64, |a, b| a.copysign(b), TOL);
        check_binary_op!(1.2_f64, -2.3_f64, |a, b| a.atan2(b), TOL);
        check_binary_op!(-1.2_f64, -2.3_f64, |a, b| a.atan2(b), TOL);
        check_binary_op!(3.0_f64, 4.0_f64, |a, b| a.hypot(b), TOL);
        check_binary_op!(0.0_f64, 0.0_f64, |a, b| a.hypot(b), TOL);
        check_binary_op!(2.0_f64, 3.5_f64, |a, b| a.powf(b), 1e-10);
        check_binary_op!(
            2.0_f64,
            3.0_f64,
            |a, b| a.mul_add(b, Numeric::from_f64(1.5)),
            TOL
        );

        // Constant exponent / base powf variants, including negative base with integer constant exponent
        check_unary_op!(2.0_f64, |x| x.powf(Numeric::from_f64(3.5)), 1e-10);
        let tape = Tape::new();
        let exp_var = tape.var(2.5_f64);
        let const_base_pow = TapeVar::constant(3.0_f64).powf(exp_var);
        let dual_const_base = Dual::constant(3.0_f64).powf(Dual::variable(2.5_f64));
        assert!((const_base_pow.value() - dual_const_base.value).abs() < 1e-10);
        assert!((const_base_pow.backward().deriv(exp_var) - dual_const_base.deriv).abs() < 1e-10);
        let neg_base = tape.var(-2.0_f64);
        let squared = neg_base.powf(TapeVar::constant(2.0));
        assert!((squared.value() - 4.0).abs() < TOL);
        assert!((squared.backward().deriv(neg_base) - (-4.0)).abs() < TOL);

        // Large-argument tanh stays finite and has zero derivative (no cosh overflow)
        let large = tape.var(100.0_f64);
        let t = large.tanh();
        assert!((t.value() - 1.0).abs() < TOL);
        assert!(t.backward().deriv(large).abs() < TOL);

        // Large-argument hypot stays finite
        let big_x = tape.var(1e200_f64);
        let big_y = tape.var(1e200_f64);
        let hyp = big_x.hypot(big_y);
        assert!(hyp.is_finite());
        let adj = hyp.backward();
        let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
        assert!((adj.deriv(big_x) - inv_sqrt2).abs() < TOL);
        assert!((adj.deriv(big_y) - inv_sqrt2).abs() < TOL);
    }

    struct CountingRosenbrock {
        calls: Cell<usize>,
    }

    impl<const N: usize> ScalarFnN<N> for CountingRosenbrock {
        fn eval<S: Numeric>(&self, point: &[S; N]) -> S {
            self.calls.set(self.calls.get() + 1);
            RosenbrockObjective.eval(point)
        }
    }

    #[test]
    fn many_input_rosenbrock_runs_in_one_evaluation() {
        const DIM: usize = 16;
        let objective = CountingRosenbrock {
            calls: Cell::new(0),
        };
        let point: [f64; DIM] = core::array::from_fn(|index| -0.5 + 0.1 * index as f64);

        let (value, reverse_grad) = value_and_gradient(&objective, &point);
        // Reverse mode computes the full 16-element gradient in a single forward pass.
        assert_eq!(objective.calls.get(), 1);
        assert!((value - objective.eval(&point)).abs() < 1e-10);

        let forward = AutoDiffMulti::default();
        let finite_diff = FiniteDifferenceMulti::default();
        for (index, &rev_deriv) in reverse_grad.iter().enumerate() {
            let expected_forward = forward
                .first_partial_derivative(&objective, index, &point)
                .unwrap();
            let expected_fd = finite_diff
                .first_partial_derivative(&objective, index, &point)
                .unwrap();
            assert!(
                (rev_deriv - expected_forward).abs() < 1e-9,
                "index {index}: rev={rev_deriv} fwd={expected_forward}",
            );
            assert!(
                (rev_deriv - expected_fd).abs() < 1e-3,
                "index {index}: rev={rev_deriv} fd={expected_fd}",
            );
        }
    }

    #[test]
    fn many_input_slice_optimization_and_tape_reuse() {
        fn objective<S: Numeric>(vars: &[S]) -> S {
            let mut total = S::ZERO;
            for index in 0..vars.len() {
                let diff = vars[index] - S::ONE;
                total += S::HALF * diff * diff + (vars[index] * vars[index]).ln_1p();
                if index + 1 < vars.len() {
                    total += S::from_f64(0.1) * vars[index].sin() * vars[index + 1];
                }
            }
            total
        }

        let mut tape = Tape::new();
        let mut point: Vec<f64> = (0..64).map(|index| -1.0 + 0.03 * index as f64).collect();

        let (initial_val, initial_grad) = tape.value_and_gradient_slice(&point, objective);
        assert_eq!(initial_grad.len(), 64);

        // Verify all 64 partials against central finite differences.
        let step = 1e-6_f64;
        for (index, &rev_deriv) in initial_grad.iter().enumerate() {
            let mut plus = point.clone();
            let mut minus = point.clone();
            plus[index] += step;
            minus[index] -= step;
            let central_fd = (objective(&plus) - objective(&minus)) / (2.0 * step);
            assert!(
                (rev_deriv - central_fd).abs() < 1e-6,
                "index {index}: rev={rev_deriv} fd={central_fd}",
            );
        }

        // Run a few gradient-descent steps reusing the same tape; objective must strictly decrease.
        let learning_rate = 0.05;
        let mut prev_val = initial_val;
        for _ in 0..5 {
            let grad = tape.gradient_slice(&point, objective);
            for (coord, &deriv) in point.iter_mut().zip(grad.iter()) {
                *coord -= learning_rate * deriv;
            }
            let (next_val, _) = tape.value_and_gradient_slice(&point, objective);
            assert!(next_val < prev_val);
            prev_val = next_val;
        }

        tape.clear();
        assert!(tape.is_empty());
        assert_eq!(tape.len(), 0);
    }

    #[test]
    fn diamond_dag_and_repeated_variable_accumulation() {
        let tape = Tape::new();
        let x = tape.var(1.7_f64);
        let y = tape.var(0.8_f64);

        // Cancellation identities: d(x - x)/dx = 0, d(x / x)/dx = 0
        assert!((x - x).backward().deriv(x).abs() < TOL);
        assert!((x / x).backward().deriv(x).abs() < TOL);

        // Repeated self-arguments: x + x -> 2, x * x -> 2x, x^x -> x^x (1 + ln x)
        assert!(((x + x).backward().deriv(x) - 2.0).abs() < TOL);
        assert!(((x * x).backward().deriv(x) - 3.4).abs() < TOL);
        let self_pow = x.powf(x);
        let expected_self_pow = 1.7_f64.powf(1.7) * (1.0 + 1.7_f64.ln());
        assert!((self_pow.backward().deriv(x) - expected_self_pow).abs() < 1e-10);

        // atan2(x, x) is constant pi/4 for x > 0, so derivative is 0
        assert!(x.atan2(x).backward().deriv(x).abs() < TOL);

        // Diamond DAG with shared subexpression u = sin(x * y)
        let shared = (x * y).sin();
        let diamond = shared * shared + shared.exp() + x * shared;
        let adjoints = diamond.backward();

        let dual_fn = |a: Dual<f64>, b: Dual<f64>| {
            let sub = (a * b).sin();
            sub * sub + sub.exp() + a * sub
        };
        let dx_expected = dual_fn(Dual::variable(1.7), Dual::constant(0.8)).deriv;
        let dy_expected = dual_fn(Dual::constant(1.7), Dual::variable(0.8)).deriv;
        assert!((adjoints.deriv(x) - dx_expected).abs() < TOL);
        assert!((adjoints.deriv(y) - dy_expected).abs() < TOL);
    }

    #[test]
    fn constant_identity_unused_and_post_output_variables() {
        struct ConstSeven;
        impl ScalarFnN<3> for ConstSeven {
            fn eval<S: Numeric>(&self, _point: &[S; 3]) -> S {
                S::from_f64(7.0)
            }
        }
        let (val, grad) = value_and_gradient(&ConstSeven, &[1.0, 2.0, 3.0]);
        assert_eq!(val, 7.0);
        assert_eq!(grad, [0.0, 0.0, 0.0]);

        let id_fn = scalar_fn!(|point: &[f64; 3]| point[1]);
        let (val, grad) = value_and_gradient(&id_fn, &[1.0, 2.0, 3.0]);
        assert_eq!(val, 2.0);
        assert_eq!(grad, [0.0, 1.0, 0.0]);

        let tape = Tape::new();
        let x = tape.var(2.0_f64);
        let out = x * x;
        let later = tape.var(5.0_f64);
        let adjoints = out.backward();
        assert_eq!(adjoints.deriv(x), 4.0);
        assert_eq!(adjoints.deriv(later), 0.0);
        assert_eq!(adjoints.deriv(TapeVar::constant(3.0)), 0.0);
        assert_eq!(TapeVar::constant(9.0_f64).backward().deriv(x), 0.0);
    }

    #[test]
    fn dead_branch_singularity_does_not_poison_unrelated_gradients() {
        let tape = Tape::new();
        let x = tape.var(0.0_f64);
        let y = tape.var(3.0_f64);
        // Records a node with infinite local partial (1 / (2 * 0)), never used by `out`.
        let _dead = x.sqrt();
        let out = y * y;
        let adjoints = out.backward();
        assert_eq!(adjoints.deriv(y), 6.0);
        assert_eq!(adjoints.deriv(x), 0.0);
    }

    #[test]
    fn reached_zero_adjoint_preserves_nested_derivatives() {
        let tape = Tape::new();
        let input = tape.var(Dual::variable(0.0_f64));
        let sine = input.sin();
        let derivative = (sine * sine).backward().deriv(input);
        assert_eq!(derivative.value, 0.0);
        assert_eq!(derivative.deriv, 2.0);

        let inner_tape = Tape::new();
        let outer_tape = Tape::new();
        let inner_input = inner_tape.var(0.0_f64);
        let outer_input = outer_tape.var(inner_input);
        let sine = outer_input.sin();
        let derivative = (sine * sine).backward().deriv(outer_input);
        assert_eq!(derivative.value(), 0.0);
        assert_eq!(derivative.backward().deriv(inner_input), 2.0);
    }

    #[test]
    fn reached_zero_adjoint_propagates_a_singularity() {
        let tape = Tape::new();
        let input = tape.var(0.0_f64);
        let output = input.sqrt() * input.sqrt();
        assert!(output.backward().deriv(input).is_nan());
    }

    #[test]
    fn powf_preserves_mixed_derivative_at_zero_exponent() {
        let tape = Tape::new();
        let base = tape.var(Dual::constant(2.0_f64));
        let exponent = tape.var(Dual::variable(0.0_f64));
        let base_derivative = base.powf(exponent).backward().deriv(base);
        assert_eq!(base_derivative.value, 0.0);
        assert_eq!(base_derivative.deriv, 0.5);

        let tape = Tape::new();
        let zero = tape.var(0.0_f64);
        assert_eq!(zero.powf(TapeVar::ZERO).backward().deriv(zero), 0.0);
    }

    #[test]
    fn multiple_outputs_and_seeded_vjp_match_jacobian() {
        let function = scalar_fn_vec!(|point: &[f64; 4]| [
            point[0] * point[1] + point[2].sin() * point[3],
            point[0].exp() - point[1] * point[2] + point[3] * point[3]
        ]);
        let point = [0.5_f64, -1.2, 0.8, 2.0];

        let expected_jac = Jacobian::new().evaluate(&function, &point).unwrap();

        let tape = Tape::new();
        let vars = tape.vars_array(&point);
        let outputs = function.eval(&vars);
        for row in 0..2 {
            let row_grad = outputs[row].backward().gradient_array(&vars);
            for col in 0..4 {
                assert!((row_grad[col] - expected_jac[(row, col)]).abs() < TOL);
            }
        }

        // Seeded backward scales every partial by the seed.
        let seed = -3.5_f64;
        let scaled = outputs[0].backward_with_seed(seed).gradient_array(&vars);
        for col in 0..4 {
            assert!((scaled[col] - seed * expected_jac[(0, col)]).abs() < TOL);
        }
        assert_eq!(
            outputs[0].backward_with_seed(0.0).gradient_array(&vars),
            [0.0; 4]
        );
    }

    #[test]
    fn cross_tape_mismatch_returns_nan_without_panicking() {
        let tape_a = Tape::new();
        let tape_b = Tape::new();
        let var_a = tape_a.var(2.0_f64);
        let var_b = tape_b.var(3.0_f64);

        let sum = var_a + var_b;
        assert!(sum.is_nan());
        assert!(sum.backward().deriv(var_a).is_nan());
        assert!(sum.backward().deriv(var_b).is_nan());
        assert!((var_a * var_b).is_nan());
        assert!(var_a.atan2(var_b).is_nan());
        assert!(var_a.powf(var_b).is_nan());

        let adjoints_a = (var_a * var_a).backward();
        assert_eq!(adjoints_a.deriv(var_b), 0.0);

        // Gradient-only slice API must surface NaN rather than all-zero when a foreign variable
        // is combined with local inputs or returned directly.
        let mut local_tape = Tape::new();
        let foreign_tape = Tape::new();
        let captured = foreign_tape.var(5.0_f64);

        let grad_rhs = local_tape.gradient_slice(&[1.0_f64, 2.0], |vars| vars[0] + captured);
        assert!(grad_rhs.iter().all(|entry| entry.is_nan()));

        let grad_lhs = local_tape.gradient_slice(&[1.0_f64, 2.0], |vars| captured + vars[0]);
        assert!(grad_lhs.iter().all(|entry| entry.is_nan()));

        let grad_direct = local_tape.gradient_slice(&[1.0_f64, 2.0], |_vars| captured);
        assert!(grad_direct.iter().all(|entry| entry.is_nan()));

        let grad_masked =
            local_tape.gradient_slice(&[1.0_f64, 2.0], |vars| (vars[0] + captured) * TapeVar::ZERO);
        assert!(grad_masked.iter().all(|entry| entry.is_nan()));

        let grad_max =
            local_tape.gradient_slice(&[1.0_f64, 2.0], |vars| (vars[0] + captured).max(vars[0]));
        assert!(grad_max.iter().all(|entry| entry.is_nan()));

        let grad_floor =
            local_tape.gradient_slice(&[1.0_f64, 2.0], |vars| (vars[0] + captured).floor());
        assert!(grad_floor.iter().all(|entry| entry.is_nan()));

        // Direct cross-tape mixing of two unpoisoned variables through selecting / early-return
        // binary ops (`max`, `min`, `copysign`, zero-length `hypot`, and zero-divisor `safe_div`).
        let foreign_one = foreign_tape.var(1.0_f64);
        let foreign_zero = foreign_tape.var(0.0_f64);
        let foreign_neg = foreign_tape.var(-1.0_f64);

        let grad_direct_max =
            local_tape.gradient_slice(&[2.0_f64], |vars| vars[0].max(foreign_one));
        assert!(grad_direct_max[0].is_nan());

        let grad_direct_min =
            local_tape.gradient_slice(&[0.5_f64], |vars| vars[0].min(foreign_one));
        assert!(grad_direct_min[0].is_nan());

        let grad_direct_copysign =
            local_tape.gradient_slice(&[2.0_f64], |vars| vars[0].copysign(foreign_neg));
        assert!(grad_direct_copysign[0].is_nan());

        let grad_zero_hypot =
            local_tape.gradient_slice(&[0.0_f64], |vars| vars[0].hypot(foreign_zero));
        assert!(grad_zero_hypot[0].is_nan());

        let grad_zero_safe_div =
            local_tape.gradient_slice(&[2.0_f64], |vars| vars[0].safe_div(foreign_zero));
        assert!(grad_zero_safe_div[0].is_nan());
    }

    #[test]
    fn powf_zero_base_positive_exponent_does_not_poison_gradient() {
        // f(p) = 0^p + p^2 at p = 2: 0^p is identically 0 in a neighborhood of p = 2,
        // so f(2) = 4 and f'(2) = 4.
        let mut tape = Tape::new();
        let (value, grad) = tape.value_and_gradient_slice(&[2.0_f64], |vars| {
            let exponent = vars[0];
            TapeVar::ZERO.powf(exponent) + exponent * exponent
        });
        assert!((value - 4.0).abs() < TOL);
        assert!((grad[0] - 4.0).abs() < TOL);

        // Fitting an exponent p on data that includes zero-valued inputs:
        // loss(p) = sum_i (x_i^p - y_i)^2 with x = [0, 1, 2, 3], y = x^2.5, evaluated at p = 2.0.
        let samples = [0.0_f64, 1.0, 2.0, 3.0];
        let targets: [f64; 4] = samples.map(|sample| sample.powf(2.5));
        let eval_loss = |exponent: f64| -> f64 {
            samples
                .iter()
                .zip(targets.iter())
                .map(|(&sample, &target)| {
                    let residual = sample.powf(exponent) - target;
                    residual * residual
                })
                .sum()
        };
        let (loss_val, loss_grad) = tape.value_and_gradient_slice(&[2.0_f64], |vars| {
            let exponent = vars[0];
            let mut total = TapeVar::ZERO;
            for (&sample, &target) in samples.iter().zip(targets.iter()) {
                let residual = TapeVar::constant(sample).powf(exponent) - TapeVar::constant(target);
                total += residual * residual;
            }
            total
        });
        let step = 1e-6_f64;
        let expected_fd = (eval_loss(2.0 + step) - eval_loss(2.0 - step)) / (2.0 * step);
        assert!((loss_val - eval_loss(2.0)).abs() < TOL);
        assert!(loss_grad[0].is_finite());
        assert!((loss_grad[0] - expected_fd).abs() < 1e-5);

        // Tracked zero base with tracked positive exponent: both partials are 0 for p = 2.
        let active_tape = Tape::new();
        let base = active_tape.var(0.0_f64);
        let exponent = active_tape.var(2.0_f64);
        let out = base.powf(exponent) + exponent * exponent;
        let adjoints = out.backward();
        assert!((adjoints.deriv(base)).abs() < TOL);
        assert!((adjoints.deriv(exponent) - 4.0).abs() < TOL);
    }

    #[test]
    fn tanh_f32_derivative_stays_accurate_when_primal_saturates() {
        // At x = 10.0_f32, tanh(x) rounds to 1.0_f32, yet sech^2(10) ≈ 8.2446e-9 is representable
        // in f32. A scaled objective 1e8 * tanh(x) must preserve its ~0.824 gradient.
        let input = 10.0_f32;
        assert_eq!(Numeric::tanh(input), 1.0_f32);

        let tape = Tape::<f32>::new();
        let var = tape.var(input);
        let scaled = TapeVar::constant(1e8_f32) * var.tanh();
        let deriv = scaled.backward().deriv(var);

        // Mathematical identity: d/dx tanh(x) = 1 / cosh^2(x).
        let cosh_val = Numeric::cosh(input);
        let expected_scaled = 1e8_f32 / (cosh_val * cosh_val);
        assert!(deriv > 0.0_f32);
        assert!((deriv - expected_scaled).abs() / expected_scaled < 1e-5_f32);

        // Even symmetry: d/dx tanh(-x) == d/dx tanh(x).
        let neg_var = tape.var(-input);
        let neg_deriv = (TapeVar::constant(1e8_f32) * neg_var.tanh())
            .backward()
            .deriv(neg_var);
        assert!((neg_deriv - deriv).abs() <= f32::EPSILON * deriv * 4.0_f32);

        // Extreme magnitude still stays finite and underflows cleanly to 0 without cosh overflow.
        let huge = tape.var(100.0_f32);
        let huge_deriv = huge.tanh().backward().deriv(huge);
        assert!(huge_deriv.is_finite());
        assert_eq!(huge_deriv, 0.0_f32);
    }

    #[test]
    fn f32_identities_primal_and_debug() {
        // f32 checked via mathematical identities rather than golden values.
        let tape = Tape::<f32>::new();
        let x = tape.var(0.7_f32);
        let y = tape.var(1.3_f32);

        // d/dx (sin^2 x + cos^2 x) = 0
        let pythagorean = x.sin() * x.sin() + x.cos() * x.cos();
        assert!(pythagorean.backward().deriv(x).abs() < 1e-5);

        // d/dx exp(ln(x)) = 1
        let roundtrip = x.log().exp();
        assert!((roundtrip.backward().deriv(x) - 1.0_f32).abs() < 1e-5);

        // grad(x * y) = [y, x]
        let prod = x * y;
        let adjoints = prod.backward();
        assert!((adjoints.deriv(x) - y.value()).abs() < 1e-6);
        assert!((adjoints.deriv(y) - x.value()).abs() < 1e-6);

        // Primal projection and predicates
        assert_eq!(x.to_f32(), 0.7_f32);
        assert!((x.to_f64() - 0.7_f32 as f64).abs() < 1e-12);
        assert!(x.is_finite());
        assert!(!x.is_nan());
        assert!(!x.is_infinite());
        assert!(TapeVar::constant(f32::INFINITY).is_infinite());
        assert!(TapeVar::constant(f32::NAN).is_nan());

        // Debug formatting stays concise and never panics
        let _ = format!("{tape:?} {x:?} {adjoints:?}");
    }

    #[test]
    fn dual_tape_preserves_nonzero_tangent_on_zero_primal_adjoint() {
        // Forward-over-reverse: f(x) = (x + 1)^2 at x = -1 has f'(-1) = 0, f''(-1) = 2.
        // The intermediate node u = x + 1 receives adjoint Dual(0, 2), which compares equal
        // to Dual::ZERO by primal value alone and must not be dropped during backprop.
        let tape = Tape::<Dual<f64>>::new();
        let x = tape.var(Dual::variable(-1.0_f64));
        let z = tape.var(Dual::constant(0.0_f64));
        let _dead = z.sqrt();
        let shifted = x + TapeVar::constant(Dual::ONE);
        let out = shifted * shifted;
        let grad = out.backward().deriv(x);
        assert!(grad.value.abs() < TOL);
        assert!((grad.deriv - 2.0_f64).abs() < TOL);
        assert_eq!(out.backward().deriv(z).value, 0.0_f64);
        assert_eq!(out.backward().deriv(z).deriv, 0.0_f64);

        // A zero-primal, nonzero-tangent seed must also propagate.
        let scaled = x * TapeVar::constant(Dual::from_f64(3.0_f64));
        let seeded = scaled
            .backward_with_seed(Dual::new(0.0_f64, 1.0_f64))
            .deriv(x);
        assert!(seeded.value.abs() < TOL);
        assert!((seeded.deriv - 3.0_f64).abs() < TOL);
    }

    struct SmoothFiveVar {
        weights: [f64; 5],
    }

    impl ScalarFnN<5> for SmoothFiveVar {
        fn eval<S: Numeric>(&self, point: &[S; 5]) -> S {
            let mut acc = S::ZERO;
            for (&weight, &coord) in self.weights.iter().zip(point.iter()) {
                acc += S::from_f64(weight) * coord * coord;
            }
            acc + (point[0] * point[1]).sin()
                + (point[2] - point[3]).cos() * point[4]
                + (point[0] + point[4] * point[4]).ln_1p()
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn proptest_reverse_matches_forward_and_fd(
            weight_0 in -3.0f64..3.0,
            weight_1 in -3.0f64..3.0,
            weight_2 in -3.0f64..3.0,
            weight_3 in -3.0f64..3.0,
            weight_4 in -3.0f64..3.0,
            coord_0 in 0.2f64..2.0,
            coord_1 in -2.0f64..2.0,
            coord_2 in -2.0f64..2.0,
            coord_3 in -2.0f64..2.0,
            coord_4 in -2.0f64..2.0,
        ) {
            let function = SmoothFiveVar {
                weights: [weight_0, weight_1, weight_2, weight_3, weight_4],
            };
            let point = [coord_0, coord_1, coord_2, coord_3, coord_4];
            let (value, reverse_grad) = value_and_gradient(&function, &point);
            prop_assert!((value - function.eval(&point)).abs() < 1e-11);

            let forward = AutoDiffMulti::default();
            let finite_diff = FiniteDifferenceMulti::default();
            for (index, &rev_deriv) in reverse_grad.iter().enumerate() {
                let fwd = forward.first_partial_derivative(&function, index, &point).unwrap();
                let central = finite_diff.first_partial_derivative(&function, index, &point).unwrap();
                let fwd_tol = 1e-10 * (1.0 + fwd.abs());
                let fd_tol = 1e-4 * (1.0 + fwd.abs());
                prop_assert!(
                    (rev_deriv - fwd).abs() < fwd_tol,
                    "idx={index} rev={rev_deriv} fwd={fwd}"
                );
                prop_assert!(
                    (rev_deriv - central).abs() < fd_tol,
                    "idx={index} rev={rev_deriv} fd={central}"
                );
            }
        }
    }
}

#[test]
fn sin_cos_matches_sin_and_cos() {
    use multicalc::scalar::{Dual, Numeric};
    for input in [-7.5, -1.0, 0.0, 0.3, 2.0, 100.0] {
        assert_eq!(
            Numeric::sin_cos(input),
            (Numeric::sin(input), Numeric::cos(input)),
            "{input}"
        );
        let narrow = input as f32;
        let (sine, cosine) = Numeric::sin_cos(narrow);
        assert_eq!(
            (sine.to_bits(), cosine.to_bits()),
            (
                Numeric::sin(narrow).to_bits(),
                Numeric::cos(narrow).to_bits()
            ),
            "{input}"
        );
        let derivative = 2.5;
        for dual in [Dual::variable(input), Dual::new(input, derivative)] {
            let (sine, cosine) = dual.sin_cos();
            let (want_sine, want_cosine) = (dual.sin(), dual.cos());
            assert_eq!(
                (sine.value, sine.deriv, cosine.value, cosine.deriv),
                (
                    want_sine.value,
                    want_sine.deriv,
                    want_cosine.value,
                    want_cosine.deriv
                ),
                "{input}"
            );
        }
    }
}

mod f32_sine_cosine {
    use multicalc::scalar::Numeric;

    /// The distance in ulp between two finite `f32`, with `−0 = +0`.
    fn ulp_distance(left: f32, right: f32) -> u64 {
        let ordered = |value: f32| {
            let bits = value.to_bits() as i32;
            if bits < 0 {
                i64::from(i32::MIN) - i64::from(bits)
            } else {
                i64::from(bits)
            }
        };
        (ordered(left) - ordered(right)).unsigned_abs()
    }

    /// Checks `sin`, `cos` and `sin_cos` at one input; returns the larger ulp error.
    fn check(input: f32) -> u64 {
        let sine = Numeric::sin(input);
        let cosine = Numeric::cos(input);
        let (pair_sine, pair_cosine) = Numeric::sin_cos(input);
        assert_eq!(
            (pair_sine.to_bits(), pair_cosine.to_bits()),
            (sine.to_bits(), cosine.to_bits()),
            "{input}"
        );
        let want_sine = f64::from(input).sin() as f32;
        let want_cosine = f64::from(input).cos() as f32;
        ulp_distance(sine, want_sine).max(ulp_distance(cosine, want_cosine))
    }

    #[test]
    fn within_two_ulp_sampled() {
        const STRIDE: usize = 4099;
        let limit = 4.0_f32;
        let mut inputs = Vec::new();
        for bits in (0..=16384.0_f32.to_bits()).step_by(STRIDE) {
            let value = f32::from_bits(bits);
            inputs.extend([value, -value]);
        }
        let quarter_pi = core::f32::consts::FRAC_PI_4;
        inputs.extend([
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            limit,
            f32::from_bits(limit.to_bits() + 1),
        ]);
        for edge in [quarter_pi, -quarter_pi] {
            inputs.extend([
                edge,
                f32::from_bits(edge.to_bits() - 1),
                f32::from_bits(edge.to_bits() + 1),
            ]);
        }
        let last_multiple = (f64::from(limit) * 2.0 / core::f64::consts::PI).round() as u32;
        for multiple in 1..=last_multiple {
            let nearest = (f64::from(multiple) * core::f64::consts::FRAC_PI_2) as f32;
            inputs.extend([
                nearest,
                f32::from_bits(nearest.to_bits() - 1),
                f32::from_bits(nearest.to_bits() + 1),
            ]);
        }
        for input in inputs {
            let error = check(input);
            assert!(error <= 2, "{input}: {error} ulp");
        }
        assert!(Numeric::sin(f32::NAN).is_nan());
        assert!(Numeric::sin(f32::INFINITY).is_nan());
        assert!(Numeric::cos(f32::NEG_INFINITY).is_nan());
    }

    #[test]
    #[ignore = "sweeps 1.2e9 inputs; run in release"]
    fn within_two_ulp_exhaustive() {
        let mut worst = (0, 0.0_f32);
        for bits in 0..=16384.0_f32.to_bits() {
            let input = f32::from_bits(bits);
            let error = check(input);
            if error > worst.0 {
                worst = (error, input);
            }
        }
        println!("maximum {} ulp at {:e}", worst.0, worst.1);
        assert!(worst.0 <= 2, "maximum {} ulp at {:e}", worst.0, worst.1);
    }
}

#[test]
fn dual_trig_of_a_constant() {
    use multicalc::scalar::{Dual, Numeric};
    let input = 0.7_f64;
    let sine = Dual::constant(input).sin();
    assert_eq!((sine.value, sine.deriv), (input.sin(), 0.0));
    assert!(Dual::constant(f64::NAN).sin().deriv.is_nan());
    assert!(Dual::constant(f64::INFINITY).cos().deriv.is_nan());
}
