import pytest

from examples.calculator import (
    add,
    divide,
    factorial,
    is_prime,
    multiply,
    power,
    solve_quadratic,
    subtract,
    weighted_average,
)


def test_add_positive_integers():
    assert add(2, 3) == 5


def test_add_negative_and_positive():
    assert add(-4, 10) == 6
    assert add(-4, -6) == -10


def test_add_floats_and_zero():
    assert add(0.1, 0.2) == pytest.approx(0.3)
    assert add(5.5, 0.0) == 5.5
    assert add(0, 0) == 0


def test_subtract_integers():
    assert subtract(10, 4) == 6
    assert subtract(4, 10) == -6


def test_subtract_negative_numbers():
    assert subtract(-5, -3) == -2
    assert subtract(-5, 3) == -8


def test_subtract_floats_and_zero():
    assert subtract(5.5, 2.2) == pytest.approx(3.3)
    assert subtract(7, 0) == 7
    assert subtract(0, 7) == -7


def test_multiply_integers():
    assert multiply(3, 4) == 12
    assert multiply(-3, 4) == -12
    assert multiply(-3, -4) == 12


def test_multiply_floats_and_zero():
    assert multiply(2.5, 4.0) == 10.0
    assert multiply(99, 0) == 0
    assert multiply(0, -99) == 0


def test_divide_normal():
    assert divide(10, 2) == 5.0
    assert divide(-10, 2) == -5.0
    assert divide(7, 2) == 3.5


def test_divide_zero_numerator():
    assert divide(0, 5) == 0.0
    assert divide(0, -5) == 0.0


def test_divide_by_zero_raises_value_error():
    with pytest.raises(ValueError, match="Cannot divide by zero"):
        divide(10, 0)


def test_divide_by_float_zero_raises_value_error():
    with pytest.raises(ValueError, match="Cannot divide by zero"):
        divide(0.0, 0.0)


def test_factorial_base_cases():
    assert factorial(0) == 1
    assert factorial(1) == 1


def test_factorial_positive_integers():
    assert factorial(2) == 2
    assert factorial(5) == 120
    assert factorial(6) == 720


def test_factorial_negative_raises_value_error():
    with pytest.raises(ValueError, match="Factorial is not defined for negative numbers"):
        factorial(-1)


def test_factorial_non_integer_raises_type_error():
    with pytest.raises(TypeError, match="n must be an integer"):
        factorial(3.5)


def test_factorial_bool_raises_type_error():
    with pytest.raises(TypeError, match="n must be an integer"):
        factorial(True)
    with pytest.raises(TypeError, match="n must be an integer"):
        factorial(False)


def test_factorial_string_raises_type_error():
    with pytest.raises(TypeError, match="n must be an integer"):
        factorial("5")


def test_power_positive_exponent():
    assert power(2, 3) == 8.0
    assert power(-2, 3) == -8.0
    assert power(-2, 2) == 4.0
    assert power(0, 3) == 0.0


def test_power_zero_exponent():
    assert power(5, 0) == 1.0
    assert power(-5, 0) == 1.0
    assert power(0, 0) == 1.0


def test_power_negative_exponent():
    assert power(2, -2) == 0.25
    assert power(-2, -3) == -0.125
    assert power(0.5, -2) == 4.0


def test_power_zero_base_negative_exponent_raises_value_error():
    with pytest.raises(ValueError, match="Zero cannot be raised to a negative power"):
        power(0, -1)
    with pytest.raises(ValueError, match="Zero cannot be raised to a negative power"):
        power(0.0, -3)


def test_power_non_integer_exponent_raises_type_error():
    with pytest.raises(TypeError, match="exponent must be an integer"):
        power(2, 1.5)


def test_power_bool_exponent_raises_type_error():
    with pytest.raises(TypeError, match="exponent must be an integer"):
        power(2, True)
    with pytest.raises(TypeError, match="exponent must be an integer"):
        power(2, False)


def test_is_prime_less_than_two():
    assert is_prime(-7) is False
    assert is_prime(0) is False
    assert is_prime(1) is False


def test_is_prime_two():
    assert is_prime(2) is True


def test_is_prime_even_numbers_greater_than_two():
    assert is_prime(4) is False
    assert is_prime(100) is False


def test_is_prime_odd_primes():
    assert is_prime(3) is True
    assert is_prime(5) is True
    assert is_prime(17) is True
    assert is_prime(97) is True


def test_is_prime_odd_composites():
    assert is_prime(9) is False
    assert is_prime(15) is False
    assert is_prime(25) is False
    assert is_prime(49) is False


def test_weighted_average_normal():
    assert weighted_average([80.0, 90.0], [0.25, 0.75]) == pytest.approx(87.5)
    assert weighted_average([10.0, 20.0, 30.0], [1.0, 2.0, 3.0]) == pytest.approx(70.0 / 3.0)


def test_weighted_average_single_element_and_zero_weight():
    assert weighted_average([42.0], [5.0]) == 42.0
    assert weighted_average([10.0, 20.0], [0.0, 2.0]) == 20.0


def test_weighted_average_empty_inputs_raise_value_error():
    with pytest.raises(ValueError, match="values and weights must not be empty"):
        weighted_average([], [1.0])
    with pytest.raises(ValueError, match="values and weights must not be empty"):
        weighted_average([1.0], [])
    with pytest.raises(ValueError, match="values and weights must not be empty"):
        weighted_average([], [])


def test_weighted_average_mismatched_lengths_raises_value_error():
    with pytest.raises(ValueError, match="values and weights must have the same length"):
        weighted_average([1.0, 2.0], [1.0])


def test_weighted_average_negative_weight_raises_value_error():
    with pytest.raises(ValueError, match="weights must be non-negative"):
        weighted_average([10.0, 20.0], [1.0, -0.5])


def test_weighted_average_zero_total_weight_raises_value_error():
    with pytest.raises(ValueError, match="Sum of weights must be greater than zero"):
        weighted_average([10.0, 20.0], [0.0, 0.0])


def test_solve_quadratic_two_distinct_real_roots():
    assert solve_quadratic(1, -5, 6) == pytest.approx((2.0, 3.0))


def test_solve_quadratic_negative_leading_coefficient_sorts_roots():
    assert solve_quadratic(-1, 5, -6) == pytest.approx((2.0, 3.0))


def test_solve_quadratic_single_real_root():
    assert solve_quadratic(1, -4, 4) == pytest.approx((2.0,))


def test_solve_quadratic_no_real_roots():
    assert solve_quadratic(1, 0, 1) == ()


def test_solve_quadratic_zero_a_raises_value_error():
    with pytest.raises(ValueError, match="Coefficient 'a' must not be zero for a quadratic equation"):
        solve_quadratic(0, 2, 1)
