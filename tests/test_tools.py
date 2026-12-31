import pytest

from openagi.tools import safe_calculate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("-(8 / 2)", "-4.0"),
        ("2 ** 8", "256"),
        ("7 % 4", "3"),
    ],
)
def test_safe_calculate_supported_arithmetic(expression, expected):
    assert safe_calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "True + 1",
        "(-1) ** 0.5",
        "2 ** 9",
        "1 / 0",
        "1e999",
        "10 ** 8 ** 8",
        "__import__('os').system('echo unsafe')",
        "x + 1",
        "",
        "1" * 257,
        "+".join(["1"] * 70),
    ],
)
def test_safe_calculate_rejects_unsafe_or_unbounded_inputs(expression):
    with pytest.raises((ValueError, ZeroDivisionError)):
        safe_calculate(expression)
