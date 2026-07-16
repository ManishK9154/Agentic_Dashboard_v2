"""
Run:
    python -m tests.test_formatting
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.formatting import abbreviate_number, abbreviate_numbers_in_text, format_kpi_value


def test_abbreviate_number_basic_magnitudes():
    assert abbreviate_number(4736735182.53) == "4.7B"
    assert abbreviate_number(1000) == "1K"
    assert abbreviate_number(1500) == "1.5K"
    assert abbreviate_number(1_000_000) == "1M"
    assert abbreviate_number(999) == "999"
    print("PASS: basic magnitude abbreviation (K/M/B)")


def test_abbreviate_number_negative_preserves_sign():
    assert abbreviate_number(-2281616516.95) == "-2.3B"
    print("PASS: negative numbers keep their sign")


def test_abbreviate_number_trims_trailing_zero():
    assert abbreviate_number(139_000_000) == "139M"  # not "139.0M"
    print("PASS: trailing .0 is trimmed for a cleaner label")


def test_format_kpi_value_currency_and_percent():
    assert format_kpi_value(4736735182.53, "currency") == "$4.7B"
    assert format_kpi_value(0.5520, "percent") == "55.2%"  # percent is never abbreviated
    assert format_kpi_value(138963631.0, "number") == "139M"
    assert format_kpi_value(None, "currency") == "—"
    print("PASS: format_kpi_value handles currency/percent/number/unavailable")


def test_abbreviate_numbers_in_text_does_not_mangle_years():
    # the critical safety property: a 4-digit year has no comma, so it must
    # never be caught by the comma-grouped-number pattern
    text = "Revenue grew in 2001, reaching 4,736,735,182.53 by year end."
    result = abbreviate_numbers_in_text(text)
    assert "2001" in result, f"year was incorrectly mangled: {result}"
    assert "4.7B" in result
    print("PASS: insight text abbreviation does not mangle a bare year")


def test_abbreviate_numbers_in_text_leaves_percent_alone():
    text = "Return rate was 45.29% across the period."
    result = abbreviate_numbers_in_text(text)
    assert result == text, f"percent text should be untouched: {result}"
    print("PASS: percent values in text are left untouched")


def test_abbreviate_numbers_in_text_handles_multiple_numbers():
    text = ("Store sales revenue totals 4,736,735,182.53 across 138,963,631 units sold, "
            "with gross profit at -2,281,616,516.95.")
    result = abbreviate_numbers_in_text(text)
    assert "4.7B" in result
    assert "139M" in result
    assert "-2.3B" in result
    print("PASS: multiple comma-grouped numbers in one sentence all get abbreviated")


def main():
    test_abbreviate_number_basic_magnitudes()
    test_abbreviate_number_negative_preserves_sign()
    test_abbreviate_number_trims_trailing_zero()
    test_format_kpi_value_currency_and_percent()
    test_abbreviate_numbers_in_text_does_not_mangle_years()
    test_abbreviate_numbers_in_text_leaves_percent_alone()
    test_abbreviate_numbers_in_text_handles_multiple_numbers()
    print("\nALL FORMATTING TESTS PASSED")


if __name__ == "__main__":
    main()
