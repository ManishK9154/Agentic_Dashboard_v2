"""
Shared number-abbreviation formatting: 1,234,567 -> "1.2M", 4,736,735,182 -> "4.7B".

Used in three places, deliberately handled differently based on how safe
blind abbreviation is in each context:
  - KPI cards (app.py): the raw float is known exactly -- always safe to abbreviate.
  - Chart axes (charts.py): Plotly's own SI tickformat handles gridline labels.
  - Insight narrative (finalizer.py): free-form LLM prose with numbers embedded
    in sentences -- blindly abbreviating every number risks mangling a year
    ("2001" -> "2.0K") or other non-metric figure. Restricted to comma-grouped
    numbers only (1,000+), since a year or id is never written with a comma,
    which is a real dashboard number pattern is.
"""

import re


def abbreviate_number(value: float, decimals: int = 1) -> str:
    """1234 -> '1.2K', 4736735182.53 -> '4.7B', -500 -> '-500', 42 -> '42'."""
    sign = "-" if value < 0 else ""
    magnitude = abs(value)

    if magnitude >= 1_000_000_000:
        text = f"{magnitude / 1_000_000_000:.{decimals}f}B"
    elif magnitude >= 1_000_000:
        text = f"{magnitude / 1_000_000:.{decimals}f}M"
    elif magnitude >= 1_000:
        text = f"{magnitude / 1_000:.{decimals}f}K"
    else:
        text = f"{magnitude:,.0f}" if magnitude == int(magnitude) else f"{magnitude:,.2f}"

    # trim a trailing ".0" before the suffix letter (1.0M -> 1M) for a cleaner look
    text = re.sub(r"\.0([KMB])$", r"\1", text)
    return f"{sign}{text}"


def format_kpi_value(value: float | str | None, fmt: str) -> str:
    """Combines currency/percent/number formatting with abbreviation. Percent
    values are never abbreviated (they're already a small 0-100-ish number).
    """
    if value is None:
        return "—"
    if not isinstance(value, (int, float)):
        return str(value)

    if fmt == "percent":
        pct = value * 100 if abs(value) <= 5 else value
        return f"{pct:.1f}%"
    if fmt == "currency":
        return f"${abbreviate_number(value)}"
    return abbreviate_number(value)


_COMMA_GROUPED_NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")


def abbreviate_numbers_in_text(text: str) -> str:
    """Post-processes the LLM-written insight narrative, replacing only
    comma-grouped numbers (e.g. "4,736,735,182.53" -> "4.7B") -- restricted
    to this pattern specifically because a year, an id, or any other
    non-metric figure is never written with a thousands separator, so this
    can't accidentally mangle "in 2001" into "in 2.0K".
    """
    def _replace(match: re.Match) -> str:
        raw = match.group(0)
        value = float(raw.replace(",", ""))
        return abbreviate_number(value)

    return _COMMA_GROUPED_NUMBER_RE.sub(_replace, text)
