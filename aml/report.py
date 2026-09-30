"""Small helpers for writing Markdown reports."""
from datetime import date, datetime

import polars as pl


def pct(part: float, whole: float, digits: int = 3) -> str:
    return f"{100 * part / whole:.{digits}f}%"


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        if abs(value) >= 1:
            return f"{value:,.2f}"
        return f"{value:.4g}"
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def markdown_table(rows: list[dict] | pl.DataFrame) -> str:
    if isinstance(rows, pl.DataFrame):
        rows = rows.to_dicts()
    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row[h]) for h in headers) + " |")
    return "\n".join(lines)
