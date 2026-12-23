"""Excel report written with openpyxl."""

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.chart.axis import DateAxis
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from market_risk.backtest import PNL, exceptions_of

TITLE = Font(bold=True, size=14)
BOLD = Font(bold=True)
NOTE = Font(italic=True, color="666666")
HEADER_FONT = Font(bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
WARNING_FILL = PatternFill("solid", fgColor="FBE3D6")
HEADER_ROW = 4
EUR = "#,##0;-#,##0;0"
MAX_WIDTH = 70


def _format_for(column: str) -> str:
    """Number format chosen from the column title."""
    if column == "Level" or "against EUR" in column:
        return "0.0%"
    if column in (
        "Volatility",
        "Exception rate",
        "Share of days",
        "Implied volatility from the formula price",
    ):
        return "0.00%"
    if column in ("Spot (EUR)", "Strike (EUR)"):
        return "0.000000"
    if column in ("Difference", "Tolerance"):
        return "0.0E+00"
    if column == "Maturity (years)" or column.startswith("Loss /"):
        return "0.00"
    if "p-value" in column:
        return "0.0000"
    if "Expected" in column:
        return "0.0"
    if column.startswith(("Black-Scholes", "Monte Carlo", "95%", "Standard error")):
        return "#,##0.00"
    if column.startswith("Day replayed") or column == "Date":
        return "yyyy-mm-dd"
    return EUR


def _add_table(book: Workbook, name: str, title: str, note: str, table: pd.DataFrame) -> Worksheet:
    """New sheet with a title, a note and a formatted table starting on HEADER_ROW."""
    sheet = book.create_sheet(name)
    sheet["A1"], sheet["A1"].font = title, TITLE
    sheet["A2"], sheet["A2"].font = note, NOTE
    for j, column in enumerate(table.columns, start=1):
        cell = sheet.cell(HEADER_ROW, j, column)
        cell.font, cell.fill = HEADER_FONT, HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        for i, value in enumerate(table[column].tolist(), start=HEADER_ROW + 1):
            if isinstance(value, bool):
                value = "yes" if value else "no"
            elif pd.isna(value):
                value = None
            cell = sheet.cell(i, j, value)
            if not isinstance(value, str):
                cell.number_format = _format_for(column)
            if value == "no" and column.startswith("Pass"):
                cell.fill = WARNING_FILL
        longest = max((len(v) for v in table[column] if isinstance(v, str)), default=0)
        width = min(max(longest + 2, 14), MAX_WIDTH)
        sheet.column_dimensions[get_column_letter(j)].width = width
    sheet.freeze_panes = sheet.cell(HEADER_ROW + 1, 1)
    sheet.sheet_view.showGridLines = False
    return sheet


def _add_total(sheet: Worksheet, table: pd.DataFrame, columns: list[str]) -> None:
    """Total line under a table."""
    row = HEADER_ROW + len(table) + 1
    sheet.cell(row, 1, "Total").font = BOLD
    for column in columns:
        cell = sheet.cell(row, table.columns.get_loc(column) + 1, float(table[column].sum()))
        cell.font, cell.number_format = BOLD, EUR


def _add_backtest_chart(sheet: Worksheet, n_rows: int) -> None:
    """Line chart of the P&L and of the VaR limit, next to the data."""
    chart = LineChart()
    chart.title = "Daily P&L and VaR limit, EUR"
    chart.height, chart.width = 10, 24
    last = HEADER_ROW + n_rows
    data = Reference(sheet, min_col=2, max_col=3, min_row=HEADER_ROW, max_row=last)
    chart.add_data(data, titles_from_data=True)
    for series, color in zip(chart.series, ("A6A6A6", "257DE0"), strict=True):
        series.graphicalProperties.line.solidFill = color
        series.graphicalProperties.line.width = 15000  # EMU, about 1.2 points
        series.smooth = False
    chart.x_axis = DateAxis(crossAx=100)
    chart.x_axis.number_format = "mmm yyyy"
    chart.x_axis.majorTimeUnit = "months"
    chart.x_axis.majorUnit = 3
    chart.x_axis.tickLblPos = "low"
    chart.y_axis.crossAx = 500
    chart.y_axis.number_format = "#,##0"
    chart.x_axis.delete = chart.y_axis.delete = False
    chart.legend.position = "b"
    chart.set_categories(Reference(sheet, min_col=1, min_row=HEADER_ROW + 1, max_row=last))
    sheet.add_chart(chart, "F4")


def _add_recalculation(sheet: Worksheet, n_rows: int, var: float, es: float, level: float) -> None:
    """Live formulas that recompute the historical VaR and ES from the scenarios."""
    pnl = f"$B${HEADER_ROW + 1}:$B${HEADER_ROW + n_rows}"
    sheet["D4"], sheet["E4"], sheet["F4"] = "Independent check", "Python", "Excel formula"
    for cell in sheet["D4:F4"][0]:
        cell.font, cell.fill = HEADER_FONT, HEADER_FILL
    sheet["D5"], sheet["E5"] = "Confidence level", level
    sheet["D6"], sheet["E6"], sheet["F6"] = "VaR (EUR)", var, f"=-PERCENTILE({pnl},1-$E$5)"
    sheet["D7"], sheet["E7"], sheet["F7"] = "ES (EUR)", es, f'=-AVERAGEIF({pnl},"<="&-F6)'
    sheet["E5"].number_format = "0.0%"
    for address in ("E6", "F6", "E7", "F7"):
        sheet[address].number_format = "#,##0.00"
    sheet["D8"] = "Column F is computed by Excel. In Protected View, click Enable Editing first."
    sheet["D8"].font = NOTE
    sheet.column_dimensions["D"].width = 22
    sheet.column_dimensions["E"].width = sheet.column_dimensions["F"].width = 16


def write_report(
    path: Path,
    summary: list[tuple[str, object, str]],
    positions: pd.DataFrame,
    pricing: pd.DataFrame,
    var: pd.DataFrame,
    stress: pd.DataFrame,
    backtest: pd.DataFrame,
    backtest_summary: pd.DataFrame,
    by_period: pd.DataFrame,
    alert: pd.DataFrame,
    sensitivity: pd.DataFrame,
    checks: pd.DataFrame,
    scenarios: pd.DataFrame,
    limit_model: str,
    limit_level: float,
    chart_days: int = 500,
) -> None:
    """Write the workbook. `summary` holds (label, value, number format) lines."""
    book = Workbook()
    front = book.active
    front.title = "Summary"
    front.sheet_view.showGridLines = False
    front["A1"], front["A1"].font = "Market risk report, currency portfolio in EUR", TITLE
    for i, (label, value, number_format) in enumerate(summary, start=3):
        front.cell(i, 1, label).font = BOLD
        cell = front.cell(i, 2, value)
        cell.number_format = number_format
        cell.alignment = Alignment(horizontal="left", wrap_text=True, vertical="top")
    front.column_dimensions["A"].width, front.column_dimensions["B"].width = 44, 90

    sheet = _add_table(
        book,
        "Positions",
        "Positions and Greeks",
        "Greeks in EUR for the whole position. Volatility is a 60-day historical proxy.",
        positions,
    )
    _add_total(sheet, positions, ["Value (EUR)", *positions.columns[-5:]])
    _add_table(
        book,
        "Option prices",
        "Black-Scholes against Monte Carlo",
        "EUR for the whole notional, long position.",
        pricing,
    )
    _add_table(book, "VaR", "One-day VaR and Expected Shortfall", "Losses are positive.", var)
    _add_table(
        book,
        "Stress",
        "Worst past days replayed on the current portfolio",
        "Moves of each currency against the euro on that day.",
        stress,
    )
    _add_table(
        book,
        "Backtest",
        "Backtest of the VaR models",
        "Exception = daily loss larger than the VaR computed the day before.",
        backtest_summary,
    )
    _add_table(
        book,
        "Periods",
        "The same backtest on each half of the period",
        "A model that passes on the whole period can still fail on a part of it.",
        by_period,
    )
    _add_table(
        book,
        "Alert",
        "Exceptions of the limit when the EWMA VaR is above it",
        "Both VaR figures are known the day before the loss.",
        alert,
    )
    _add_table(
        book,
        "Sensitivity",
        "Effect of the estimation window",
        "Same tested days for the three windows.",
        sensitivity,
    )

    limit = f"VaR limit {limit_level:.0%}, {limit_model}"
    hits = exceptions_of(backtest, limit_model, limit_level)
    listing = pd.DataFrame(
        {
            "Date": backtest.index,
            "P&L (EUR)": backtest[PNL].to_numpy(),
            limit: -backtest["var", limit_model, limit_level].to_numpy(),
        }
    )
    exceptions = listing[hits.to_numpy()].assign(
        **{"Loss beyond the limit": lambda t: t[limit] - t["P&L (EUR)"]}
    )
    _add_table(book, "Exceptions", "Days with a loss larger than the VaR", limit, exceptions)
    recent = listing.tail(chart_days)
    sheet = _add_table(
        book, "Backtest data", f"Last {len(recent)} days of the backtest", limit, recent
    )
    _add_backtest_chart(sheet, len(recent))

    sheet = _add_table(
        book,
        "Scenarios",
        "Historical scenarios behind the current VaR",
        "P&L of the current portfolio if the moves of each past day happened again.",
        scenarios,
    )
    line = var[(var["Model"] == "Historical") & (var["Level"] == limit_level)].iloc[0]
    _add_recalculation(sheet, len(scenarios), line["VaR (EUR)"], line["ES (EUR)"], limit_level)
    _add_table(book, "Checks", "Results compared with another method", "", checks)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
