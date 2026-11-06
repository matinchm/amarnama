"""Template context shared by all workspace pages: the tab bar and the Variables sidebar."""

from app.analysis.descriptives import profile
from app.charts.charts import bar_chart, histogram
from app.core.formatting import fmt_percent
from app.datasets.dependencies import Workspace
from app.datasets.typing import TYPE_OVERRIDES

SIDEBAR_TABS = {"overview", "data"}            # the sidebar opens by default here; analysis tabs get full width


def sidebar(ws: Workspace, selected: str | None = None) -> dict:
    data = ws.data
    column = data.column(selected) or next((c for c in data.columns if c.type != "id"), data.columns[0])
    prof = profile(data, column)
    chart = ""
    if prof["kind"] == "numeric" and column.type == "numeric":
        chart = histogram(prof["values"], column.name)
    elif prof["kind"] == "categorical":
        chart = bar_chart([{"label": i["label"], "value": i["value"], "text": f"{i['value']} ({fmt_percent(round(100 * i['share']))})"} for i in prof["items"]], label_width=100)
    return {"columns": data.columns, "selected": column, "profile": prof, "profile_chart": chart, "type_overrides": TYPE_OVERRIDES}


def workspace(ws: Workspace, tab: str, selected: str | None = None) -> dict:
    return {
        "ws": ws, "project": ws.project, "dataset": ws.dataset, "data": ws.data, "tab": tab,
        "sidebar": sidebar(ws, selected), "sidebar_open": tab in SIDEBAR_TABS,
    }
