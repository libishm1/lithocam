# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The Cable allowance group of the Station page (Station.cable_allowance, studio.cell_limits).

Common case: the wrist limit measured on the cell (degrees) and its date. Advanced: axis 5 rows, the five dressing
measurements and the turntable entry. There is no default number: an empty group stays empty and shows red with
"not entered: measure on the cell". An entry is checked with cell_limits.cable_settings before it is saved; a bad one
is refused and the station keeps what it had. A saved entry marks the plan stale through on_change."""
from __future__ import annotations

import datetime
import math

from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QLabel, QLineEdit, QPlainTextEdit,
                               QToolButton, QVBoxLayout, QWidget)

from . import cell_limits, theme

EMPTY_TEXT = "not entered: measure on the cell"
GEOM = (("free_length_m", "Free length L (m)"), ("clamp_distance_m", "Clamp distance D0 (m)"),
        ("forearm_radius_m", "Forearm radius R (m)"), ("pack_radius_m", "Pack radius r (m)"),
        ("bend_height_m", "Bend height h (m)"), ("torsion_deg_per_m", "Torsion rating (deg/m, optional)"))


def mark_unfilled(widget: QWidget, on: bool) -> None:
    """The red not-filled state of a field: a theme-aware border (readable in both looks)."""
    widget.setProperty("notFilled", bool(on))
    if on:
        theme.css(widget, "border: 1px solid {error_border}")
    else:
        theme.css(widget, "")


def _number(what: str, text: str) -> float:
    try:
        v = float(text.strip().replace(",", "."))
    except ValueError:
        raise ValueError("{}: '{}' is not a number".format(what, text.strip())) from None
    if not math.isfinite(v) or v <= 0:
        raise ValueError("{}: must be a finite number over 0".format(what))
    return v


def _date(what: str, text: str) -> str:
    t = text.strip()
    try:
        datetime.date.fromisoformat(t)
    except ValueError:
        raise ValueError("{}: the date must be YYYY-MM-DD".format(what)) from None
    return t


class CablePanel(QGroupBox):
    """Fields bound to station.cable_allowance. commit() reads the fields and saves; it returns the error text
    (nothing is saved) or "" when saved."""

    def __init__(self, station, on_change):
        super().__init__("Cable allowance")
        self.station, self.on_change = station, on_change
        self.setObjectName("cable_group")
        lay = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setObjectName("cable_status")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        form = QFormLayout()
        lay.addLayout(form)
        self.wrist = self._edit("cable_wrist_deg", "wrist limit measured on the cell (deg)")
        self.wrist_date = self._edit("cable_wrist_date", "YYYY-MM-DD")
        form.addRow("Wrist limit (deg)", self.wrist)
        form.addRow("Measured on (date)", self.wrist_date)
        self.toggle = QToolButton()
        self.toggle.setText("Advanced")
        self.toggle.setCheckable(True)
        self.toggle.setObjectName("cable_advanced")
        lay.addWidget(self.toggle)
        self.adv = QWidget()
        self.adv.setVisible(False)
        self.toggle.toggled.connect(self.adv.setVisible)
        al = QFormLayout(self.adv)
        lay.addWidget(self.adv)
        self.rows = QPlainTextEdit()
        self.rows.setObjectName("cable_by_axis5")
        self.rows.setPlaceholderText("by axis 5: one row per line, 'axis 5 deg, limit deg'")
        self.rows.setFixedHeight(60)
        al.addRow("Limit by axis 5", self.rows)
        self.geom = {}
        for k, lab in GEOM:
            self.geom[k] = self._edit("cable_" + k, "")
            al.addRow(lab, self.geom[k])
        self.geom_date = self._edit("cable_geometry_date", "YYYY-MM-DD")
        al.addRow("Dressing measured on (date)", self.geom_date)
        self.has_table = bool(station.turntable)
        self.table_deg = self._edit("cable_table_deg", "")
        self.table_date = self._edit("cable_table_date", "YYYY-MM-DD")
        self.no_cable = QCheckBox("no cable on the table")
        self.no_cable.setObjectName("cable_table_no_cable")
        self.turned_by = QComboBox()
        self.turned_by.setObjectName("cable_table_turned_by")
        self.turned_by.addItem("operator", "operator")
        self.turned_by.addItem("continuous axis", "continuous axis")
        if self.has_table:
            al.addRow("Table limit (deg)", self.table_deg)
            al.addRow("Table measured on (date)", self.table_date)
            al.addRow(self.no_cable)
            al.addRow("Table turned by", self.turned_by)
            self.no_cable.toggled.connect(lambda _: self.commit())
            self.turned_by.currentIndexChanged.connect(lambda _: self.commit())
        self._load(station.cable_allowance or {})
        self.commit(initial=True)

    def _edit(self, name, ph):
        w = QLineEdit()
        w.setObjectName(name)
        w.setPlaceholderText(ph)
        w.editingFinished.connect(self.commit)
        return w

    def _load(self, v: dict) -> None:
        w = v.get("wrist") or {}
        if w.get("measured_deg") is not None:
            self.wrist.setText("{:g}".format(w["measured_deg"]))
        self.wrist_date.setText(str(w.get("date") or ""))
        self.rows.setPlainText("\n".join("{:g}, {:g}".format(a, b) for a, b in (w.get("by_axis5") or [])))
        g = v.get("geometry") or {}
        for k, _ in GEOM:
            if g.get(k) is not None:
                self.geom[k].setText("{:g}".format(g[k]))
        self.geom_date.setText(str(g.get("date") or ""))
        t = v.get("table") or {}
        if t.get("measured_deg") is not None:
            self.table_deg.setText("{:g}".format(t["measured_deg"]))
        self.table_date.setText(str(t.get("date") or ""))
        self.no_cable.setChecked(bool(t.get("no_cable")))
        self.turned_by.setCurrentIndex(max(0, self.turned_by.findData(t.get("turned_by"))))

    def _build(self) -> dict:
        """The cable_allowance dict of the fields; ValueError names the first bad field. Keys other than the three
        sections stay as the station has them."""
        out = {k: v for k, v in (self.station.cable_allowance or {}).items() if k not in ("wrist", "geometry", "table")}
        wd, wdate = self.wrist.text().strip(), self.wrist_date.text().strip()
        rows = [ln for ln in self.rows.toPlainText().splitlines() if ln.strip()]
        wrist = {}
        if wd:
            wrist["measured_deg"] = _number("Wrist limit", wd)
        if rows:
            pairs = []
            for ln in rows:
                parts = ln.replace(";", ",").split(",")
                if len(parts) != 2:
                    raise ValueError("by axis 5: '{}' is not 'axis 5 deg, limit deg'".format(ln.strip()))
                try:
                    a = float(parts[0])
                except ValueError:
                    raise ValueError("by axis 5: '{}' is not a number".format(parts[0].strip())) from None
                if not math.isfinite(a):
                    raise ValueError("by axis 5: axis 5 must be finite")
                pairs.append([a, _number("by axis 5 limit", parts[1])])
            wrist["by_axis5"] = pairs
        if wrist:
            if not wdate:
                raise ValueError("Wrist limit: enter the date it was measured")
            wrist["date"] = _date("Wrist limit", wdate)
            out["wrist"] = wrist
        elif wdate:
            raise ValueError("Wrist limit: enter the measured limit with its date")
        gv = {k: self.geom[k].text().strip() for k, _ in GEOM if self.geom[k].text().strip()}
        if gv:
            g = {}
            for k, lab in GEOM:
                if k in gv:
                    g[k] = _number(lab, gv[k])
            if self.geom_date.text().strip():
                g["date"] = _date("Dressing", self.geom_date.text())
            out["geometry"] = g
        if self.has_table:
            td, tdate = self.table_deg.text().strip(), self.table_date.text().strip()
            if self.no_cable.isChecked():
                out["table"] = {"no_cable": True, "turned_by": self.turned_by.currentData()}
            elif td:
                if not tdate:
                    raise ValueError("Table limit: enter the date it was measured")
                out["table"] = {"measured_deg": _number("Table limit", td), "date": _date("Table limit", tdate)}
        return out

    def commit(self, initial: bool = False) -> str:
        try:
            value = self._build()
            cell_limits.cable_settings(value, has_table=self.has_table)
        except ValueError as e:        # CableInputError is a ValueError too
            self.error = str(e)
            self._show(str(e))
            return self.error
        self.error = ""
        if not initial:
            self.station.cable_allowance = value or None
            self.on_change()
        self._show("")
        return ""

    error = ""

    def entered(self) -> bool:
        return bool(self.station.cable_allowance)

    def reveal(self, name: str, why: str = "", will: bool = False) -> None:
        """Make the field `name` visible (opens Advanced when it is there), mark it red and say why in the status
        line (a refused post); open_fix then puts the focus on it. will=True: the preview post Simulate runs, before
        Post is pressed: "Post will refuse", the same red, and nothing takes the focus."""
        w = self.findChild(QWidget, name)
        if w is None:
            return
        if self.adv.isAncestorOf(w):
            self.toggle.setChecked(True)
        mark_unfilled(w, True)
        if why:
            self.status.setText("<span style='color:{}'>{}</span>".format(
                theme.c("note_error"), ("Post will refuse: " if will else "Post refused: ") + whole_sentence(why)))
            self.status.setProperty("state", "will_refuse" if will else "refused")

    def _show(self, err: str) -> None:
        empty = not self.entered()
        for w in (self.wrist, self.wrist_date):
            mark_unfilled(w, empty)
        if err:
            self.status.setText("<span style='color:{}'>{}</span>".format(theme.c("note_error"), err))
        elif empty:
            self.status.setText("<span style='color:{}'>{}</span>".format(theme.c("note_error"), EMPTY_TEXT))
        else:
            ok = cell_limits.cable_settings(self.station.cable_allowance, has_table=self.has_table)
            self.status.setText("<span style='color:{}'>{}</span>".format(
                theme.c("quiet"), cell_limits.cable_text(ok)))
        self.status.setProperty("state", "error" if err else ("empty" if empty else "filled"))


# The cable refusal of the Post gate (cell_limits.post_refusal) names cell data keys. The dialog says it in the
# words of this group instead; the text with the keys stays in the dialog's details and in the Log. A reason or a
# line not listed here is shown as it is.
PLAIN_WHY = {
    "no cable allowance is entered for the wrist (the plan used a simulation placeholder)":
        "The wrist cable limit is not entered for this cell. The plan used a simulation placeholder.",
    "no cable allowance is entered for the turntable":
        "The turntable cable limit is not entered for this cell.",
    "no torsion rating is entered for the dressing's cable (no default is assumed)":
        "The torsion rating of the dressing's cable is not entered. No default is assumed.",
}
PLAIN_ENTER = dict(zip(cell_limits.TO_ENTER, (
    "the wrist limit measured on the cell and the date it was measured (or, under Advanced, a limit for each axis 5 "
    "angle and the date), or",
    "under Advanced, the five dressing measurements (free length L, clamp distance D0, forearm radius R, pack radius "
    "r, bend height h) and the torsion rating from the cable's data sheet, and",
    "for a turntable: the table limit measured on the cell and its date, or tick \"no cable on the table\" and say "
    "who turns it (the operator or a continuous axis).")))
ENTER_HEAD = ". Enter in the cell data:"


FIELD_BELOW = "Enter it in the red field below."


def whole_sentence(why: str) -> str:
    """The first line of a refusal for the group's status line as whole sentences (UI skills test F5, audit
    2026-12-06: it ended in "Enter in the cell data:", a list header with its list in the Log only). Every reason is
    kept word for word; a closing list header gives way to FIELD_BELOW (the field reveal marks red). A text without
    a list header comes back as it is."""
    t = " ".join(str(why).split())
    if not t.endswith(":"):
        return t
    k = t.rfind(". ")
    return (t[:k + 1] if k > 0 else t[:-1] + ".") + " " + FIELD_BELOW


def plain_refusal(text: str) -> str:
    """The cable refusal `text` (without "not posted: ") in plain sentences, every reason and every choice kept.
    A text of another form comes back unchanged."""
    lines = text.split("\n")
    head = lines[0]
    if not head.endswith(ENTER_HEAD):
        return text
    whys = head[:-len(ENTER_HEAD)].split("; ")
    whys[0] = whys[0][:1].lower() + whys[0][1:]
    out = [" ".join(PLAIN_WHY.get(w, w[:1].upper() + w[1:] + ".") for w in whys),
           "Posting for the machine is refused.", "", "Enter in Cable allowance on the Station page:"]
    out += ["  - " + PLAIN_ENTER.get(ln.strip(), ln.strip()) for ln in lines[1:] if ln.strip()]
    return "\n".join(out)


def add_group(props, st, on_change) -> CablePanel:
    """Add the group to the Properties form (props.form)."""
    p = CablePanel(st, on_change)
    props.form.addRow(p)
    return p
