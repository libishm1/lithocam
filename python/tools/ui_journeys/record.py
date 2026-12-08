# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The record of a journey run (V20 UI behaviour) and its contact sheets.

    run.json            everything: environment, journeys, steps, findings, dialogs, notes
    V20_ui_journeys.md  the validation record: release and commit, OS, screen, per journey PASS / FAIL with its
                        failing checks, the matrix per family, the defects counted over the run
    contact_*.png       thumbnails of the step PNGs, 48 a page, drawn with QPainter (no other dependency)
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import subprocess
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import List

FAMILY = OrderedDict([("a", "examples"), ("b", "operations"), ("c", "category menus")])


def environment(visible: bool, size, theme: str) -> dict:
    from PySide6 import __version__ as pyside
    from PySide6.QtWidgets import QApplication
    import lithocam
    repo = Path(lithocam.__file__).resolve().parents[3]
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=20).stdout.strip()
        branch = subprocess.run(["git", "-C", str(repo), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                                text=True, timeout=20).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "python/src"],
                                    capture_output=True, text=True, timeout=20).stdout.strip())
    except Exception:   # noqa: BLE001
        commit, branch, dirty = "?", "?", None
    scr = QApplication.primaryScreen()
    g = scr.geometry() if scr is not None else None
    return OrderedDict([
        ("date", _dt.datetime.now().isoformat(timespec="seconds")),
        ("release", getattr(lithocam, "__version__", "?")), ("commit", commit), ("branch", branch),
        ("src_modified", dirty), ("repo", str(repo)),
        ("os", platform.platform()), ("python", sys.version.split()[0]), ("pyside6", pyside),
        ("qpa", QApplication.platformName()), ("visible", visible),
        ("screen", "{} x {} at {:.2f} dpr".format(g.width(), g.height(), scr.devicePixelRatio()) if g else "?"),
        ("window_size", "{} x {}".format(*size)), ("theme", theme),
        ("core", os.environ.get("LITHOCAM_CORE", "")), ("workers", os.environ.get("LITHOCAM_WORKERS", "")),
        ("plan_cache", os.environ.get("LITHOCAM_PLAN_CACHE", "")),
        ("visual_evidence", "yes (screen grabs)" if visible else "NO: offscreen grabs, widgets only, not visual "
                                                                   "evidence"),
    ])


def matrix(journeys: List[dict]) -> dict:
    out = OrderedDict()
    for fam in FAMILY:
        js = [j for j in journeys if j["family"] == fam]
        if js:
            c = Counter(j["status"] for j in js)
            out[fam] = {"PASS": c.get("PASS", 0), "FAIL": c.get("FAIL", 0), "SKIP": c.get("SKIP", 0),
                        "total": len(js)}
    return out


def failing_checks(j: dict) -> List[str]:
    c = Counter()
    for s in j["steps"]:
        for f in s["findings"]:
            c[f["check"]] += 1
        if s["status"] == "ERROR":
            c["step error"] += 1
    return ["{} x{}".format(k, v) if v > 1 else k for k, v in c.most_common()]


def defects(journeys: List[dict]) -> List[dict]:
    """Findings grouped by (check, where, detail without numbers): how many journeys and steps show each."""
    import re
    groups = OrderedDict()
    for j in journeys:
        for s in j["steps"]:
            for f in s["findings"]:
                key = (f["check"], f["where"], re.sub(r"\d+(\.\d+)?", "#", f["detail"]))
                g = groups.setdefault(key, {"check": f["check"], "where": f["where"], "detail": f["detail"],
                                            "journeys": set(), "steps": 0, "first": "{} / {}".format(j["id"],
                                                                                                    s["step"]),
                                            "png": s.get("png")})
                g["journeys"].add(j["id"])
                g["steps"] += 1
    out = sorted(groups.values(), key=lambda g: (-len(g["journeys"]), -g["steps"]))
    for g in out:
        g["journeys"] = sorted(g["journeys"])
    return out


def write(out: Path, env: dict, journeys: List[dict]) -> dict:
    out = Path(out)
    m = matrix(journeys)
    d = defects(journeys)
    data = {"environment": env, "matrix": m, "journeys": journeys,
            "defects": [dict(g, journeys=list(g["journeys"])) for g in d]}
    (out / "run.json").write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    L = ["# V20 UI behaviour: studio journeys", ""]
    L += ["| field | value |", "|---|---|"] + ["| {} | {} |".format(k, v) for k, v in env.items()] + [""]
    L += ["## Matrix", "", "| family | PASS | FAIL | SKIP | total |", "|---|---|---|---|---|"]
    for fam, c in m.items():
        L.append("| {} {} | {} | {} | {} | {} |".format(fam, FAMILY[fam], c["PASS"], c["FAIL"], c["SKIP"], c["total"]))
    L += ["", "## Journeys", "", "| journey | status | s | failing checks | notes |", "|---|---|---|---|---|"]
    for j in journeys:
        note = ""
        for s in j["steps"]:
            n = s.get("notes") or {}
            if s["step"] == "generate" and "outcome" in n:
                note = "generate: " + str(n["outcome"])
            if s["status"] == "SKIP" and "skipped" in n and not note:
                note = n["skipped"][:80]
            if s["step"] == "operations card" and n.get("state", "").startswith("Off"):
                note = (note + "; " if note else "") + n["state"][:80]
        L.append("| {} | {} | {:.0f} | {} | {} |".format(j["id"], j["status"], j["seconds"],
                                                          ", ".join(failing_checks(j)) or "", note.replace("|", "/")))
    L += ["", "## Defects (grouped)", "", "| # | check | where | detail | journeys | steps | first |",
          "|---|---|---|---|---|---|---|"]
    for k, g in enumerate(d[:60], 1):
        L.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            k, g["check"], g["where"].replace("|", "/"), g["detail"].replace("|", "/"), len(g["journeys"]),
            g["steps"], g["first"]))
    L += ["", "PNGs: png/. Contact sheets: contact_<family>_<page>.png. Data: run.json."]
    if not env.get("visible"):
        L += ["", "Offscreen run: the PNGs are widget grabs (the 3D view is empty). They are NOT visual evidence."]
    (out / "V20_ui_journeys.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return data


def contact_sheets(out: Path, journeys: List[dict], per_page: int = 48, cols: int = 6, thumb=(300, 170),
                   visible: bool = True) -> List[str]:
    """Thumbnails of every step PNG, grouped by family, with the journey, the step and its status."""
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter
    out = Path(out)
    colours = {"PASS": "#1b7f3b", "FAIL": "#b3261e", "ERROR": "#b3261e", "SKIP": "#6b6b6b"}
    written = []
    for fam in FAMILY:
        items = [(j["id"], s["step"], s["status"], s["png"]) for j in journeys if j["family"] == fam
                 for s in j["steps"] if s.get("png")]
        for page in range(0, len(items), per_page):
            chunk = items[page:page + per_page]
            rows = (len(chunk) + cols - 1) // cols
            tw, th = thumb
            cap = 34
            head = 30
            img = QImage(cols * (tw + 8) + 8, head + rows * (th + cap + 8) + 8, QImage.Format_RGB32)
            img.fill(QColor("#ffffff"))
            p = QPainter(img)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            f = QFont("Segoe UI", 9)
            p.setFont(f)
            p.setPen(QColor("#000000"))
            p.drawText(QRect(8, 4, img.width() - 16, head - 6), Qt.AlignLeft | Qt.AlignVCenter,
                       "lithocam UI journeys, family {} ({}), page {}{}".format(
                           fam, FAMILY[fam], page // per_page + 1, "" if visible else
                           "  [offscreen: widget grabs, not visual evidence]"))
            for k, (jid, step, status, png) in enumerate(chunk):
                x = 8 + (k % cols) * (tw + 8)
                y = head + (k // cols) * (th + cap + 8)
                src = QImage(str(out / "png" / png))
                if not src.isNull():
                    sc = src.scaled(tw, th, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    p.drawImage(x + (tw - sc.width()) // 2, y, sc)
                p.setPen(QColor(colours.get(status, "#000000")))
                p.drawRect(x - 1, y - 1, tw + 1, th + 1)
                p.drawText(QRect(x, y + th + 2, tw, cap - 2), Qt.AlignLeft | Qt.TextWordWrap,
                           "{} {}: {}".format(status, jid, step))
            p.end()
            name = "contact_{}_{:02d}.png".format(fam, page // per_page + 1)
            img.save(str(out / name))
            written.append(name)
    return written


__all__ = ["environment", "matrix", "defects", "write", "contact_sheets", "failing_checks"]
