# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The UI journey harness (tools/ui_journeys), offscreen: the clipped-text check fires on a label that is too
narrow and not on a wrapped one that has the room; the contrast numbers are WCAG's; the record has its fields; a
tiny journey runs end to end on the real studio window."""
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # python/: tools.ui_journeys

from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget  # noqa: E402

from tools.ui_journeys import checks, record  # noqa: E402

TEXT = "Generate refused: the selection 'rim edges' does not resolve on this part"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _shown(widget, w=400, h=200):
    widget.resize(w, h)
    widget.show()
    QApplication.processEvents()
    return widget


def test_clipped_label_fires_on_narrow_not_on_wrapped(app):
    host = QWidget()
    lay = QVBoxLayout(host)
    narrow = QLabel(TEXT)
    narrow.setFixedWidth(80)
    wrapped = QLabel(TEXT)
    wrapped.setWordWrap(True)
    wrapped.setFixedWidth(160)
    wrapped.setMinimumHeight(wrapped.heightForWidth(160))
    lay.addWidget(narrow)
    lay.addWidget(wrapped)
    _shown(host, 400, 300)
    assert checks.label_clipped(narrow) and "wide" in checks.label_clipped(narrow)
    assert checks.label_clipped(wrapped) is None
    found = checks.clipped_text(host)
    assert len([f for f in found if f["check"] == "clipped_text"]) == 1 and "wide" in found[0]["detail"]
    # a wrapped label held too low fires on its height
    low = QLabel(TEXT)
    low.setWordWrap(True)
    low.setFixedSize(160, 14)
    _shown(low, 160, 14)
    assert "high" in (checks.label_clipped(low) or "")
    host.close()
    low.close()


def test_rich_and_elided_text(app):
    rich = _shown(QLabel("<b>Check</b> <span style='color:#888888'>5. Material and feeds</span>"), 400, 30)
    assert checks.label_clipped(rich) is None
    rich.setFixedWidth(40)
    QApplication.processEvents()
    assert checks.label_clipped(rich)
    el = _shown(QLabel("Post is off: there is no result yet. Generate fir…"), 600, 30)
    assert "elided" in checks.label_clipped(el)
    rich.close()
    el.close()


def test_contrast_numbers(app):
    assert checks.contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)
    assert checks.contrast_ratio("#ffffff", "#ffffff") == pytest.approx(1.0)
    assert checks.contrast_ratio("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)     # WCAG's grey example
    assert checks.contrast_ratio("#767676", "#ffffff") == pytest.approx(4.54, abs=0.01)
    assert checks.contrast_ratio("#2b2d31", "#efefef") == checks.contrast_ratio("#efefef", "#2b2d31")
    host = QWidget()
    host.setStyleSheet("background: #ffffff")
    host.setAutoFillBackground(True)
    lay = QVBoxLayout(host)
    faint, dark = QLabel("faint words"), QLabel("dark words")
    faint.setStyleSheet("color: #aaaaaa")
    dark.setStyleSheet("color: #000000")
    lay.addWidget(faint)
    lay.addWidget(dark)
    _shown(host, 300, 100)
    found = checks.contrast(host)
    assert any("faint words" in f["where"] and "2.32:1" in f["detail"] for f in found), found
    assert not any("dark words" in f["where"] for f in found)
    rich = QLabel("ok <span style='color:#dddddd'>pale</span>")
    rich.setStyleSheet("color: #000000")
    lay.addWidget(rich)
    QApplication.processEvents()
    assert any("rich #dddddd" in f["detail"] for f in checks.contrast(host))
    host.close()


def test_record_format(tmp_path, app):
    from PySide6.QtGui import QColor, QImage
    (tmp_path / "png").mkdir()
    img = QImage(64, 40, QImage.Format_RGB32)
    img.fill(QColor("#336699"))
    img.save(str(tmp_path / "png" / "s.png"))
    step = {"step": "generate", "status": "FAIL", "seconds": 1.0, "png": "s.png", "notes": {"outcome": "failed"},
            "findings": [{"check": "clipped_text", "where": "QLabel", "detail": "needs 90 px wide, has 80"}]}
    js = [{"id": "op:drill", "family": "b", "title": "Drill", "status": "FAIL", "seconds": 2.0, "steps": [step]},
          {"id": "menu:Holes", "family": "c", "title": "Holes", "status": "PASS", "seconds": 1.0,
           "steps": [dict(step, status="PASS", findings=[])]}]
    env = {"release": "0.1.0a2", "commit": "abc1234", "os": "Windows", "screen": "1366 x 768", "visible": False}
    data = record.write(tmp_path, env, js)
    d = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert set(d) == {"environment", "matrix", "journeys", "defects"}
    assert d["matrix"] == {"b": {"PASS": 0, "FAIL": 1, "SKIP": 0, "total": 1},
                           "c": {"PASS": 1, "FAIL": 0, "SKIP": 0, "total": 1}}
    assert d["defects"][0]["check"] == "clipped_text" and d["defects"][0]["journeys"] == ["op:drill"]
    md = (tmp_path / "V20_ui_journeys.md").read_text(encoding="utf-8")
    for want in ("| commit | abc1234 |", "| os | Windows |", "| screen | 1366 x 768 |", "| b operations | 0 | 1 | 0 | 1 |",
                 "| op:drill | FAIL | 2 | clipped_text | generate: failed |", "NOT visual evidence"):
        assert want in md, want
    sheets = record.contact_sheets(tmp_path, js, visible=False)
    assert sheets == ["contact_b_01.png", "contact_c_01.png"]
    assert not QImage(str(tmp_path / sheets[0])).isNull()
    assert data["matrix"]["b"]["FAIL"] == 1


def test_tiny_journey_end_to_end(tmp_path, app):
    try:
        from lithocam.studio.core import lc  # noqa: F401
    except ImportError:
        pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE")
    from lithocam.studio import app as A
    from tools.ui_journeys import journeys as J
    w = A.Studio()
    w.ask_before_discard = False
    w.show()
    w.resize(1366, 768)
    ctx = J.Ctx(app, w, tmp_path, False, (1366, 768), 120)
    try:
        j = J.select(J.menu_journeys(), "menu:Holes")[0]
        rec = J.run_journey(ctx, j)
    finally:
        ctx.close()
        w.close()
    assert [s["step"] for s in rec["steps"]] == ["station", "toolbar menu", "panel badge"]
    assert all(s["status"] in ("PASS", "FAIL") for s in rec["steps"]), [s.get("error") for s in rec["steps"]]
    assert "Drill" in rec["steps"][1]["notes"]["items"] and rec["steps"][1]["notes"]["missing"] == []
    assert "drill" in rec["steps"][2]["notes"]["shown"]
    for s in rec["steps"]:
        assert s["png"] and (tmp_path / "png" / s["png"]).exists() and s["visual_evidence"] is False
        assert all({"check", "where", "detail"} <= set(f) for f in s["findings"])
