# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Structured progress events of the long operations (no Qt here: worker processes import this module).

A long operation reports through a callback. The old callbacks keep working: `progress(i, n, title)` once per step
(studio.program.expand, modelstack.Evaluator.evaluate) and `progress(text)` (studio.process.process_check). A
`Reporter` is such a callback with one more method, `stage(...)`, for what happens inside a step:

    rep = Reporter(sink)                    # sink(ProgressEvent), called in the reporting thread
    rep(2, 7, "Rough the block")            # step 3 of 7 (the old call)
    rep.stage("links", 312, 1445)           # planning moves between cuts, 312 of 1,445
    rep.stage("solve")                      # no count known: the panel shows a busy bar

Code that reports stages asks for the method with `stage_of(progress)`. With an old callback (a lambda, a bound
`Signal.emit`) it gets a function that does nothing, so stage reports cost one call and nothing is shown.

Counted stage reports are throttled in the Reporter (at most one per `min_interval`, 0.1 s): a loop may report every
item. A step change, a stage change and the last count of a stage always pass. Nothing here reads or writes the
plan: reporting changes no result.

`DurationStore` keeps how long each step took on its last complete run (a small JSON file in the user's folder,
LITHOCAM_PROGRESS_HISTORY names another file, 0 turns it off). The panel shows a time left from it only for steps
that have a stored time (studio.progress_ui).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

# Stage ids and the words the panel shows. Fixed list: a stage id that is not here is shown as "Working".
STAGES: Dict[str, str] = {
    "start": "Starting",
    "window": "Building the window",
    "read": "Reading the part",
    "cell": "Loading the collision cell",
    "toolpath": "Generating the toolpath",
    "solve": "Solving arm positions",
    "collide": "Checking collisions",
    "links": "Planning moves between cuts",
    "write": "Writing the result",
    "stock": "Cutting the stock",
    "forces": "Checking forces and deflection",
    "partcheck": "Checking the strength of the part",
    "model": "Building the part model",
    "mesh": "Building the part mesh",
    "detect": "Detecting edges and faces",
    "work": "Working",
}

# What a counted stage counts (panel text: "312 of 1,445 moves checked").
UNITS: Dict[str, str] = {"links": "checked", "stock": "cuts", "collide": "points", "solve": "points"}

# Link tiers in plain words (lithocam.linkplan: the tier that produced an accepted link).
TIER_WORDS: Dict[int, str] = {1: "direct", 2: "lift and cross", 3: "searched", 4: "around the part", 5: "back away",
                              6: "reused"}


def stage_label(stage: str) -> str:
    return STAGES.get(str(stage or ""), STAGES["work"])


@dataclass
class ProgressEvent:
    """One report. kind "step": step `step` (zero based) of `steps` starts, `title` names it. kind "stage": the
    stage inside the current step, with `done` of `total` when a count is known (None = not known). kind "text": a
    line of text from an old callback."""
    kind: str = "text"
    operation: str = ""
    step: Optional[int] = None
    steps: Optional[int] = None
    title: str = ""
    stage: str = ""
    done: Optional[int] = None
    total: Optional[int] = None
    text: str = ""
    extra: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        d = {"kind": self.kind, "operation": self.operation, "step": self.step, "steps": self.steps,
             "title": self.title, "stage": self.stage, "done": self.done, "total": self.total, "text": self.text}
        d = {k: v for k, v in d.items() if v not in (None, "")}
        if self.extra:
            d["extra"] = dict(self.extra)
        return d


def as_event(x, operation: str = "") -> ProgressEvent:
    """A ProgressEvent from anything a progress callback was ever given: an event, a dict (ProgressEvent.to_dict, a
    worker frame), a string (old text callbacks), or the old (i, n, title) tuple. Unknown input becomes its text."""
    if isinstance(x, ProgressEvent):
        return x
    if isinstance(x, dict):
        def num(k):
            v = x.get(k)
            try:
                return None if v is None else int(v)
            except (TypeError, ValueError):
                return None
        kind = str(x.get("kind") or ("stage" if x.get("stage") else "step" if x.get("steps") else "text"))
        ex = x.get("extra")
        return ProgressEvent(kind, str(x.get("operation") or operation), num("step"), num("steps"),
                             str(x.get("title") or ""), str(x.get("stage") or ""), num("done"), num("total"),
                             str(x.get("text") or ""), dict(ex) if isinstance(ex, dict) else {})
    if isinstance(x, (tuple, list)) and len(x) == 3 and isinstance(x[0], int) and isinstance(x[1], int):
        return ProgressEvent("step", operation, int(x[0]), int(x[1]), str(x[2]))
    return ProgressEvent("text", operation, text="" if x is None else str(x))


def _silent(*_a, **_k) -> None:
    """The stage method of an old callback: nothing is reported."""


def stage_of(progress) -> Callable:
    """`progress.stage` of a Reporter, else a function that does nothing (an old callback, or None)."""
    f = getattr(progress, "stage", None)
    return f if callable(f) else _silent


def count_spans(is_cut) -> int:
    """How many runs of non-cutting moves follow a cut in a move list (is_cut: one bool per move): the number of
    moves between cuts a step has, the total of the "links" stage."""
    return sum(1 for a, b in zip(is_cut, is_cut[1:]) if a and not b)


def tier_counts(spans) -> Dict[str, int]:
    """{tier id as text: links} of planned links [(s, g, result with .tier)] (studio.program._Links.spans)."""
    out: Dict[str, int] = {}
    for sp in spans or ():
        t = str(int(getattr(sp[2], "tier", 0) or 0))
        out[t] = out.get(t, 0) + 1
    return out


class Reporter:
    """A progress callback that also reports stages. Thread: the reporting thread calls `sink`; a Qt sink is a
    signal's emit (queued into the GUI thread). `legacy` gets the arguments of every old call unchanged (the text
    the status bar showed before)."""

    structured = True

    def __init__(self, sink: Callable[[ProgressEvent], None], operation: str = "",
                 legacy: Optional[Callable] = None, min_interval: float = 0.1, clock=time.perf_counter):
        self.sink, self.operation, self.legacy = sink, operation, legacy
        self.min_interval, self.clock = float(min_interval), clock
        self.step_i: Optional[int] = None
        self.steps_n: Optional[int] = None
        self._stage = ""
        self._last = -1e30
        self.sent = 0                 # events given to the sink
        self.dropped = 0              # counted stage reports the throttle held back
        self._tier_state = (None, 0, {})

    def _tiers(self, spans) -> Dict[str, int]:
        """tier_counts of a list that only grows between reports: the links added since the last report are
        counted, not the whole list again."""
        key, n, tally = self._tier_state
        if key != id(spans) or n > len(spans):
            n, tally = 0, {}
        for t, c in tier_counts(spans[n:]).items():
            tally[t] = tally.get(t, 0) + c
        self._tier_state = (id(spans), len(spans), tally)
        return dict(tally)

    def _send(self, ev: ProgressEvent) -> None:
        self.sent += 1
        try:
            self.sink(ev)
        except Exception:   # noqa: BLE001 - a progress sink never breaks the operation it reports
            pass

    def __call__(self, *a) -> None:
        """The old calls: (i, n, title) starts step i of n; (text) is a line of text."""
        if self.legacy is not None:
            try:
                self.legacy(*a)
            except Exception:   # noqa: BLE001
                pass
        if len(a) == 3:
            self.step(a[0], a[1], a[2])
        elif a:
            self._send(ProgressEvent("text", self.operation, text=str(a[0])))

    def step(self, i: int, n: int, title: str = "") -> None:
        self.step_i, self.steps_n, self._stage = int(i), int(n), ""
        self._send(ProgressEvent("step", self.operation, int(i), int(n), str(title)))

    def stage(self, stage: str, done: Optional[int] = None, total: Optional[int] = None, text: str = "",
              step: Optional[int] = None, **extra) -> None:
        """The stage inside the current step. `done` of `total` when counted. `step`: the step the report is about
        (a worker process planning ahead reports steps the operation is not at yet: those are dropped). Extra keys
        go to ProgressEvent.extra; `spans` (planned links) is replaced by their tier counts."""
        if step is not None and self.step_i is not None and int(step) != self.step_i:
            return
        if stage == self._stage and done is not None and (total is None or done < total):
            now = self.clock()
            if now - self._last < self.min_interval:
                self.dropped += 1
                return
            self._last = now
        else:
            self._last = self.clock()
            if stage != self._stage:
                self._tier_state = (None, 0, {})      # a new stage: a new list of links
        self._stage = stage
        if "spans" in extra:
            extra["tiers"] = self._tiers(extra.pop("spans"))
        self._send(ProgressEvent("stage", self.operation, self.step_i, self.steps_n, "", str(stage),
                                 None if done is None else int(done), None if total is None else int(total),
                                 str(text), extra))


class FrameStages:
    """The stage method of a job in a worker process (lithocam.worker.tasks): each report that passes the throttle
    goes to the parent as a progress frame with the keys "stage", "done", "total" and "extra" beside the frame's
    own "step" and "text" (protocol 1, additive: a parent that does not know the keys ignores them)."""

    def __init__(self, progress: Callable, step: int, min_interval: float = 0.1):
        self._rep = Reporter(self._out, min_interval=min_interval)
        self._progress, self._step = progress, int(step)

    def _out(self, ev: ProgressEvent) -> None:
        self._progress(self._step, "worker: step {} {}".format(self._step + 1, stage_label(ev.stage)),
                       stage=ev.stage, done=ev.done, total=ev.total, extra=ev.extra)

    def __call__(self, stage, done=None, total=None, text="", **extra) -> None:
        self._rep.stage(stage, done, total, text, **extra)


def frame_to_stage(report: Callable, frame: Dict[str, object]) -> bool:
    """A worker's progress frame given to a Reporter's stage method. True when the frame was a stage report."""
    st = frame.get("stage")
    if not st or report is None:
        return False
    ex = frame.get("extra")
    report(str(st), frame.get("done"), frame.get("total"), step=frame.get("step"),
           **(ex if isinstance(ex, dict) else {}))
    return True


# ---------------------------------------------------------------- stored step durations (estimates)
def step_key(operation: str, kind: str, params: Optional[dict] = None, context: str = "") -> str:
    """The identity of a step for the stored durations: the operation, the step's kind, its parameters and a
    context text (robot, part size, collision checks). The same step with the same inputs has the same key."""
    try:
        blob = json.dumps(params or {}, sort_keys=True, default=str)
    except (TypeError, ValueError):
        blob = repr(params)
    return hashlib.sha1("\0".join((operation, kind, blob, context)).encode("utf-8")).hexdigest()[:20]


def history_path() -> Optional[Path]:
    """The file of the stored durations, None when turned off (LITHOCAM_PROGRESS_HISTORY=0)."""
    v = os.environ.get("LITHOCAM_PROGRESS_HISTORY", "").strip()
    if v.lower() in ("0", "off", "no", "false"):
        return None
    if v:
        return Path(v).expanduser()
    return Path.home() / ".lithocam" / "progress_durations.json"


class DurationStore:
    """{step key: seconds of its last complete run}. Read on first use, written by save(); a file that cannot be
    read or written is ignored (no estimate is shown then). At most MAX_ROWS rows, the oldest dropped first."""

    MAX_ROWS = 2000

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else None
        self._rows: Optional[Dict[str, float]] = None
        self._dirty = False

    def _load(self) -> Dict[str, float]:
        if self._rows is None:
            self._rows = {}
            if self.path is not None:
                try:
                    d = json.loads(self.path.read_text(encoding="utf-8"))
                    self._rows = {str(k): float(v) for k, v in dict(d.get("seconds", {})).items()}
                except (OSError, ValueError, TypeError, AttributeError):
                    self._rows = {}
        return self._rows

    def get(self, key: str) -> Optional[float]:
        return self._load().get(str(key)) if key else None

    def put(self, key: str, seconds: float) -> None:
        if not key:
            return
        rows = self._load()
        rows.pop(str(key), None)               # the newest row goes last
        rows[str(key)] = round(float(seconds), 3)
        self._dirty = True

    def save(self) -> bool:
        if self.path is None or not self._dirty or self._rows is None:
            return False
        rows = dict(list(self._rows.items())[-self.MAX_ROWS:])
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps({"version": 1, "seconds": rows}, indent=0), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            return False
        self._rows, self._dirty = rows, False
        return True


def default_store() -> DurationStore:
    return DurationStore(history_path())


class NullOperation:
    """The operation of a NullPanel: it takes events and shows nothing."""
    token = ""
    RUNNING, CANCELLING = "running", "cancelling"
    state = "ended"
    version = 0

    def handle(self, _ev) -> bool:
        return False


class NullPanel:
    """What the main window holds until the progress panel is attached (and if it cannot be): the same calls,
    nothing shown."""
    quiet = True

    def begin(self, *_a, **_k) -> NullOperation:
        return NullOperation()

    def on_event(self, _ev) -> None:
        pass

    def end(self, *_a, **_k) -> None:
        pass

    def refresh(self, *_a, **_k) -> None:
        pass


__all__ = ["STAGES", "UNITS", "TIER_WORDS", "ProgressEvent", "Reporter", "FrameStages", "DurationStore", "as_event",
           "NullPanel", "NullOperation",
           "stage_of", "stage_label", "count_spans", "tier_counts", "frame_to_stage", "step_key", "history_path",
           "default_store"]
