# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Undo and redo of the program edits of the studio (no Qt here). Design note: outputs/2026-11-23/ui_states/
UNDO_REDO.md; owner ruling of 2026-11-23.

What is undone: the programs of the station, as text (their names, steps, step labels and step parameters, the
tool of a step among them). Adding, deleting, moving, renaming and duplicating steps, changing a step's
parameters or its tool, adding or deleting a program. The rest of the station (cell, part, stock, work frame,
targets, model stack) is not touched by an undo; loading a part or a tool library, opening a station or making a
new one empties both lists (they replace inputs that are not program text).

How: the window tells the stack after an edit (`note`). The stack compares the programs with the text it holds
(`base`); when they differ, the text before the edit goes on the undo list with a name for the edit, in plain
words ("change feed of step 4"). Edits of the same field within FOLD_S seconds fold into one entry (one drag of a
spin box). `undo` and `redo` return the programs to put back; the window rebuilds them and tells its state machine
(states.Event.UNDONE): an undo is an edit, the result is marked as changed and never becomes current again.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import List, Optional, Tuple

LIMIT = 50              # entries on each list
FOLD_S = 1.0            # edits of the same field within this time are one entry


def programs_text(station) -> str:
    """The programs of a station as text. The keys keep their order: program.station_key hashes the station's
    JSON in its own order, so an undo must give back the parameters in the order they had."""
    return json.dumps([asdict(p) for p in station.programs])


def programs_of(text: str) -> list:
    """program.Program objects from `programs_text`."""
    from .program import Program, Step
    return [Program(p["name"], [Step(**s) for s in p["steps"]]) for p in json.loads(text)]


def _title(step: dict) -> str:
    from . import catalog
    if step.get("label"):
        return step["label"]
    spec = catalog.BY_ID.get(step.get("kind", ""))
    return spec.label if spec is not None else str(step.get("kind", "step"))


def _param_label(kind: str, key: str) -> str:
    from . import catalog
    spec = catalog.BY_ID.get(kind)
    for p in (spec.params if spec is not None else ()):
        if p[0] == key:
            return str(p[1]).lower()
    return key.replace("_", " ")


def describe(old_text: str, new_text: str) -> Tuple[str, str]:
    """(name of the edit in plain words, a key that is equal for edits of the same field) from the programs before
    and after it."""
    old, new = json.loads(old_text), json.loads(new_text)
    if len(old) != len(new):
        if len(new) > len(old):
            names = {p["name"] for p in old}
            p = next((p for p in new if p["name"] not in names), new[-1])
            return "add program '{}'".format(p["name"]), "programs"
        names = {p["name"] for p in new}
        p = next((p for p in old if p["name"] not in names), old[-1])
        return "delete program '{}'".format(p["name"]), "programs"
    changed = [k for k, (a, b) in enumerate(zip(old, new)) if a != b]
    if len(changed) != 1:
        return "change the programs", "programs"
    k = changed[0]
    a, b = old[k], new[k]
    if a["name"] != b["name"]:
        return "rename program '{}'".format(a["name"]), "name:{}".format(k)
    sa, sb = a["steps"], b["steps"]
    if len(sb) == len(sa) + 1:
        i = next((i for i in range(len(sa)) if sa[i] != sb[i]), len(sa))
        return "add step {} '{}'".format(i + 1, _title(sb[i])), "steps:{}".format(k)
    if len(sb) == len(sa) - 1:
        i = next((i for i in range(len(sb)) if sa[i] != sb[i]), len(sb))
        return "delete step {} '{}'".format(i + 1, _title(sa[i])), "steps:{}".format(k)
    if len(sa) != len(sb):
        return "change the steps of '{}'".format(b["name"]), "steps:{}".format(k)
    diff = [i for i in range(len(sa)) if sa[i] != sb[i]]
    key_a = sorted(json.dumps(s, sort_keys=True) for s in sa)
    key_b = sorted(json.dumps(s, sort_keys=True) for s in sb)
    if key_a == key_b and len(diff) >= 2:                   # the same steps in another order
        moved = next((sb[i] for i in diff if sa.index(sb[i]) != i), sb[diff[0]])
        return "move step '{}'".format(_title(moved)), "order:{}".format(k)
    if len(diff) != 1:
        return "change the steps of '{}'".format(b["name"]), "steps:{}".format(k)
    i = diff[0]
    x, y = sa[i], sb[i]
    if x.get("label", "") != y.get("label", "") and x["params"] == y["params"]:
        return "rename step {}".format(i + 1), "label:{}:{}".format(k, i)
    keys = sorted(set(x["params"]) | set(y["params"]), key=str)
    diffp = [q for q in keys if x["params"].get(q) != y["params"].get(q)]
    if diffp == ["tool"]:
        return "change tool of step {} to {}".format(i + 1, y["params"].get("tool") or "none"), \
            "tool:{}:{}".format(k, i)
    if len(diffp) == 1:
        return "change {} of step {}".format(_param_label(y["kind"], diffp[0]), i + 1), \
            "param:{}:{}:{}".format(k, i, diffp[0])
    return "change step {}".format(i + 1), "step:{}:{}".format(k, i)


class UndoStack:
    """Two lists of (programs text, name of the edit). `base` is the programs as the stack last saw them."""

    def __init__(self, text: str = ""):
        self.base = text
        self.undo_list: List[Tuple[str, str]] = []
        self.redo_list: List[Tuple[str, str]] = []
        self._fold: Optional[Tuple[str, float]] = None          # (key of the last edit, its time)

    def reset(self, text: str) -> None:
        """A new start (a station opened or made new, a part or tool library loaded): both lists empty."""
        self.base, self.undo_list, self.redo_list, self._fold = text, [], [], None

    def note(self, text: str, now: Optional[float] = None) -> Optional[str]:
        """After an edit: the programs now. Returns the name of the recorded edit, None when nothing changed."""
        if text == self.base:
            return None
        now = time.monotonic() if now is None else now
        name, key = describe(self.base, text)
        if self._fold is not None and self._fold[0] == key and now - self._fold[1] <= FOLD_S and self.undo_list \
                and not self.redo_list:
            self._fold = (key, now)                              # the same field again: one entry
        else:
            self.undo_list.append((self.base, name))
            del self.undo_list[:-LIMIT]
            self._fold = (key, now)
        self.redo_list = []
        self.base = text
        return name

    def can_undo(self) -> bool:
        return bool(self.undo_list)

    def can_redo(self) -> bool:
        return bool(self.redo_list)

    def undo_name(self) -> str:
        return self.undo_list[-1][1] if self.undo_list else ""

    def redo_name(self) -> str:
        return self.redo_list[-1][1] if self.redo_list else ""

    def undo(self) -> Optional[Tuple[str, str]]:
        """(programs text to put back, name of the edit undone), or None."""
        if not self.undo_list:
            return None
        text, name = self.undo_list.pop()
        self.redo_list.append((self.base, name))
        self.base, self._fold = text, None
        return text, name

    def redo(self) -> Optional[Tuple[str, str]]:
        if not self.redo_list:
            return None
        text, name = self.redo_list.pop()
        self.undo_list.append((self.base, name))
        self.base, self._fold = text, None
        return text, name


__all__ = ["UndoStack", "describe", "programs_text", "programs_of", "LIMIT", "FOLD_S"]
