# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""UI journeys: drive the real studio window through its own methods and actions, step by step, and check what the
user would see after each step.

    python -m tools.ui_journeys run --out DIR [--visible] [--only a,b,c | --only ex:dome,op:drill]
                                    [--size 1366x768] [--theme dark|light] [--heavy] [--timeout S]

Journeys (journeys.py):
    a  ex:<name>     each example of the Examples menu: open, generate, simulate, play to the end, stock and
                     leftover map, setup sheet, post (refusal path, then SIMULATION ONLY), save and reopen
    b  op:<id>       each of the 73 operations: added from the Operations panel to a new program on a fitting
                     station, its parameter page, Generate, the Problems panel, the "Off" state where it does not fit
    c  menu:<cat>    each of the 10 operation categories: its toolbar menu opens and lists its operations

Each step records a PNG (a window grab; an offscreen grab is NOT visual evidence and is marked so), the log lines
it added, its timing, and the automatic checks of checks.py. record.py writes the JSON and Markdown record and the
contact sheet. Nothing in lithocam is changed: the harness only calls what a user's click or key calls.
"""

__all__ = ["checks", "driver", "journeys", "record"]
