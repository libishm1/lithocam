# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Split at configuration change (owner 2026-12-06, a scope exception of plans/PLAN_TOOL_UPRIGHT_LINKS_2026-12-05.md).
No Qt.

A program runs in one arm configuration (the post validator refuses any configuration change in a transit). When the
cuts of a job need more than one, the user may ask for the job to be planned as one program per configuration:
Program.split_at_config_change = True, an explicit option, never automatic and never silent. Without it the job is
refused with the suggestion to split.

How: the job is planned once as it stands with every step on its own configuration (or the one the step pins with its
"program_configuration"). The milling steps' cut samples give each step its configuration (a step that needs two is
refused: a step is never cut apart). Consecutive steps of one configuration form one program, in cut order; the steps
between two of them go with the later one. Each program:
  - is pinned to its configuration (link_planning program_configuration), starts and ends at the home of that
    configuration (Station.homes, else Station.home when it is in that configuration; a missing one is refused with
    the field named) and keeps the tool and the setup in force before its first step;
  - carries the operator transfer as comments at its start and end (which program next, which home, spindle
    stopped), and the setup sheet lists them (studio.sheet);
  - passes the post validator on its own: no configuration change inside it.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional

import numpy as np

TRANSFER_TAG = "TRANSFER"
CONTEXT_KINDS = ("set_tool", "tool_change", "setup")      # the state a program needs from the steps before it


class SplitRefused(ValueError):
    """The job cannot be planned as it stands or split (the text says why and which field to fill)."""


def _free_station(station, code=None):
    from .arm_config import KEY
    st = copy.deepcopy(station)
    st.link_planning = dict(getattr(station, "link_planning", None) or {}, **{KEY: "free" if code is None else int(code)})
    return st


def step_codes(robot, program, ex) -> Dict[int, List[int]]:
    """Per milling step with cut samples: the arm configurations (closed-form codes) its cut samples use."""
    from .arm_config import _codes, cut_samples
    return {i: sorted({int(c) for c in _codes(robot, Q)}) for i, Q in cut_samples(program, ex).items()}


def _joints_code(robot, deg) -> int:
    from .posture import classify_code
    return int(classify_code(robot, np.radians(np.asarray(deg, float))[None])[0])


def groups_of(codes: Dict[int, List[int]]) -> List[tuple]:
    """[(code, [step indices])] of consecutive milling steps on one configuration, in program order."""
    out: List[tuple] = []
    for i in sorted(codes):
        c = codes[i][0]
        if out and out[-1][0] == c:
            out[-1][1].append(i)
        else:
            out.append((c, [i]))
    return out


def split(station, robot, program, tools, part=None, q0=None, backend=None, plan: bool = True) -> dict:
    """The job as one program per arm configuration (module text). Returns {"programs": [Program], "codes": [code],
    "homes": [joints rad], "transfers": [text], "expansions": [Expansion] (plan=True)}. A job on one configuration
    returns itself. Raises SplitRefused: a step that needs two configurations, the option not set, a home missing,
    a split program that still changes its configuration."""
    from .link_limits import CONFIG_SPLIT
    from .program import Program, Step, expand
    from .post_validator import transit_config_changes
    from .arm_config import KEY, name
    ex0 = expand(_free_station(station), robot, program, tools, part, q0=q0, backend=backend)
    codes = step_codes(robot, program, ex0)
    mixed = {i: c for i, c in codes.items() if len(c) > 1 or c[0] < 0}
    if mixed:
        i, c = next(iter(sorted(mixed.items())))
        raise SplitRefused("step {} cuts in {} configurations ({}): a step is never cut apart; pin it to one "
                           "(its program_configuration) or split the step".format(
                               i + 1, len(c), ", ".join(name(robot, x) if x >= 0 else "not known" for x in c)))
    gs = groups_of(codes)
    if len({c for c, _ in gs}) <= 1:
        # round 6: one cut configuration, but a move of the job (a movej to a pose of another configuration) may
        # still change it: refused like any other configuration change, never returned as a plan
        bad = transit_config_changes(station, ex0.records, robot, tools)
        if bad:
            raise SplitRefused("not planned: program {} changes its arm configuration in a transit (record {}) "
                               "while its cuts use one: move it within that configuration".format(program.name,
                                                                                                 bad[0]))
        return {"programs": [program], "codes": [gs[0][0]] if gs else [], "homes": [], "transfers": [],
                "expansions": [ex0] if plan else []}
    if getattr(program, "split_at_config_change", False) is not True:
        raise SplitRefused("not planned: " + CONFIG_SPLIT.format("the cuts of program {} need {} arm configurations "
                                                                  "({})".format(program.name, len(gs), ", ".join(
                                                                      name(robot, c) for c, _ in gs))) +
                           " (Program.split_at_config_change, an explicit option)")
    homes = []
    for c, _ in gs:
        h = station.home_for(robot, c)
        if h is None:
            raise SplitRefused("not planned: no home for {} (Station.homes[\"{}\"] joints_deg, entered or taught; no "
                               "default): each split program starts and ends at a home in its own "
                               "configuration".format(name(robot, c), c))
        homes.append(h)
    names = ["{}_{}".format(program.name, g + 1) for g in range(len(gs))]
    starts = [0] + [gs[g][1][-1] + 1 for g in range(len(gs) - 1)]
    ends = [s - 1 for s in starts[1:]] + [len(program.steps) - 1]
    progs, transfers = [], []

    def hdeg(h):
        return "[" + ", ".join("{:.3f}".format(math.degrees(float(v))) for v in h) + "] deg"
    for g, (c, idx) in enumerate(gs):
        # by index (round 6: program.steps.index(s) found the first equal step, so a repeated set_tool sorted before
        # the setup it followed)
        before = [(j, s) for j, s in enumerate(program.steps[:starts[g]]) if s.kind in CONTEXT_KINDS]
        ctx = []
        for kind in CONTEXT_KINDS:          # the last of each kind in force before the program's first step
            last = next(((j, s) for j, s in reversed(before) if s.kind == kind), None)
            if last is not None:
                ctx.append(last)
        ctx = [s for _, s in sorted(ctx, key=lambda js: js[0])]
        body = []
        for j in range(starts[g], ends[g] + 1):
            s = program.steps[j]
            if s.kind == "movej" and s.params.get("joints") is not None and \
                    _joints_code(robot, s.params["joints"]) != c:
                continue                    # a move to a pose of another configuration (the job's own home moves)
            p = dict(s.params)
            if j in codes:
                p[KEY] = int(c)
            body.append(Step(s.kind, p))
        home = Step("movej", {"joints": [math.degrees(float(v)) for v in homes[g]]})
        # the way out: the spindle stopped and run down before the move to the home and the TRANSFER comment
        # (round 6: both ran with the spindle on, the stop came after the comment that said it was stopped)
        home_out = Step("movej", dict(home.params, spindle_stop=True))
        t_in = ("{}: program {} of {} ({}): start at the home of {} {} with the spindle stopped{}".format(
            TRANSFER_TAG, names[g], len(gs), name(robot, c), name(robot, c), hdeg(homes[g]),
            "" if g == 0 else "; the program before it is {}".format(names[g - 1])))
        t_out = ("{}: end of {} at the home of {}{}".format(
            TRANSFER_TAG, names[g], name(robot, c),
            "; spindle stopped, the operator moves the robot to the home of {} {} and starts {}".format(
                name(robot, gs[g + 1][0]), hdeg(homes[g + 1]), names[g + 1]) if g + 1 < len(gs) else
            "; the job ends here"))
        transfers += [t_in, t_out]
        # the tool (and setup) steps that open the body run before the move to the home (round 6: the home move ran
        # before the first tool record, with no TCP for the post validator to read)
        lead = []
        while body and body[0].kind in CONTEXT_KINDS:
            lead.append(body.pop(0))
        steps = [Step("comment", {"text": t_in})] + [Step(s.kind, dict(s.params)) for s in ctx] + lead + [home] + \
            body + [home_out, Step("comment", {"text": t_out})]
        progs.append(Program(names[g], steps))
    out = {"programs": progs, "codes": [c for c, _ in gs], "homes": homes, "transfers": transfers, "expansions": []}
    if plan:
        for g, (pg, c) in enumerate(zip(progs, out["codes"])):
            ex = expand(_free_station(station, c), robot, pg, tools, part, q0=homes[g], backend=backend)
            # planned on a copy holding the configuration: the key of the station as entered goes with it, for the
            # post gate's check that the plan is of this station and this program (merge with dev/paged-posts,
            # 2026-12-06). Inside the loop: every program's plan (the merge fix fc4d94a had dedented this block, so
            # only the last plan was kept and paired with the first program)
            from .program import station_key
            if ex is not None and ex.key:
                ex.source_key = station_key(station, pg, bool(ex.collisions))
            bad = transit_config_changes(station, ex.records, robot, tools)
            if bad:
                raise SplitRefused("not planned: program {} still changes its arm configuration (record {})".format(
                    pg.name, bad[0]))
            out["expansions"].append(ex)
    return out
