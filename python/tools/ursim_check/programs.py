# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The lithocam programs posted for the URSim check (UR10e, URScript): the studio dome demo and three short programs
(joint moves, linear moves, I/O and waits). Each is planned and posted through the studio API as a user would; the
cell data is the labelled EXAMPLE data of tests/cable_example.py (EXAMPLE values, not a measurement of any cell).
No obstacles exist in URSim, so the plans are posted with allow_no_collisions (stated in each program's header)."""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.normpath(os.path.join(HERE, "..", "..", "tests"))
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)

from cable_example import example_cable          # noqa: E402  EXAMPLE cell data, labelled as such
from test_studio_api import write_dome_stl       # noqa: E402  the dome part of the studio tests

from lithocam.studio import api, program          # noqa: E402

ROBOT = "ur10e"    # run_check.py --robot sets it: ur10e, ur20 or ur30 (URSim ROBOT_MODEL UR10, UR20, UR30)
# dome work frame (m, robot base frame) per robot; the UR20 and UR30 frames: see the URSim record of 2026-12-07
DOME_FRAME = {"ur10e": [0.55, 0.15, 0.05], "ur20": [0.55, 0.15, 0.05], "ur30": [0.55, 0.15, 0.05]}


def _session():
    s = api.Session(ROBOT, material="granite")
    example_cable(s)
    return s


def _home():
    return np.degrees(program.HOME[ROBOT]).tolist()


def dome():
    """The studio dome demo: tool W7, joint move to home, raster finishing of a 60 mm dome, back home."""
    d = tempfile.mkdtemp(prefix="ursim_dome_")
    stl = os.path.join(d, "dome.stl")
    write_dome_stl(stl)
    s = _session()
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame(DOME_FRAME[ROBOT])
    s.add_target("approach", joints=_home())
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    p.add("movej", target="approach")
    return s


def joints():
    """Joint moves: home and four joint targets, at two speeds."""
    s = _session()
    h = _home()
    s.add_target("home", joints=h)
    s.add_target("j1", joints=[h[0] + 30, h[1], h[2], h[3], h[4], h[5]])
    s.add_target("j2", joints=[h[0] + 30, h[1] - 20, h[2] + 25, h[3] - 10, h[4], h[5] + 45])
    s.add_target("j3", joints=[h[0] - 25, h[1] - 10, h[2] + 15, h[3] + 20, h[4] + 30, h[5] - 60])
    s.add_target("j4", joints=[h[0], h[1] + 10, h[2] - 10, h[3], h[4] - 20, h[5] + 90])
    p = s.program("Main")
    p.add("set_tool", tool="W7")       # the post gate needs a tool record (TCP) before the first motion
    p.add("movej", target="home", speed=30.0)
    for t, v in (("j1", 30.0), ("j2", 50.0), ("j3", 50.0), ("j4", 20.0), ("home", 30.0)):
        p.add("movej", target=t, speed=v)
    return s


def linear():
    """Linear moves: a 200 x 150 mm rectangle and a 100 mm drop below a start pose, two with a blend radius."""
    s = _session()
    h = _home()
    s.add_target("home", joints=h)
    start = [h[0] + 20, h[1] - 15, h[2] + 30, h[3] - 15, h[4], h[5]]
    st = s.add_target("start", joints=start)
    T0 = np.asarray(st["pose"], float)

    def off(name, dx, dy, dz):
        T = T0.copy()
        T[:3, 3] += [dx, dy, dz]
        s.add_target(name, pose=T.tolist())

    off("a", 0.20, 0.0, 0.0)
    off("b", 0.20, 0.15, 0.0)
    off("c", 0.0, 0.15, 0.0)
    off("down", 0.0, 0.0, -0.10)
    p = s.program("Main")
    p.add("set_tool", tool="W7")       # the post gate needs a tool record (TCP) before the first motion
    p.add("movej", target="home", speed=30.0)
    p.add("movej", target="start", speed=30.0)
    p.add("movel", target="a", speed=100.0, blend=0.0)
    p.add("movel", target="b", speed=100.0, blend=20.0)
    p.add("movel", target="c", speed=150.0, blend=20.0)
    p.add("movel", target="start", speed=100.0, blend=0.0)
    p.add("movel", target="down", speed=50.0, blend=0.0)
    p.add("movel", target="start", speed=50.0, blend=0.0)
    p.add("movej", target="home", speed=30.0)
    return s


def io_waits():
    """I/O and waits: outputs 0 and 1 set and cleared around timed waits, a wait on input 0 for False (URSim's
    inputs read False; no input is driven), joint moves between."""
    s = _session()
    h = _home()
    s.add_target("home", joints=h)
    s.add_target("j1", joints=[h[0] + 20, h[1], h[2], h[3], h[4], h[5]])
    p = s.program("Main")
    p.add("set_tool", tool="W7")       # the post gate needs a tool record (TCP) before the first motion
    p.add("movej", target="home", speed=30.0)
    p.add("io", mode="set", port=0, value=True)
    p.add("pause", seconds=0.5)
    p.add("io", mode="set", port=0, value=False)
    p.add("io", mode="wait", port=0, value=False)
    p.add("movej", target="j1", speed=30.0)
    p.add("io", mode="set", port=1, value=True)
    p.add("pause", seconds=1.0)
    p.add("io", mode="set", port=1, value=False)
    p.add("movej", target="home", speed=30.0)
    return s


PROGRAMS = {"dome": dome, "joints": joints, "linear": linear, "io_waits": io_waits}


def post(name):
    """(URScript text, simulate result) of program `name`, planned and posted through the studio API."""
    s = PROGRAMS[name]()
    r = s.simulate("Main")
    if not r.ok:
        raise RuntimeError("{}: plan not ok: {}".format(name, r.errors))
    # SIMULATION ONLY (owner decision 2026-12-06: EXAMPLE cell values never satisfy a machine post)
    return s.post("Main", "urscript", allow_no_collisions=True, sim_only=True), r
