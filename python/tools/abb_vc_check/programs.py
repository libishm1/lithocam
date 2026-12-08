# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The lithocam programs posted for the ABB virtual controller check (IRB 6700-200/2.60, IRC5, RAPID): the studio dome
demo on the IRB 6700 (tests/test_post_gate.py _dome_session) and three short programs (joint moves, linear moves,
I/O and waits). Each is planned and posted through the studio API as a user would; the cell data is the TEST fixture
data of tests/cable_example.py (not a measurement of any cell). The virtual controller has no obstacles, so the plans
are posted with allow_no_collisions (stated in each program's header). The W7 spindle's mass is not known, so the
payload is posted as the writer's PLACEHOLDER (allow_unknown_payload; 0.001 kg, a PLACEHOLDER line in the program)."""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.normpath(os.path.join(HERE, "..", "..", "tests"))
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)

from cable_example import example_cable          # noqa: E402  TEST fixture cell data, labelled as such
from test_studio_api import write_dome_stl       # noqa: E402  the dome part of the studio tests

from lithocam.studio import api, program          # noqa: E402

ROBOT = "irb6700"
PROG = "lc_vccheck"      # the RAPID module name (not 'Main': MODULE Main would clash with PROC main)


def _session():
    s = api.Session(ROBOT, material="granite")
    example_cable(s)
    return s


def _home():
    return np.degrees(program.HOME[ROBOT]).tolist()


def dome():
    """The studio dome demo on the IRB 6700: tool W7, joint move to home, raster finishing of a 60 mm dome at the
    work frame [1.6, 0, 0.3] m, back home."""
    d = tempfile.mkdtemp(prefix="abbvc_dome_")
    stl = os.path.join(d, "dome.stl")
    write_dome_stl(stl)
    s = _session()
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([1.6, 0.0, 0.3])
    s.add_target("approach", joints=_home())
    p = s.program(PROG)
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    p.add("movej", target="approach")
    return s


def joints():
    """Joint moves: home and four joint targets, at three speeds."""
    s = _session()
    h = _home()
    s.add_target("home", joints=h)
    s.add_target("j1", joints=[h[0] + 30, h[1], h[2], h[3], h[4], h[5]])
    s.add_target("j2", joints=[h[0] + 30, h[1] + 20, h[2] - 15, h[3] - 10, h[4] + 20, h[5] + 45])
    s.add_target("j3", joints=[h[0] - 25, h[1] + 10, h[2] + 10, h[3] + 20, h[4] + 30, h[5] - 60])
    s.add_target("j4", joints=[h[0], h[1] + 15, h[2] - 10, h[3], h[4] - 20, h[5] + 90])
    p = s.program(PROG)
    p.add("set_tool", tool="W7")
    p.add("movej", target="home", speed=30.0)
    for t, v in (("j1", 30.0), ("j2", 50.0), ("j3", 50.0), ("j4", 20.0), ("home", 30.0)):
        p.add("movej", target=t, speed=v)
    return s


def linear():
    """Linear moves: a 200 x 150 mm rectangle and a 100 mm drop below a start pose, two with a 20 mm zone."""
    s = _session()
    h = _home()
    s.add_target("home", joints=h)
    start = [h[0] + 20, h[1] + 15, h[2] + 10, h[3] - 15, h[4] + 20, h[5]]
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
    p = s.program(PROG)
    p.add("set_tool", tool="W7")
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
    """I/O and waits: outputs 0 and 1 set and cleared around timed waits, a wait on input 0 for False (no input is
    driven on the virtual controller), joint moves between."""
    s = _session()
    h = _home()
    s.add_target("home", joints=h)
    s.add_target("j1", joints=[h[0] + 20, h[1], h[2], h[3], h[4], h[5]])
    p = s.program(PROG)
    p.add("set_tool", tool="W7")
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


EXAMPLES = os.path.normpath(os.path.join(HERE, "..", "..", "..", "examples"))


def wire_hypar():
    """The shipped wire-saw example on the IRB 6700 (examples/studio/wire_hypar_irb6700.lcs.json, docs/examples/
    wire_hypar_irb6700): the v3 truss bow (98.11 kg, EXAMPLE), one ruled cut of the hypar saddle at 60 mm/min
    (EXAMPLE feed), its EXAMPLE cell values as shipped. Posted as the example posts it (cable_sim_only: SIMULATION
    ONLY), planned without collision checks here (Tesseract is not installed on this machine; nothing is installed)."""
    return api.Session.open(os.path.join(EXAMPLES, "studio", "wire_hypar_irb6700.lcs.json"))


PROGRAMS = {"joints": joints, "linear": linear, "io_waits": io_waits, "dome": dome, "wire_hypar": wire_hypar}


def post(name):
    """(RAPID text, simulate result, session) of program `name`, planned and posted through the studio API."""
    s = PROGRAMS[name]()
    if name == "wire_hypar":
        r = s.simulate("WireCut", collisions=False)
        if not r.ok:
            raise RuntimeError("{}: plan not ok: {}".format(name, r.errors))
        return s.post("WireCut", "rapid", result=r, cable_sim_only=True, allow_no_collisions=True, bundle=False), r, s
    r = s.simulate(PROG)
    if not r.ok:
        raise RuntimeError("{}: plan not ok: {}".format(name, r.errors))
    return s.post(PROG, "rapid", allow_no_collisions=True, allow_unknown_payload=True, bundle=False), r, s
