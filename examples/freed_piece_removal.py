# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Freed-piece removal with the UR10e with RG6 gripper, for URSim only (hardware dormant).

    python examples/freed_piece_removal.py OUT_DIR [--tcp-mm 241] [--friction MU]

A 200 x 120 x 60 mm granite block (SdfStock, 4 mm grid) gets a vertical wire cut at x = 120 mm (2.5 mm wire radius).
lithocam.offcut finds the freed piece and its mass (2700 kg/m3, an example density); lithocam.pickup ranks grasps on
it with the anchored stock as the obstacle (the fingers cannot enter the kerf), plans the pick and the place 300 mm
to the side on the UR10e, and writes OUT_DIR/remove_pieces.script (gripper commands as cell I/O placeholders, the
OnRobot URCap call as a comment; only when the grasp and waypoint checks pass and the program reads back equal to
the records, program.write_checked) and OUT_DIR/remove_pieces_moveit.yaml (poses for MoveIt 2 / Pilz). The TCP is a cell
value: 241 mm is the UR-10e_RG6_stacking cell's; the OnRobot default single TCP is 278.6 mm (docs/PICKUP.md).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python" / "src"))


def checked_script(recs, robot, plan_ok: bool):
    """(URScript text, "") after the read-back passed, or ("", the reason): a pick with a failed grasp check or
    waypoint is not posted, and the program is written by program.write_checked (joints and Cartesian targets read
    back against the records, joint limits; the gripper commands as cell I/O placeholders). Owner rule C3: no
    runnable file without a passed read-back."""
    from lithocam import pickup
    from lithocam.studio import program
    if not plan_ok:
        return "", "the best grasp or a waypoint failed its check (see above); the poses are in the YAML for review"
    # an example posts SIMULATION ONLY (owner 2026-12-06: EXAMPLE values never satisfy a machine post; this station
    # has no entered joint or tool acceleration): the program name carries _SIMONLY and the header says why
    from lithocam import post
    recs = list(recs)
    if recs and recs[0].kind == "start" and not str(recs[0].data.get("name", "")).endswith("_SIMONLY"):
        recs[0] = post.Rec("start", dict(recs[0].data, name=str(recs[0].data.get("name", "program")) + "_SIMONLY"))
        recs.insert(1, post.Rec("comment", {"text": "SIMULATION ONLY - NOT FOR MACHINING - example program: the "
                                                    "joint and tool accelerations are EXAMPLE values"}))
    try:
        done = program.write_checked(program.Station(robot="ur10e"), robot, list(recs), "urscript",
                                     gripper_call=pickup.GRIPPER_CALL, base_frame=program.CONTROLLER_BASE["ur10e"])
    except program.PostRefused as e:
        return "", str(e)
    except Exception as e:      # noqa: BLE001 - a crash of the gate or the writer is a refusal (round 8)
        return "", "not posted: {}: {}".format(type(e).__name__, e)
    return done.text, ""


def save_script(script, text: str, why: str) -> str:
    """Write the checked script through the one program writer (studio.progwrite: read back before it is moved into
    place, audit 2026-12-05 round 4) unless `why` refuses it. Returns the refusal, "" when written."""
    from lithocam.studio import program, progwrite
    if why:
        return why
    try:
        progwrite.write_files([(script, text)], "remove_pieces")
    except program.PostRefused as e:
        return str(e)
    except Exception as e:      # noqa: BLE001 - never a raw exception (round 8)
        return "not posted: {}: {}".format(type(e).__name__, e)
    return ""


def post_script(script, text: str, why: str) -> str:
    """Save the checked script (save_script), or on a refusal remove an older run's script so that none is left
    beside the reason. Returns the refusal, "" when written; never raises (round 8: the older script was unlinked
    outside any boundary, a read-only one raised PermissionError)."""
    why = save_script(script, text, why)
    if why:
        try:
            if Path(script).exists():
                Path(script).unlink()
        except Exception as e:      # noqa: BLE001
            why += " An older {} could not be removed ({}: {}); delete it by hand: it is not this run's " \
                   "program.".format(Path(script).name, type(e).__name__, e)
    return why


def main():
    from lithocam import offcut, pickup
    from lithocam.sdfstock import SdfStock
    from lithocam.studio import program
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--tcp-mm", type=float, default=241.0)
    ap.add_argument("--friction", type=float, default=None, help="pad-on-stone friction (no sourced default)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    st = SdfStock.from_box([0, 0, 0], [200, 120, 60], 4.0)
    st.cut_wire([120, -20, -20], [120, -20, 90], [120, 140, -20], [120, 140, 90], 2.5)
    pieces = offcut.analyse(st, support=0.0, density=2700.0, gap_mm=12.0)
    print("\n".join(p.summary() for p in pieces))
    piece = pieces[0]
    occ = offcut.Occupancy.of(st)
    solid = np.argwhere(occ.solid)
    pts = occ.points(solid)
    mine = {tuple(np.round(p, 6)) for p in piece.points}
    others = np.array([p for p in pts if tuple(np.round(p, 6)) not in mine])
    grasps = pickup.grasp_candidates(piece, obstacles=others, friction=a.friction, yaw_step_deg=15.0)
    for g in grasps[:4]:
        print("yaw {:5.1f} deg: width {:.1f} mm, ok {}, {}".format(g.yaw_deg, g.width_mm, g.ok,
                                                                 {k: v for k, v in g.checks.items() if k.endswith("ok")}))
    best = grasps[0]
    if not best.ok:
        print("no grasp passes every check; writing the best one for review")
    robot = program.load_robot("ur10e")
    tcp = pickup.tcp_transform(a.tcp_mm)
    robot.tcp_offset = tcp
    work = np.eye(4)
    work[:3, 3] = [0.55, -0.10, 0.0]
    plan = pickup.plan_removal(best, [60.0, -300.0, 0.0], work, robot, q0=program.HOME["ur10e"])
    print("waypoints:", [(w.name, w.ok) for w in plan.waypoints], plan.messages)
    recs = pickup.records([plan], tcp)
    script = out / "remove_pieces.script"
    text, why = checked_script(recs, robot, best.ok and all(w.ok for w in plan.waypoints))
    why = post_script(script, text, why)    # an older run's program is never left beside a refused one
    if why:
        print("NOT POSTED, no remove_pieces.script:", why)
    (out / "remove_pieces_moveit.yaml").write_text(pickup.moveit_yaml([plan], tcp), encoding="utf-8")
    (out / "remove_pieces.json").write_text(json.dumps({"piece": piece.summary(), "grasp": {
        "yaw_deg": best.yaw_deg, "width_mm": best.width_mm, "open_mm": best.open_mm,
        "checks": best.checks}}, indent=1, default=str), encoding="utf-8")
    print("wrote", *([script] if script.exists() else []), out / "remove_pieces_moveit.yaml")


if __name__ == "__main__":
    main()
