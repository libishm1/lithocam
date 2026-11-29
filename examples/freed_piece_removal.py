# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Freed-piece removal with the UR10e with RG6 gripper, for URSim only (hardware dormant).

    python examples/freed_piece_removal.py OUT_DIR [--tcp-mm 241] [--friction MU]

A 200 x 120 x 60 mm granite block (SdfStock, 4 mm grid) gets a vertical wire cut at x = 120 mm (2.5 mm wire radius).
lithocam.offcut finds the freed piece and its mass (2700 kg/m3, an example density); lithocam.pickup ranks grasps on
it with the anchored stock as the obstacle (the fingers cannot enter the kerf), plans the pick and the place 300 mm
to the side on the UR10e, and writes OUT_DIR/remove_pieces.script (gripper commands as cell I/O placeholders, the
OnRobot URCap call as a comment) and OUT_DIR/remove_pieces_moveit.yaml (poses for MoveIt 2 / Pilz). The TCP is a cell
value: 241 mm is the UR-10e_RG6_stacking cell's; the OnRobot default single TCP is 278.6 mm (docs/PICKUP.md).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python" / "src"))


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
    (out / "remove_pieces.script").write_text(pickup.urscript(recs, program.CONTROLLER_BASE["ur10e"]),
                                              encoding="utf-8")
    (out / "remove_pieces_moveit.yaml").write_text(pickup.moveit_yaml([plan], tcp), encoding="utf-8")
    (out / "remove_pieces.json").write_text(json.dumps({"piece": piece.summary(), "grasp": {
        "yaw_deg": best.yaw_deg, "width_mm": best.width_mm, "open_mm": best.open_mm,
        "checks": best.checks}}, indent=1, default=str), encoding="utf-8")
    print("wrote", out / "remove_pieces.script", out / "remove_pieces_moveit.yaml")


if __name__ == "__main__":
    main()
