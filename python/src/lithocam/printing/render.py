# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Deposition frames for documentation: the beads printed up to each frame time, coloured by layer, the arm as a
line through its link origins and the extruder from the flange to the nozzle tip. Needs matplotlib (and Pillow for
the GIF); neither is a dependency of lithocam.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np


def frames(result, robot, out_dir, n: int = 24, title: str = "", gif: Optional[str] = None, dpi: int = 90,
           elev: float = 22.0, azim: float = -60.0, max_lines: int = 40000) -> List[str]:
    """PNG frames (and a GIF when `gif` is a file name) of a print_ops.PrintResult. Returns the frame paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    tr = result.trace
    W = np.asarray(tr["work"], float)
    tip = np.asarray(tr["tip"], float)
    P = (W[:3, :3] @ (tip.T / 1000.0)).T + W[:3, 3]           # world, m
    t = np.asarray(tr["t"], float)
    kinds = tr["kind"]
    lay = np.asarray(tr["layer"])
    Q = np.asarray(tr["q"], float)
    pr = np.array([k == "print" for k in kinds])
    segs_idx = np.where(pr)[0]
    segs_idx = segs_idx[segs_idx > 0]
    if len(segs_idx) > max_lines:
        segs_idx = segs_idx[np.linspace(0, len(segs_idx) - 1, max_lines).astype(int)]
    nl = max(int(lay.max()) + 1, 1)
    cmap = plt.get_cmap("viridis")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lo = np.minimum(P.min(0), 0.0) - 0.1
    hi = P.max(0) + 0.1
    # include the robot reach in view
    allj = []
    for q in Q[:: max(1, len(Q) // 20)]:
        allj.append(np.array([T[:3, 3] for T in robot.link_transforms(q).values()]))
    J = np.vstack(allj) if allj else np.zeros((1, 3))
    lo, hi = np.minimum(lo, J.min(0)), np.maximum(hi, J.max(0))
    span = float((hi - lo).max())
    c = (lo + hi) / 2
    paths = []
    times = np.linspace(t[pr].min() if pr.any() else 0, t.max(), n)
    for f, tf in enumerate(times):
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
        done = segs_idx[t[segs_idx] <= tf + 1e-9]
        if len(done):
            L = np.stack([P[done - 1], P[done]], 1)
            col = cmap(lay[done] / max(nl - 1, 1))
            ax.add_collection3d(Line3DCollection(L, colors=col, linewidths=1.2))
        k = int(np.searchsorted(t, tf, side="right")) - 1
        k = max(0, min(k, len(Q) - 1))
        tf_ = robot.link_transforms(Q[k])
        pts = np.array([T[:3, 3] for T in tf_.values()])
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", color="#555", ms=3, lw=3)
        Tt = robot.tcp(Q[k])
        fl = Tt @ np.linalg.inv(robot.tcp_offset)
        ax.plot([fl[0, 3], Tt[0, 3]], [fl[1, 3], Tt[1, 3]], [fl[2, 3], Tt[2, 3]], color="#c92a2a", lw=4)
        ax.set_xlim(c[0] - span / 2, c[0] + span / 2)
        ax.set_ylim(c[1] - span / 2, c[1] + span / 2)
        ax.set_zlim(max(lo[2], c[2] - span / 2), max(lo[2], c[2] - span / 2) + span)
        ax.view_init(elev, azim)
        ax.set_xlabel("x m")
        ax.set_ylabel("y m")
        ax.set_zlabel("z m")
        ax.set_title("{}\nt = {:.0f} s, layer {}".format(title, tf, int(lay[k]) + 1 if lay[k] >= 0 else "-"),
                     fontsize=9)
        p = out / "frame_{:03d}.png".format(f)
        fig.savefig(p, dpi=dpi)
        plt.close(fig)
        paths.append(str(p))
    if gif:
        try:
            from PIL import Image
            ims = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in paths]
            ims[0].save(out / gif, save_all=True, append_images=ims[1:], duration=250, loop=0)
        except ImportError:
            pass
    return paths


def save_run(session, program: str, out_dir, name: str, frames_n: int = 24, title: str = "") -> dict:
    """Simulate, post (the cell's dialect) through program.write_checked, check E2 read-back when the extruder is an
    axis, render the frames and write <name>.json (numbers), <name>.<ext> (program) and <name>_layers.png. The
    program of an earlier run is removed first; a new one is written (studio.progwrite) only when both read-backs
    PASS; otherwise info["post"]["refused"] says why and no program file exists."""
    import json
    from .. import post
    from ..studio import print_ops, progwrite, program as prog
    out = Path(out_dir)
    dialect = prog.ROBOTS[session.station.robot][2]
    target = out / (name + post.EXTENSIONS[dialect])
    info = {"name": name, "robot": session.station.robot, "spindle": session.station.spindle}
    res = []
    try:
        out.mkdir(parents=True, exist_ok=True)
        # the program of an earlier run is this function's own output: removed first, so a refused or failed post
        # leaves no program at all; the new one is written only after both read-backs PASS (audit 2026-12-05 round 4)
        if target.exists() or target.is_symlink():
            target.unlink()
        # the simulation too is inside: a crash is a refusal in info, never a raw exception (audit round 5)
        r = session.simulate(program)
        res = print_ops.results(r.expansion)
        info.update({"ok": r.ok, "errors": r.errors, "unreachable": r.unreachable, "samples": r.samples,
                     "max_joint_step_deg": r.max_joint_step_deg, "steps": [x.summary() for x in res],
                     "messages": r.messages})
        if r.errors:
            raise ValueError("not posted, fix first: " + "; ".join(r.errors))
        # the same checked write path as api.Session.post, on this simulation (audit ursim_round4_audit.md: save_run
        # posted native URScript with post.write and a joint read-back only, no line grammar, I/O, Cartesian, motion
        # settings or statement read-back): program.write_checked; a refusal is the refusal here
        recs = [x for x in r.expansion.records if x.kind in ("movej", "movel")]
        info["post"] = {"dialect": dialect, "moves": len(recs),
                        "extruder_commands": sum(1 for x in r.expansion.records if x.kind == "extruder")}
        done = prog.write_checked(session.station, session.robot, r.expansion.records, dialect)
        if len(done.files) > 1:      # this report writes one program file; a paged program is one program folder
            raise ValueError("not posted: the program pages into {} files; save_run writes one file, post it with "
                             "Session.post (one program folder)".format(len(done.files)))
        text = done.text
        info["post"].update({"lines": len(text.splitlines()), "joint_read_back": "PASS",
                             "readback": list(done.readback)})
        want = [x.data.get("e2") for x in recs]
        if any(v is not None for v in want):
            got = post.external_axes(text, dialect, "E2")
            okk = len(got) == len(want) and all((g is None) == (w is None) and (g is None or abs(g - w) < 1e-3)
                                                for g, w in zip(got, want))
            info["post"]["e2_read_back"] = "PASS" if okk else "FAIL"
        fail = [k for k in ("joint_read_back", "e2_read_back") if info["post"].get(k) == "FAIL"]
        if fail:
            raise ValueError("not posted: read-back FAIL ({}); no program was written".format(", ".join(fail)))
        # the one program writer: read back from disk before the file is moved into place
        info["post"]["file"] = progwrite.write_files([(target, text)], name)[0]
    except Exception as e:   # noqa: BLE001 - report why posting was refused (the read-backs stay in the report)
        why = str(e) if isinstance(e, ValueError) else "{}: {}".format(type(e).__name__, e)
        info["post"] = dict(info.get("post") or {"dialect": dialect}, refused=why)
    try:        # the frames and plots document the run; a failure is reported in info, never raised
        for k, x in enumerate(res):
            tag = name if len(res) == 1 else "{}_step{}".format(name, x.step + 1)
            if frames_n > 0:
                frames(x, session.robot, out / (tag + "_frames"), frames_n, title or tag, gif=tag + ".gif")
            layer_plot(x, out / (tag + "_layers.png"), title or tag)
            part_plot(x, out / (tag + "_part.png"), title or tag)
            if x.build is not None:
                info.setdefault("buildability", {})[tag] = {"summary": x.build.summary(), "sources": x.build.sources,
                                                            "notes": x.build.notes, "table": x.build.table()}
    except Exception as e:   # noqa: BLE001
        info["render_failed"] = "{}: {}".format(type(e).__name__, e)
    try:
        (out / (name + ".json")).write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    except Exception as e:   # noqa: BLE001
        info["report_failed"] = "{}: {}".format(type(e).__name__, e)
    return info


def part_plot(result, path, title: str = "", max_lines: int = 60000) -> str:
    """The printed paths of a result, close up (work frame, mm), coloured by layer; nozzle axes of tilted points as
    short ticks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    tr = result.trace
    P = np.asarray(tr["tip"], float)
    lay = np.asarray(tr["layer"])
    pr = np.array([k == "print" for k in tr["kind"]])
    idx = np.where(pr)[0]
    idx = idx[idx > 0]
    if len(idx) > max_lines:
        idx = idx[np.linspace(0, len(idx) - 1, max_lines).astype(int)]
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    nl = max(int(lay.max()) + 1, 1)
    ax.add_collection3d(Line3DCollection(np.stack([P[idx - 1], P[idx]], 1),
                                         colors=plt.get_cmap("viridis")(lay[idx] / max(nl - 1, 1)), linewidths=0.8))
    Q = P[pr]
    lo, hi = Q.min(0), Q.max(0)
    c, span = (lo + hi) / 2, float((hi - lo).max()) or 1.0
    ax.set_xlim(c[0] - span / 2, c[0] + span / 2)
    ax.set_ylim(c[1] - span / 2, c[1] + span / 2)
    ax.set_zlim(lo[2], lo[2] + span)
    ax.set_xlabel("x mm")
    ax.set_ylabel("y mm")
    ax.set_zlabel("z mm")
    ax.set_title(title, fontsize=9)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return str(path)


def layer_plot(result, path, title: str = "") -> str:
    """Utilisation per layer (buildability) or layer times, as a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    b = result.build
    if b is not None and b.rows:
        n = [r.layer for r in b.rows]
        ax.plot(n, [r.U_collapse for r in b.rows], label="plastic collapse")
        if any(r.U_greenhill is not None for r in b.rows):
            ax.plot(n, [r.U_greenhill if r.U_greenhill is not None else np.nan for r in b.rows], label="Greenhill")
        if any(r.U_shell is not None for r in b.rows):
            ax.plot(n, [r.U_shell if r.U_shell is not None else np.nan for r in b.rows], label="local shell")
        ax.axhline(1.0, color="k", lw=0.8, ls="--")
        ax.set_ylabel("utilisation")
        ax.set_xlabel("layers printed")
        ax.legend()
    else:
        ax.plot(range(1, len(result.layer_times_s) + 1), result.layer_times_s)
        ax.set_xlabel("layer")
        ax.set_ylabel("layer time s")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return str(path)
