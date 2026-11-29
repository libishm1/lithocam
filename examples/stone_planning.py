# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Stone planning on synthetic data (docs/STONE_PLANNING.md): joint sets from a jointed cloud, a fracture-avoiding
block pattern, a fracture-following wire sequence, a slab plan, nesting parts on a slab, and a freed-piece check.
All inputs are generated here; no field data. Friction and sizes are EXAMPLE values.

    python examples/stone_planning.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from lithocam.stoneplan import blockcut, equilibrium, guillotine, joints, orientation, slabs  # noqa: E402


def main():
    # 1. joint sets of a synthetic cloud: two sets, 60/090 and 30/270 (dip / dip direction)
    cloud = joints.synthetic_jointed_cloud(((60.0, 90.0), (30.0, 270.0)), size=500.0, spacing=150.0, density=12.0)
    js = joints.joint_sets(cloud)
    print(js.summary())

    # 2. kinematic screen of those sets against a cut face 70/090 (joint friction 30 deg: an example value)
    ks = orientation.kinematic_screen([s.dip for s in js.sets], [s.dipdir for s in js.sets], 70.0, 90.0, 30.0)
    print("kinematically feasible failure modes:", ks["feasible"])

    # 3. BlockCutOpt + RecoveryCascade in a 6 x 4 x 0.6 m bench (mm), joints of the steep recovered set every 2 m
    area = (0.0, 0.0, 0.0, 6000.0, 4000.0, 600.0)
    steep = max(js.sets, key=lambda s: s.dip)
    F = np.concatenate([blockcut.plane_fracture(area, (x, 2000.0, 300.0),
                                                orientation.normal_from_dip_dipdir(steep.dip, steep.dipdir))
                        for x in (1000.0, 3000.0, 5000.0)])
    o = blockcut.BlockCutOptions(1200, 900, 600, 8, 0.0, math.radians(90), math.radians(10), 200, 100, 200, 100)
    r = blockcut.solve(area, F, o)
    print("blocks: {} intact, recovery {:.1f} % at yaw {:.0f} deg".format(r.intact, r.recovery_percent, r.psi_deg))
    c = blockcut.run_cascade(area, F, [blockcut.ScaleSpec(o, 0.0),
                                       blockcut.ScaleSpec(blockcut.BlockCutOptions(
                                           600, 450, 600, 8, 0.0, math.radians(90), math.radians(30), 0, 1, 0, 1),
                                           600 * 450 * 600.0)])
    print("cascade: tiers {}, recovery {:.1%}".format([t.count for t in c.tiers], c.recovery_fraction))

    # 4. fracture-following staged guillotine under one dipping bed
    bench = (0.0, 0.0, 0.0, 6000.0, 4000.0, 3000.0)
    g = guillotine.pack_guillotine(bench, [guillotine.plane_surface(bench, 1600.0, 6.0, 120.0)],
                                   1200.0, 900.0, 600.0, 8.0, slab_grid_res=14)
    print("guillotine: {} blocks in {} slabs, recovery {:.1%}, separable {:.2f}".format(
        g.block_count, len(g.slabs), g.recovery_fraction, g.min_separable_fraction))

    # 5. slabs from a block with one near-vertical joint parallel to x faces
    blk = slabs.Slab.box(0, 0, 0, 3000, 1500, 1200)
    sp = slabs.pick_slab_plan(blk, [slabs.FracturePlane.of((1500, 750, 600), (1, 0, 0))], slabs.three_axis_plans(30, 5))
    print("slab plan: axis {}, {} slabs, yield {:.2f}".format(sp.plan.axis, sp.slab_count, sp.yield_fraction))

    # 6. nest parts on a slab with a defect (needs pyclipper)
    try:
        from lithocam.stoneplan import nest
        sheet = [(0, 0), (1600, 0), (1600, 900), (0, 900)]
        parts = [nest.Part([(0, 0), (w, 0), (w, h), (0, h)]) for w, h in ((500, 400), (400, 400), (600, 300), (300, 200))]
        n = nest.pack(sheet, parts, [[(700, 400), (800, 400), (800, 500), (700, 500)]], spacing=5.0)
        print("nest: {} of {} parts, density {:.2f}, valid {}".format(n.placed, len(parts), n.density, n.valid))
    except ImportError as e:
        print("nest skipped:", e)

    # 7. freed pieces (m): one on its whole base, one whose support ends short of its centre of mass
    #    (mu = 0.5 is an EXAMPLE value, not stone data)
    piece = equilibrium.box_tris(0, 0, 0, 0.4, 0.3, 0.2)
    for x0 in (0.0, 0.25):
        sup = [np.array([(x0, 0, 0), (0.4, 0, 0), (0.4, 0.3, 0), (x0, 0.3, 0)])]
        print("freed piece on support from x = {} m: {}".format(x0, equilibrium.resting_piece(piece, sup, mu=0.5).message))


if __name__ == "__main__":
    main()
