"""Draw docs/images/spindle_template.png: which number of my_spindle.json is which (side view, flange at the top)."""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

d = json.load(open(sys.argv[1], encoding="utf-8"))
t, pd_, bd, bl, nd, nl = (d[k] for k in ("plate_thickness", "plate_diameter", "body_diameter", "body_length",
                                         "nose_diameter", "nose_length"))
fig, ax = plt.subplots(figsize=(9, 7), dpi=130)
z = 0.0                                   # z grows down, away from the robot flange
parts = [("plate", pd_, t, "#c9d3dd"), ("body", bd, bl, "#a9bccd"), ("nose", nd, nl, "#8aa3bb")]
tops = {}
for name, w, ln, c in parts:
    ax.add_patch(Rectangle((-w / 2, z), w, ln, fc=c, ec="black", lw=1.2))
    tops[name] = z
    z += ln
tip = z + 25
ax.add_patch(Rectangle((-5, z), 10, 25, fc="#e0b050", ec="black", lw=1.0))
ax.plot([-pd_ / 2 - 15, pd_ / 2 + 15], [0, 0], color="black", lw=3)
ax.text(0, -8, "robot flange face (z = 0)", ha="center", va="bottom", fontsize=10)
ax.plot([0, 0], [-4, tip + 18], ls="-.", color="gray", lw=0.8)
ax.text(-4, tip + 20, "spindle axis", fontsize=8, color="gray", va="top", ha="right")


def dim_v(x, z0, z1, label, side=1):
    ax.annotate("", xy=(x, z0), xytext=(x, z1), arrowprops=dict(arrowstyle="<->", lw=1.1, color="#b00020"))
    ax.text(x + side * 6, (z0 + z1) / 2, label, color="#b00020", fontsize=9.5, va="center",
            ha="left" if side > 0 else "right")


def dim_h(zz, x0, x1, label, outside=True):
    ax.annotate("", xy=(x0, zz), xytext=(x1, zz), arrowprops=dict(arrowstyle="<->", lw=1.1, color="#0b5cad"))
    if outside:                              # label left of the part, in line with the arrow
        ax.text(x0 - 6, zz, label, color="#0b5cad", fontsize=9.5, ha="right", va="center")
    else:                                    # label above the arrow, on the part
        ax.text((x0 + x1) / 2, zz - 4, label, color="#0b5cad", fontsize=9.5, ha="center", va="bottom")


R = 215
dim_v(-R, tops["plate"], tops["body"], 'plate_thickness = {:g}'.format(t), -1)
dim_v(-R + 0, tops["body"], tops["nose"], 'body_length = {:g}'.format(bl), -1)
dim_v(-R, tops["nose"], tops["nose"] + nl, 'nose_length = {:g}'.format(nl), -1)
dim_v(R, 0, tops["nose"] + nl, "gauge = plate_thickness + body_length\n+ nose_length = {:g}".format(t + bl + nl), 1)
dim_h(tops["plate"] + t / 2, -pd_ / 2, pd_ / 2, "plate_diameter = {:g}".format(pd_))
dim_h(tops["body"] + bl / 2, -bd / 2, bd / 2, "body_diameter = {:g}".format(bd), outside=False)
dim_h(tops["nose"] + nl / 2, -nd / 2, nd / 2, "nose_diameter = {:g}".format(nd))
ax.annotate("collet face\n(collet = {}, takes up to\nmax_collet_mm = {:g})".format(d["collet"], d["max_collet_mm"]),
            xy=(nd / 2, z), xytext=(R - 150, z + 45), fontsize=9, arrowprops=dict(arrowstyle="->"), ha="left")
ax.annotate("cutter: not in this file.\nIts stickout comes from the tool table.", xy=(5, z + 14),
            xytext=(-R + 20, z + 70), fontsize=9, arrowprops=dict(arrowstyle="->"))
ax.text(-R - 20, tip + 95, "axis_offset = [{:g}, {:g}] mm: spindle axis from the flange axis (x, y); not drawn".format(
    *d["axis_offset"]), fontsize=8.5, color="#333333", ha="left")
ax.text(-R - 20, tip + 112, "max_rpm, power_w, mass_kg = 0 means not stated: enter them from your data sheet", fontsize=8.5,
        color="#333333", ha="left")
ax.set_xlim(-R - 40, R + 170)
ax.set_ylim(tip + 125, -40)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("my_spindle.json: side view, all lengths in mm. EXAMPLE values: replace each from your data sheet",
             fontsize=10.5)
fig.savefig(sys.argv[2], bbox_inches="tight", facecolor="white")