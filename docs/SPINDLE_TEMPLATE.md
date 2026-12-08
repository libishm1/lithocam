# Describe your own milling head (spindle template)

lithocam needs the size of the head on the robot flange. It uses the sizes for collision checks and for the tool
point (TCP). This page shows how to describe a typical milling head in one small file.

Every number in the template is an EXAMPLE. lithocam does not know your head. Replace each number from your data
sheet. Until you do, Studio and Session.post block machine posts. Simulation posts still work and carry the words
EXAMPLE VALUES. The save_run printing helper skips this gate (a known gap): do not use it for machine programs.

## The files

- `examples/spindles/my_spindle.json`: the template. Copy it and edit your copy.
- `examples/spindles/my_spindle.commented.jsonc`: the same file with a short note on every line. JSON has no
  comments, so lithocam cannot read this one directly. Read it, then edit your copy of the plain file.

## Which number is which

![Side view of the spindle template, every number named](images/spindle_template.png)

The picture shows the head from the side. The robot flange is at the top. All lengths are in mm. The figure is made by
`docs/images/make_spindle_template_figure.py` from the template file.

## A filled example

This is the template as shipped. The values are round example numbers, not a real product.

```json
{
  "id": "my_spindle",
  "name": "EXAMPLE milling head (replace with your head)",
  "plate_thickness": 15.0,
  "plate_diameter": 90.0,
  "body_diameter": 75.0,
  "body_length": 200.0,
  "nose_diameter": 40.0,
  "nose_length": 30.0,
  "axis_offset": [0.0, 0.0],
  "collet": "ER20",
  "max_collet_mm": 13.0,
  "max_rpm": 0.0,
  "power_w": 0.0,
  "mass_kg": 0.0,
  "control": "EXAMPLE: write how the robot program starts it (digital output, analog speed, URCap, VFD)",
  "source": "EXAMPLE: every value in this file is an example. Replace each one from your spindle data sheet, then write the data sheet name, its date and who measured here."
}
```

| Field | Unit | What it is | Where to get it |
|---|---|---|---|
| `id` | text | Short name, no spaces. | You choose it. |
| `name` | text | The name shown in the studio. | You choose it. |
| `plate_thickness` | mm | Adapter plate between the robot flange and the spindle body. | Measure it, or the plate drawing. |
| `plate_diameter` | mm | Width of that plate. | Measure it. |
| `body_diameter` | mm | Widest part of the spindle body. | Data sheet drawing, or measure it. |
| `body_length` | mm | Body length from the plate to the start of the nose. | Data sheet drawing, or measure it. |
| `nose_diameter` | mm | Width of the collet nut at the tool end. | Measure it. |
| `nose_length` | mm | Length of the nose, up to the collet face. | Measure it. |
| `axis_offset` | mm | Spindle axis from the flange axis, x then y. `[0, 0]` means centred. | Measure it. |
| `collet` | text | Collet type. Text only. | Data sheet. |
| `max_collet_mm` | mm | Largest shank the collet takes. | Collet data sheet. |
| `max_rpm` | rpm | Maximum speed. 0 means not stated. | Data sheet. |
| `power_w` | W | Power. 0 means not stated. | Data sheet. |
| `mass_kg` | kg | Mass of the whole head. 0 means not stated. | Data sheet, or weigh it. |
| `control` | text | How the robot program starts and sets the speed. | Your cell wiring. |
| `source` | text | Where your numbers come from. | You write it. |

The tool point is the cutter tip. lithocam finds it as plate thickness, plus body length, plus nose length, plus the
cutter stickout from the tool table. The sum of the first three is the gauge in the picture. A wrong number here moves
the tool point, so measure with care.

lithocam never invents a speed, a power or a mass. Left at 0, they count as not stated. A robot post that needs the
mass will ask for it.

## Make it yours

1. Copy `my_spindle.json` to a new name and open it in a text editor.
2. Replace every number from your data sheet or from a measurement.
3. Replace `name`, `control` and `source` with your own text. Write the data sheet name, its date and who measured.
   Take the word EXAMPLE out of `source` only when every number is yours.
4. Put the object in your station file as the `spindle` entry, or load it in Python with
   `lithocam.studio.spindles.from_dict(json.load(open("my_spindle.json")))`.

## Why machine posts stay blocked

The cell checklist treats a spindle as EXAMPLE while its `source` contains the word example or estimated (in any
letter case), or is empty. The spindle sizes feed the collision checks, so lithocam does not let example sizes reach a machine. The
test `python/tests/test_spindle_template.py` checks that the shipped template loads, passes the existing checks and is
refused by the machine post gate.

## What the template leaves out

Side-mounted spindles, angle heads, centre of gravity and the mass of each body have their own fields in
`lithocam.studio.spindles.Spindle`. They are not in this template. A right-angle head or a side mount needs more care.
Start from the template, then see the presets in `python/src/lithocam/studio/spindles.py` for how those are written.