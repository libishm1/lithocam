# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Write the corpus STEP files with the kernel (run once; the files are committed):

- box_10x20x30_inch.step, box_10x20x30_m.step: one box of 10 x 20 x 30 mm, written in inches and in metres;
- asm_mirror.step: an assembly of a block, a pin and a mirrored block (x -> 50 - x);
- sheet_with_hole.step: the top face of a 100 x 100 plate with a 40 mm hole, as an open sheet.

    PYTHONPATH=python/src python python/tests/data/brep_corpus/make_files.py
"""
from pathlib import Path

from lithocam import brep

HERE = Path(__file__).resolve().parent


def main():
    b = brep.connect("direct")
    box = b.make("box", size=[10, 20, 30])
    for unit, tag in (("inch", "inch"), ("m", "m")):
        print(b.write_step(box.doc, str(HERE / "box_10x20x30_{}.step".format(tag)), unit=unit))
    pin = b.make("cylinder", radius=4, height=40, origin=[5, 10, -5])
    mirror = [[-1, 0, 0, 50], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    print(b.write_assembly(str(HERE / "asm_mirror.step"), [
        {"doc": box.doc, "name": "block"},
        {"doc": pin.doc, "name": "pin", "matrix": [[1, 0, 0, 30], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
        {"doc": box.doc, "name": "block_mirror", "matrix": mirror}]))
    plate = b.make("box", size=[100, 100, 10])
    hole = b.make("cylinder", radius=20, height=30, origin=[50, 50, -10])
    sheet = b.extract_faces(b.boolean("difference", plate.doc, hole.doc).doc, "normal:0,0,1")
    print(b.write_step(sheet.doc, str(HERE / "sheet_with_hole.step")))


if __name__ == "__main__":
    main()
