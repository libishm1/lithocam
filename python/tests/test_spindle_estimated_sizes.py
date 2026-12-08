"""The cm_pds and hx3c presets are labelled from data sheets, but their body sizes are estimated (the sources give no
dimensions). Owner rule: spindle example sizes block machine posts; so these presets count as example sizes (red,
blocking) until the user enters or confirms the sizes with a source; SIMULATION ONLY posts still work."""
import pytest

from lithocam.studio import cell_setup as CS
from lithocam.studio import program, spindles


@pytest.mark.parametrize("robot, key", [("ur10e", "cm_pds"), ("kr120", "hx3c")])
def test_an_estimated_preset_is_example_sizes_and_blocks_only_machine_posts(robot, key):
    assert "estimated" in spindles.PRESETS[key].source
    st = program.Station(robot=robot, spindle=key)               # chosen by the user, sizes as the preset's
    it = next(i for i in CS.checklist(st) if i.key == "spindle")
    assert it.state == CS.EXAMPLE and it.blocks
    why, place, _, sim = CS.gate(st, sim_ok=False)
    assert why and "Spindle" in why and place == ("cell", {"item": next(
        i.key for i in CS.checklist(st) if i.blocks)})
    why_s, _, _, sim_s = CS.gate(st, sim_ok=True)
    assert why_s is None and any("spindle" in s for s in sim_s)  # SIMULATION ONLY still posts, naming the spindle


@pytest.mark.parametrize("robot, key", [("ur10e", "cm_pds"), ("kr120", "hx3c")])
def test_the_sizes_confirmed_with_a_source_are_ready(robot, key):
    d = spindles.to_dict(spindles.PRESETS[key])
    d["source"] = "measured on the cell, 2026-12-06 (TEST fixture)"
    st = program.Station(robot=robot, spindle=d)
    it = next(i for i in CS.checklist(st) if i.key == "spindle")
    assert it.state == CS.READY and not it.blocks


def test_planted_fault_a_source_saying_estimated_is_not_ready():
    d = spindles.to_dict(spindles.PRESETS["hx3c"])
    d["source"] = "data sheet; body sizes estimated"
    it = next(i for i in CS.checklist(program.Station(robot="kr120", spindle=d)) if i.key == "spindle")
    assert it.state == CS.EXAMPLE
