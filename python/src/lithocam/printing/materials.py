# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Concrete rows ported from the author's earlier 3DCP simulation kit, relicensed under Apache-2.0 by the author.
"""Print materials: sourced rows only. A quantity without a row is a required input of the step.

Classes
  concrete   EXAMPLE cement mortars EX-A to EX-D (round example proportions, not from any paper or lab), each
             running on a literature prior until measured (`ACTIVE`, `MEASURED`). The prior is the Eindhoven printable mortar:
             E(t), fc(t), rho, phi with DOIs (`PRIORS`).
  earth      printed cob/earth rows from a literature corpus (full-text reads):
             Wu et al. 2024 (fresh yield stress, density, measured buildable height) and Gomaa et al. 2021 (process).
  clay       ceramic clay: no row. The wall stability check is skipped unless the user gives a yield stress and a
             density (and their source).
  plastic    thermoplastic pellets: no row. Barrel temperature, density and flow come from the user or from the
             slicer profile of an imported file (lithocam.printing.gcode settings), with that file named as the source.
"""
from __future__ import annotations

from typing import Dict, List, Optional

KIT = "the author's earlier 3DCP simulation kit (material priors)"
EARTH = "earth-cob literature corpus (full-text extraction)"

# ---------------------------------------------------------------- concrete priors (DOIs as cited)
PRIORS: Dict[str, Dict[str, object]] = {
    "wolfs_mortar": {
        "source": "E(t) = 39.5 + 1.705 t kPa: Wolfs & Suiker 2019 Int J Adv Manuf Technol 104:565-584, Eq. 44 "
                  "(doi 10.1007/s00170-019-03844-6); fc(t) = 4.414 + 0.172 t kPa and ft = 0.1 fc: Chen, Barbat & "
                  "Cervera 2025 Eng Struct 340:120675, Table 1 (doi 10.1016/j.engstruct.2025.120675); both on the "
                  "Weber 3D 145-2 tests of Wolfs, Bos & Salet 2019 Cem Concr Compos 104:103344 (doi "
                  "10.1016/j.cemconcomp.2019.103344). phi = 20 deg: Wolfs, Bos & Salet 2018 CCR (doi "
                  "10.1016/j.cemconres.2018.02.001)",
        "rho_kg_m3": 2100.0, "E0_Pa": 39480.0, "dE_dt_Pa_per_min": 1705.0, "fc0_Pa": 4414.0,
        "dfc_dt_Pa_per_min": 172.0, "ft0_Pa": 441.4, "dft_dt_Pa_per_min": 17.2, "phi_deg": 20.0, "nu": 0.3,
        "relative_SD_E": [0.10, 0.22],
        "rho_source": "Weber 3D 145-2 (Wolfs 2019 CCC; Wolfs & Suiker 2019 Table 3; Chen 2025 Table 1)",
    },
    "bingham_mortar_cfd": {"source": "Spangenberg et al. 2021 RILEM Tech Lett, doi 10.21809/rilemtechlett.2021.142",
                           "tau0_Pa": 630.0, "mu_p_Pa_s": 7.5, "rho_kg_m3": 2100.0},
    "bingham_mortar_sph": {"source": "An et al. 2025 CSCM, doi 10.1016/j.cscm.2025.e04718", "tau0_dyn_Pa": 290.3,
                           "tau0_stat_Pa": 894.2, "mu_p_Pa_s": 6.5, "rho_kg_m3": 2057.8},
    "printability_window_tau0": {"source": "Rahul et al. 2019 CCC, doi 10.1016/j.cemconcomp.2018.12.014 (abstract); "
                                           "printer specific", "tau0_Pa": [1500.0, 2500.0]},
    "thixotropy_classes": {"source": "Roussel 2006 CCR, doi 10.1016/j.cemconres.2006.05.025 (secondary)",
                           "A_thix_Pa_s": {"non_thixotropic": "<0.1", "thixotropic": "0.1-0.5",
                                           "highly_thixotropic": ">0.5"}},
    "temperature_effect": {"source": "El Bitouri 2023 CivilEng 4:1198-1213, doi 10.3390/civileng4040066",
                           "tau_ratio_90min_30C_vs_20C": [2.3, 5.9]},
    "interlab_scatter": {"source": "Haist et al. 2020 Mater Struct, doi 10.1617/s11527-020-01477-w",
                         "CoV_tau0": 0.27, "CoV_mu_p": 0.24},
}

# EXAMPLE mixes (per batch, kg; admixtures in g). Round values chosen for illustration; they are not from any paper
# or lab and are not measured.
MIXES: Dict[str, Dict[str, object]] = {
    "EX-A": {"binder": {"OPC": 12.0}, "sand_0_2mm": 12.0, "water": 5.0, "A1_PCE_g": 30, "A2_VMA_g": 15,
             "note": "EXAMPLE: OPC only, w/b 0.42"},
    "EX-B": {"binder": {"OPC": 20.0}, "sand_0_2mm": 20.0, "water": 8.0, "A1_PCE_g": 40, "A2_VMA_g": 20,
             "note": "EXAMPLE: OPC only, w/b 0.40"},
    "EX-C": {"binder": {"OPC": 15.0, "FA": 5.0}, "sand_0_2mm": 20.0, "water": 8.0, "A1_PCE_g": 40, "A2_VMA_g": 20,
             "note": "EXAMPLE: OPC 75 + fly ash 25, w/b 0.40"},
    "EX-D": {"binder": {"OPC": 15.0, "GGBFS": 5.0}, "sand_0_2mm": 20.0, "water": 8.0, "A1_PCE_g": 40, "A2_VMA_g": 20,
             "note": "EXAMPLE: OPC 75 + slag 25, w/b 0.40"},
}
# which prior each mix runs on now, and measured values (none)
ACTIVE: Dict[str, str] = {"default": "wolfs_mortar", "EX-A": "wolfs_mortar", "EX-B": "wolfs_mortar",
                          "EX-C": "wolfs_mortar", "EX-D": "wolfs_mortar"}
MEASURED: Dict[str, Dict[str, object]] = {}
# an EXAMPLE concrete printer: round values, not from any lab manual
EXAMPLE_PRINTER = {"nozzle_diameter_mm": 50.0, "layer_height_max_mm": 30.0, "print_speed_baseline_mm_s": 50.0,
                   "print_speed_max_mm_s": 120.0, "hose_length_m": 10.0, "max_aggregate_pump_mm": 4.0,
                   "source": "EXAMPLE printer values (round numbers, not from any lab or paper); bead width 55 mm "
                             "is an example assumption"}

# ---------------------------------------------------------------- earth / cob rows
EARTH_ROWS: List[Dict[str, object]] = [
    {"material": "earth_cob", "quantity": "density_fresh", "value": 1700.0, "unit": "kg/m3",
     "source": "Wu et al. 2024 Constr Build Mater, doi 10.1016/j.conbuildmat.2024.139082, Sect. 3.5.2", "read": EARTH},
    {"material": "earth_cob", "quantity": "yield_stress_fresh", "value": 3891.0, "unit": "Pa",
     "source": "Wu et al. 2024, doi 10.1016/j.conbuildmat.2024.139082, Sect. 3.5.1 (cone penetration, mix W2, "
               "24.6 % water)", "read": EARTH},
    {"material": "earth_cob", "quantity": "yield_stress_24h", "value": 5868.0, "unit": "Pa",
     "source": "Wu et al. 2024, Sect. 3.5.1 (after 24 h drying, 12-18 C, 30-40 % RH)", "read": EARTH},
    {"material": "earth_cob", "quantity": "buildable_height_measured", "value": 0.375, "unit": "m",
     "source": "Wu et al. 2024, Sect. 3.5.1 (25 layers x 15 mm, 300 x 300 mm hollow column)", "read": EARTH},
    {"material": "earth_cob", "quantity": "water_content", "value": 24.6, "unit": "% by mass",
     "source": "Wu et al. 2024, Sect. 2/3.3 (optimum for buildability; 23.6-27.5 tested)", "read": EARTH},
    {"material": "earth_cob", "quantity": "density_fresh_printed", "value": 1800.0, "unit": "kg/m3",
     "source": "Gomaa et al. 2021 Autom Constr, doi 10.1016/j.autcon.2021.103577, Table 4 (derived by the corpus "
               "reviewer from mass/volume)", "read": EARTH},
    {"material": "earth_cob", "quantity": "nozzle_diameter", "value": 45.0, "unit": "mm",
     "source": "Gomaa et al. 2021, Table 2/3", "read": EARTH},
    {"material": "earth_cob", "quantity": "robot_speed", "value": 80.0, "unit": "mm/s",
     "source": "Gomaa et al. 2021, Tables 2 and 4 (calibration 80 mm/s; geometries 50 mm/s)", "read": EARTH},
    {"material": "earth_cob", "quantity": "mass_flow", "value": 6.7, "unit": "kg/min",
     "source": "Gomaa et al. 2021, Table 4 (dual-ram extruder; max 11 kg/min)", "read": EARTH},
]

CLASSES = ("concrete", "earth_cob", "clay", "plastic")


def rows(material: str) -> List[Dict[str, object]]:
    return [r for r in EARTH_ROWS if r["material"] == material]


def value(material: str, quantity: str) -> Optional[Dict[str, object]]:
    """The sourced row of a quantity, or None."""
    return next((r for r in EARTH_ROWS if r["material"] == material and r["quantity"] == quantity), None)


def concrete_prior(mix: str = "default") -> Dict[str, object]:
    """The prior a mix runs on now (measured values override it once the kit records them)."""
    if mix not in ACTIVE:
        raise ValueError("unknown mix '{}'; known: {}".format(mix, ", ".join(sorted(ACTIVE))))
    p = dict(PRIORS[ACTIVE[mix]])
    p["prior"] = ACTIVE[mix]
    if mix in MEASURED:
        p.update(MEASURED[mix])
        p["measured"] = True
    else:
        p["measured"] = False
    return p


def report(material: str) -> str:
    """What is sourced for a print material and what the user must give."""
    if material == "concrete":
        return ("concrete: mixes {} run on the prior {} (not measured). E(t), fc(t), rho, phi sourced: {}".format(
            ", ".join(MIXES), PRIORS["wolfs_mortar"]["source"][:60] + "...", KIT))
    if material == "earth_cob":
        return "earth_cob: " + "; ".join("{} {} {} ({})".format(r["quantity"], r["value"], r["unit"],
                                                                 r["source"].split(",")[0]) for r in rows(material))
    if material == "clay":
        return ("clay: no sourced row; give yield_stress_Pa and density_kg_m3 (with their source) for the wall "
                "stability check, else it is skipped")
    if material == "plastic":
        return ("plastic: no sourced row; barrel temperature and density are required inputs (or the slicer profile "
                "of the imported file)")
    return "{}: unknown print material; classes: {}".format(material, ", ".join(CLASSES))
