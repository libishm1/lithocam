# Robot data: axis ranges and speeds against the makers' documents

lithocam posts robot programs from its robot files. A range that is too wide lets the planner post a pose the robot
cannot reach. A speed that is wrong gives wrong cycle times. On 2026-11-24 every robot lithocam knows (5 shipped
cells and 36 library robots) was checked against the maker's own documents; on 2026-11-25 the values that differed
were corrected where a maker document on disk gives the number and the joint convention is established.

Where the records are:

- Shipped cells: `cells/maker_data.json`, written by `cells/make_cells.py` (`MAKER_DATA`). The table in
  `cells/README.md` names the document behind each cell.
- Library robots: the `maker_data` object of each descriptor (`python/src/lithocam/robotlib/descriptors/<id>.json`),
  written by `python/tools/make_robot_library.py` from `python/tools/robot_maker_data.py`. Where a maker value
  replaced a source URDF value, the source values stay in `maker_data.upstream_limits`. lithocam writes the
  descriptor's limits into the robot's URDF when it fetches it (`robotlib.normalise_urdf`), and rewrites a robot
  fetched earlier when the descriptor's limits change.

Each record holds: status, the variant the documents cover, the documents (title, number, revision, date, page,
URL), the date checked, per-axis notes for what is not verified, and the maker's cable or dress pack options that
reduce a range.

Status words:

- **verified**: every range and speed matches a maker document for this variant, after the corrections.
- **verified in part**: some values match; the axis notes say which are not verified and why.
- **not verified**: no maker document on disk, or (CPR Mover6) only the maker's driver code.

## The 43 robots

| Robot | Kind | Status | Maker document (number) | Changed 2026-11-25 |
|---|---|---|---|---|
| `ur10e` | cell | verified | UR10e User Manual PolyScope 5 (711-039-00), p. 18 | elbow +-180 to +-160 deg (owner's choice) |
| `kr120` | cell | verified | KUKA Robotik Typenuebersicht (RR/DE/10/0416), p. 3 | A2, A3, A5 ranges; all six speeds |
| `kr500_r2830_mt` | cell | verified | KR 500 MT FORTEC data sheet (no number); RR/DE/10/0416 | A1 to A3 speeds 45 deg/s |
| `kr480_r3330_mt` | cell | verified | KR 500 MT FORTEC data sheet (no number); RR/DE/10/0416 | A1 to A3 speeds 45 deg/s |
| `irb6700` | cell | verified | IRB 6700 data sheet (ROB0252EN Rev. J), 200/2.60 | none |
| `ur20` | cell (added 2026-12-07) | verified in part | UR20-1750 Technical Data Sheet (no number, updated November 2026): speeds match; ranges from Universal_Robots_ROS2_Description 0eb1a86 joint_limits.yaml, verify on the controller | none (elbow +-180 deg is upstream's planning limit; the sheet gives +-360 deg) |
| `ur30` | cell (added 2026-12-07) | verified in part | UR30-1300 Technical Data Sheet (no number, updated November 2026): speeds match; ranges from Universal_Robots_ROS2_Description 0eb1a86 joint_limits.yaml, verify on the controller | none (elbow +-180 deg is upstream's planning limit; the sheet gives +-360 deg) |
| `abb_irb1200_5_90` | library | verified | IRB 1200 datasheet (9AKK106103A6066) | axis 6 +-360 to +-400 deg |
| `abb_irb2400` | library | verified | IRB 2400 Datenblatt (PR10034 DE_D) | none |
| `abb_irb4600_40_255` | library | verified | IRB 4600 datasheet (ROB0109 EN_F) | none |
| `abb_irb7600_150_350` | library | verified | Product specification IRB 7600 (3HAC023934-001 rev. AK) | none |
| `adept_viper_s650` | library | verified in part | Viper 650/850 User's Guide (05173-060 rev. M) | none (variant not established) |
| `aubo_i5` | library | verified in part | AUBO-i5 brochure, first i-Series (no number) | speeds added (were 0) |
| `comau_nj220_foundry` | library | verified in part | Comau Robotics Compact Catalogue 2023 (no number) | speeds added (were 0) |
| `comau_ns16hand` | library | verified in part | Comau Robotics Compact Catalogue 2023 (no number) | axis 5 +-180 to +-120 deg; speeds added |
| `cpr_mover6` | library | not verified (maker driver code, no datasheet) | cpr_robot CPRMover6.cpp (commit 48f6c25) | all ranges and speeds |
| `denso_vs060` | library | verified in part | DENSO WAVE VS-050/060 product page (no number) | all six speeds |
| `dobot_cr5` | library | verified | Dobot CR5 Hardware User Guide (Issue V2) | joint 3 to 6 speeds 180 deg/s |
| `epson_c8_c901s` | library | verified | C-C series manual (ENM256R7471F Rev.2) | none |
| `fanuc_crx10ia_l` | library | verified | CRX-10iA catalog (RCRX(E)-02) | none |
| `fanuc_lrmate200id` | library | verified in part | LR Mate 200iD catalog (LRMateiD(E)-07c) | none (J3 convention not established) |
| `fanuc_m20ia` | library | verified in part | M-10iA / M-20iA catalog (RM-10iA(E)-07) | none (J5, J6 narrower, spans only) |
| `fanuc_m6ib` | library | not verified | none on disk | none |
| `fanuc_r2000ic_165f` | library | verified in part | R-2000iC catalog (RR-2000iC(E)-09a) | none (J2, J3 end points not stated) |
| `hiwin_ra610_1476` | library | verified in part | RA610-GC User Manual (C23UE007) | none (speeds not raised: series unknown) |
| `kawasaki_rs007n` | library | verified | Standard Specifications RS007N-B (90151-0313DEC) | none |
| `kuka_kr16_2` | library | verified | RR/DE/10/0416, column 07 | none |
| `kuka_kr210_l150` | library | verified in part | KR 210-2 brochure (PF0022/E/1/0709); KUKA 0003/DE/3/0311 | all six speeds; A3 lower 1 deg |
| `kuka_kr6_r900_sixx` | library | verified | Spez KR AGILUS sixx V12 | none |
| `kuka_lbr_iiwa_14_r820` | library | verified | LBR iiwa 14 R820 data sheet (0000-246-833 V1.2) | none |
| `mecademic_meca500_r3` | library | verified | Meca500 user manual (MC-UM-MECA500 2026.B) | none |
| `melfa_rv13frl` | library | verified | RV-FR Series Standard Specifications (BFP-A3470 rev. Z) | none |
| `melfa_rv4fr` | library | verified | RV-FR Series Standard Specifications (BFP-A3470 rev. Z) | none |
| `motoman_mh5` | library | not verified | none on disk | none |
| `motoman_sia20d` | library | verified | SDA/SIA series catalog (KAEP C940440 18F) | none |
| `nachi_mz07` | library | verified in part | Nachi R7707E-2 and R7701E-3 | none (J2, J3 convention not established) |
| `precise_pf400` | library | verified in part | PreciseFlex 400 Rev D manual (658057) | none (speeds not raised: revision unknown) |
| `staubli_rx160` | library | verified | Gamme RX160 (D181.544.01 V11) | axis 1 +-170 to +-160 deg; all six speeds |
| `staubli_tx2_60` | library | verified | TX2-60 data sheet (D181.636.04 V17) | axis 3 range; axis 2 and 3 speeds |
| `staubli_tx90` | library | not verified | none on disk | none |
| `ur16e` | library | verified in part | UR16e PolyScope X manual (718-757-00) | none (elbow stays +-180) |
| `ur3e` | library | verified in part | UR3e PolyScope X manual (718-710-00) | none (elbow stays +-180) |
| `ur5e` | library | verified in part | UR5e PolyScope X manual (718-732-00) | none (elbow stays +-180) |

The old values are in each descriptor's `maker_data.upstream_limits`, in the comments of `cells/make_cells.py` and in
the git history of both.

## Rules the corrections follow

- A value changes only to a number read from a maker document. A document that is not on disk changes nothing.
- A range changes only where the mapping between the URDF joint and the maker's axis (direction of positive rotation
  and zero) is established, from the URDF axes and the maker's convention. KUKA A2 and A3 are the common case: in
  the ROS-Industrial KR 210 URDF, A2_KUKA = A2_URDF - 90 deg and A3_KUKA = A3_URDF + 90 deg. Where the mapping is
  not established (FANUC J3 measured from the horizontal, Nachi MZ07 J2 and J3, Comau axes 2 and 3), the range is
  left and the record says "convention not established".
- The standard model's values are used. Options (extended range, dress pack, cleanroom or foundry variants, wall
  mounting) are recorded in the notes, not applied.
- No range is widened and no speed raised on a document for another variant. When the variant is not established
  (HIWIN series, Precise robot revision, Adept s650 against the Omron Viper 650), the narrower or slower source
  value stays.
- A maker range that is unlimited or many turns (for example +-36000 or +-2700 deg) is not stored; the finite source
  value (at most +-360 deg) stays and the notes give the maker's statement. Continuous rotation is a cable question
  handled by the cell's cable allowance.
- A speed of zero is an error: `robotlib.validate` rejects it in a descriptor and the URDF linter
  (`python -m lithocam.robotlib.lint`) reports it as `L-LIMIT-VEL`.

## How to check a robot against its maker's data sheet

1. Find the exact variant on the robot's type plate: payload and reach code (for example IRB 6700-200/2.60,
   KR 120 R2500 pro, TX2-60 or TX2-60L), controller generation, and any option (dress pack, internal wiring, cleanroom,
   foundry, extended axis 1).
2. Get the maker's data sheet or product specification for that variant. Note its title, number, revision and date.
3. Read the axis table: range of motion per axis (degrees, both ends) and maximum speed per axis (deg/s). Note the
   footnotes: mounting position, option values, values valid for the standard version only.
4. Open the robot's record in lithocam: the cell's entry in `cells/maker_data.json`, or the descriptor's
   `joint_limits` (radians, rad/s) and `maker_data`. Convert: degrees = radians x 180 / pi.
5. Compare axis by axis. Check the sign convention first: some makers measure an axis from another zero (KUKA A2 and
   A3 in ROS-Industrial URDFs, FANUC J3 from the horizontal). An asymmetric range that matches end for end confirms the
   convention; a mirrored range does not tell which side is which.
6. If your robot differs, do not edit the generated files. For a cell, change `cells/make_cells.py` and run it; for a
   library robot, add the values to `python/tools/robot_maker_data.py` and run
   `python python/tools/make_robot_library.py --offline --only <id>`. Record the document.

## A cell file is for one variant only

Each cell and each descriptor holds the ranges and speeds of one robot variant. The IRB 6700 cell is the
IRB 6700-200/2.60; the other IRB 6700 variants are slower (100, 90, 90, 170, 120, 190 deg/s against 110, 110, 110,
190, 150, 210). The KR 500 R2830 MT turns A1 to A3 at half the speed of the standard KR 500 R2830. A TX2-60L has a
wider axis 3 than a TX2-60. Use a cell file for another variant only after changing its ranges and speeds to that
variant's data sheet. A dress pack or internal cabling can reduce a range further (ABB integrated dress pack: axis 5
+-120 and axis 6 +-220 deg; Denso communication flange: J5 +120/-110 deg; Mitsubishi internal wiring models: J6
+-200 deg); lithocam does not apply these by default.

## UR20 and UR30: data sheet values, shapes and meshes

Source: UR20-1750 and UR30-1300 Technical Data Sheets, Generation 7 UR Series, updated November 2026, read
2026-12-07 at https://www.universal-robots.com/manuals/EN/DataSheets/UR20-1750_techsheet_pdf_online/UR20-1750_techsheet_en.pdf
and https://www.universal-robots.com/manuals/EN/DataSheets/UR30-1300_techsheet_pdf_online/UR30-1300_techsheet_en.pdf.

| | UR20 | UR30 |
|---|---|---|
| maximum payload | 20 kg (25 kg with the manual's boundary conditions) | 30 kg (35 kg likewise) |
| reach | 1750 mm | 1300 mm |
| weight without cable | 64 kg | 63.5 kg |
| maximum speed base, shoulder, elbow, wrists | 120, 120, 150, 210 deg/s | the same |
| working range | +-360 deg every joint | the same |

The cells keep the speeds above and the ranges of the upstream `joint_limits.yaml` (elbow +-180 deg, upstream's
planning limit). Verify both on the controller (Installation > Safety > Joint Limits) before a real run. The data
sheets name PolyScope X and CB7; the URSim check (qms record URSIM_UR20_UR30_2026-12-07) ran e-Series 5.26.

No UR20 or UR30 mesh is in this repository: Universal Robots licenses them under its Terms and Conditions for Use of
Graphical Documentation, not open source. The cells carry lithocam's own cylinders and boxes
(`cells/make_cells.py` `ur_e_shapes`, Apache-2.0), at least 9 mm larger than UR's meshes on every side except the
base mounting face and the tool flange face. To see UR's meshes in the studio, fetch them yourself:

    python tools/fetch_ur_meshes.py                     # prints UR's terms notice
    python tools/fetch_ur_meshes.py --accept-ur-terms   # downloads the pinned files into your cache folder

The script reads Universal_Robots_ROS2_Description at commit 0eb1a86, checks every file against its SHA-256
(`lithocam.ur_meshes.FILES`) and writes below `%LOCALAPPDATA%/lithocam/data/ur_meshes/` (Windows),
`~/.cache/lithocam/ur_meshes/` (elsewhere) or `$LITHOCAM_DATA/ur_meshes/` when that is set, never into the
repository. `--from-local <folder>` reads a local copy instead. The
studio then draws UR's meshes for these two robots; collision checks keep lithocam's shapes.

UR's terms say that Universal Robots owns any derivative work made from the meshes (section 2.2). A picture of a UR
product based on the meshes carries this line where the medium allows (section 1.4.3):

> © 2023 Universal Robots A/S. Use hereof is subject to Universal Robots A/S’ Terms and Conditions for Use of
> Graphical Documentation.

The script prints the same notice, and saves UR's terms file next to the meshes.

## Open items for the owner

lithocam lists the robots and ranges below in `robotlib.KNOWN_UNVERIFIED` and `robotlib.UNSETTLED_RANGES` and
warns (`robotlib.RobotDataWarning`) when one of these robots is loaded.

- Ranges not changed, convention not established: Nachi MZ07 J2 and J3; Comau NJ 220 axes 2 and 3 (its axis 3 upper
  end is 20 deg past the maker's if the conventions agree); Comau NS 16 axis 2; FANUC LR Mate 200iD J3.
- Not verified: FANUC M-6iB, Yaskawa MH5, Staubli TX90 (no maker document on disk); CPR Mover6 (driver code only).
- Denso VS-060 J3 lower end: the maker page prints -25 in one table and -125 in another; -125 is kept.
- KUKA MT data sheet, LBR iiwa data sheet and KR 210-2 brochure: copies supplied by the owner; no URL recorded.
- IRB 6700 data sheet ROB0252EN Rev. J: read in the owner's browser; no copy on disk.
