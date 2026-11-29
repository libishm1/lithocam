# GPU kernels (optional, float32)

`lithocam.gpu` holds optional GPU versions of four kernels, written with NVIDIA Warp (Apache-2.0). The CPU code
stays the reference and the default. A GPU kernel is used only when the caller asks for it, and every entry point
falls back to the CPU reference when Warp or a CUDA device is missing.

| Module | Kernel | CPU reference |
|---|---|---|
| `gpu.kinematics` | batch forward kinematics and every closed-form IK branch (UR and OPW arms, 8 branches) | `studio/analytic_ik.py` |
| `gpu.zmap` | Z-map stamping of linear cutter moves into the 2-D height field | `src/zmap.cpp` `cut_passes_threaded` (via `studio.core.cut_passes`) |
| `gpu.sdf` | ball sweeps (capsules), flat, bull-nose and disc poses, round cones (tapered ball, V tool) on the dense SDF stock, with the removed volume per move | `sdfstock.py` `cut_ball`, `cut_cylinder`, `cut_disc`; `statue.cut_cone` |
| `gpu.stock` | the LITHOCAM_GPU_STOCK switch for the stock simulations, the dispatch per tool model, the stated bounds | `studio/process.py` `cut_step` |
| `gpu.meshdist` | point-to-mesh distance of the statue's posted coverage | `statue.MeshQuery.closest` |
| `gpu.lscm` | the LSCM least-squares solve by float32 conjugate gradients | `conformal.py` `lscm_numpy` (the algorithm of `src/lscm.cpp`) |

Install: the `gpu` extra (`warp-lang>=1.19`). The studio environment already has Warp 1.19.0.

## Switches

- `LITHOCAM_FORCE_CPU=1` forces the CPU reference everywhere. It is read on every call.
- `force_cpu=True` does the same for one call. Every public GPU entry point takes it.
- `lithocam.gpu.available()` tells whether the GPU path runs; `lithocam.gpu.why_not()` says why it does not.

## Precision

The card is a Turing part (compute capability 7.5). Its FP64 rate is a small fraction of its FP32 rate, so every
kernel computes in float32. Coordinates are shifted to a local origin before the cast, so the float32 roundoff is
taken on small numbers.

| Kernel | Local frame | What float32 changes |
|---|---|---|
| FK, IK | robot base, metres | Each branch is verified by float32 FK: 2e-5 m and 2e-4 (Frobenius rotation) instead of 1e-8. Near a wrist or elbow singularity an arc cosine near +-1 loses about half its digits. |
| Z-map | each move start as its nearest cell (integers) plus a float remainder; z from the stock top | The golden-section search stops at 1e-6 of the move instead of 1e-14. The cut boundary is drawn in by 1e-6 R, so rounding never widens the cut. |
| SDF | each primitive's nearest voxel (integers) plus float32 offsets (since 2026-11-17; before: the grid origin) | The tool distance is evaluated in float32 instead of float64 then cast to float32. The voxels updated are the same (boxes computed in float64). The roundoff no longer grows with the grid size or the distance from the origin. |
| Mesh distance | each point's and each triangle's hash cell (integers) plus float32 offsets | Face distance as a plane distance, edge distance as \|cross\| / length (no cancellation next to a large triangle). |
| LSCM | as the CPU | The normal-equation residual cannot go much below 1e-5 in float32. |

A Z-map or SDF difference has a sign that matters. **Over-removal** (the GPU cuts deeper than the reference) could
hide a gouge, so it has the tight bound. Under-removal shows up as leftover stock.

## Equivalence (measured 2026-11-15)

Run with `tests/test_gpu_equivalence.py` (19 tests, 35 s) and `tools/bench_gpu.py --smoke`. Moves and joint vectors
are random with fixed seeds.

**FK and IK, 10^5 random joint vectors per robot:**

| Robot | FK position max | FK rotation max | CPU-valid branches | missed by GPU | extra on GPU | joint diff p99 | joint diff max away from singularities | GPU closure max |
|---|---|---|---|---|---|---|---|---|
| UR10e | 7.7e-7 m | 7.1e-7 | 719,270 | 10 | 4 | 1.5e-5 rad | 3.6e-3 rad | 5.4e-6 m |
| KR120 R2500 PRO | 1.2e-6 m | 6.5e-7 | 646,904 | 12 | 0 | 9.3e-6 rad | 2.1e-3 rad | 1.8e-5 m |
| KR 480 R3330 MT | 1.6e-6 m | 6.3e-7 | 592,592 | 22 | 4 | 1.1e-5 rad | (not split) | 2.0e-5 m |
| KR 500 R2830 MT | 1.4e-6 m | 6.3e-7 | 561,964 | 22 | 0 | 1.3e-5 rad | (not split) | 2.0e-5 m |
| ABB IRB 6700 | 1.3e-6 m | 6.8e-7 | 666,712 | 20 | 0 | 1.2e-5 rad | (not split) | 1.6e-5 m |

Every missed branch on the UR10e and the KR120 lies within |sin q5| < 1e-2 (wrist) or |sin q3| < 1e-2 (elbow) of a
singularity. The largest joint differences (up to pi) are at the wrist singularity, where only q4 + q6 is fixed and
the two solvers split it differently; both branches reach the pose. The source joint vector is among the GPU
branches (within 1e-3 rad) for 99.95 % (UR10e) to 99.98 % of the poses. Float32 joints never meet the CPU
solver's 1e-8 closure; a caller that needs it re-solves the chosen branch on the CPU.

**Z-map, a raster of 10,980 moves on a 100 mm square at 0.5 mm (40,401 cells), GPU minus C++:**

| Cutter | most negative (over-removal) | most positive | cells beyond 1e-4 mm |
|---|---|---|---|
| ball R 3 | -1.6e-5 mm | +1.0e-5 mm | 0 |
| flat R 3 | -2.6e-6 mm | +0.16 mm | 1 (under-removal) |
| bull R 3, corner 1 | -1.2e-5 mm | +4.4e-6 mm | 0 |
| cone, half angle 0.5 rad | -6.9e-7 mm | +1.0e-6 mm | 0 |
| tapered ball (profile) | -1.2e-6 mm | +9.3e-7 mm | 0 |

The one flat-end cell lies 9e-9 mm inside the cutter edge (a vertical wall): the GPU leaves it uncut. The test also
runs the raster 1234.5 mm away from the origin with the same bounds. A first version with plain local coordinates
over-removed up to 3.25 mm on edge cells (a float32 coverage test at the end of a move); the integer anchor and the
direct distance test fixed it.

**SDF stock, 1 mm cell:** ball sweeps (400 moves, 65 x 65 x 45 voxels): largest difference 3.0e-6 mm over-removal,
2.9e-6 mm under-removal, no voxel changes sign, removed volume differs by 1.7e-8 relative. Flat and bull poses (947
poses): 2.6e-6 and 2.7e-6 mm, no sign change, 1.5e-8 relative.

**LSCM, a 60 x 60 relief sheet (3,600 vertices, 6,962 faces):** the CPU reaches 1e-10 in 1,036 iterations. The
float32 GPU solve stops at a true residual of 8.8e-6 after 600 iterations (restart every 200). Its map differs from
the 1e-10 map by up to 1.9 mm on a 300 mm sheet (0.44 % of the extent), the same as the CPU stopped at 1e-5. Without
restarts the float32 recursive residual drifts and the solve stops early; with a 1e-6 tolerance it never converges
(true residual floor 4.2e-6 after 29,000 iterations).

## Smoke timings (2026-11-15, not the decision numbers)

Conditions: a UR10e statue simulation was running on the CPU; Python at idle priority; the GPU at its 30 W limit,
P5, SM clock 780 MHz of 1560 MHz, with the SW power cap and SW thermal slowdown reasons active at 63 C. Times are
end to end (copies, CPU binning, kernel). Warm-up = the first run; median and p95 of the next 3.

| Case | CPU warm-up | CPU median (p95) | GPU warm-up | GPU median (p95) | speed-up |
|---|---|---|---|---|---|
| FK, 2e4 poses, UR10e | 0.10 s | 0.096 s (0.096) | 0.004 s | 0.0052 s (0.0053) | 18x |
| FK, 2e4 poses, KR120 | 0.084 s | 0.099 s (0.100) | 0.005 s | 0.0043 s (0.0050) | 23x |
| IK all branches, 2e4 poses, UR10e | 1.67 s | 1.58 s (1.62) | 0.012 s | 0.011 s (0.012) | 143x |
| IK all branches, 2e4 poses, KR120 | 1.66 s | 1.79 s (2.31) | 0.013 s | 0.011 s (0.012) | 169x |
| Z-map ball, 10,980 moves, 40 k cells | 1.75 s | 1.68 s (1.74) | 0.136 s | 0.030 s (0.031) | 57x |
| Z-map flat | 1.18 s | 1.12 s (1.13) | 0.027 s | 0.045 s (0.045) | 25x |
| Z-map bull | 1.83 s | 1.59 s (1.66) | 0.065 s | 0.056 s (0.058) | 28x |
| SDF ball, 400 moves, 65 x 65 x 45 | 0.115 s | 0.109 s (0.112) | 0.031 s | 0.011 s (0.011) | 10x |
| LSCM, 3,600 vertices, to 1e-5 | 0.41 s | 0.59 s (0.63) | 1.08 s | 0.83 s (0.83) | 0.72x |

The first GPU call in a fresh cache also compiles the kernels: about 1 s each for the Z-map and SDF modules and
8 s for the IK module (93 s before loop unrolling was turned off for it). Warp caches the result per user.

Reading these numbers:
- The smoke table above is OLD: its Z-map reference was the single-threaded C++ `cut_passes`. The reference for the
  3x rule is the THREADED C++ kernel, `cut_passes_threaded` (row bands, bit for bit the serial result; the studio
  calls it through `studio.core.cut_passes`). On the 600 mm relief it runs 4.7x faster on 8
  threads than on 1, ball and bull (outputs/2026-11-16/bench_variants/REPORT.txt), so the Z-map ratios above shrink by
  up to that factor until the table is rerun. `tools/bench_gpu.py` now times that kernel and refuses to run the Z-map case on a core
  without it. The GPU fallback (`gpu.zmap.cut_passes` on a machine without a device) calls it too.
- Thread count of the CPU reference: `LITHOCAM_THREADS` (default 0 = all logical CPUs). Set it to the planned
  worker cap (8) for the decision run so the numbers match the shipped default.
- The IK and FK reference is the fastest numpy path: `bench_gpu.cpu_best` times the serial batch and the batch cut
  into chunks on 2 and 4 threads and keeps the fastest (the JSON records which one won). There is no C++ batch IK;
  a fused C++ solver (review 03, section 4.6) would narrow the gap.
- The SDF reference is `SdfStock.cut_ball` per move, the only CPU path. Every move edits the shared grid, so it is
  serial; a slab-parallel version would be the next CPU step and would move this ratio.
- LSCM on the GPU loses at the same tolerance and cannot reach the CPU tolerance. That is a valid result: keep the
  CPU solve.
- The decision per kernel (ship opt-in at 3x or better end to end, equivalence green) was made on 2026-11-16 from the
  full run at an 80 W driver limit (table below). It is to be confirmed by a rerun at 30 W.

Windows display-driver timeout: under WDDM a kernel that runs longer than about 2 s resets the driver. The Z-map
and SDF launches are chunked by (tile, move) pairs (200,000 and 20,000 per launch) to stay far below it.

## Decision run, 2026-11-16 (ship table)

Full run on the threaded CPU reference, 8 threads, `outputs/2026-11-16/bench_gpu/REPORT.txt` (rebuilt after the
fault below; the raw JSON was lost). The driver enforced 80 W that day and the run drew up to 57.5 W.

| Kernel | CPU path | Ratio | Decision |
|---|---|---|---|
| FK batch, 1e6 poses | numpy, 4 threads | 20.9x (UR10e), 20.7x (KR120) | ship opt-in |
| IK all branches, 1e6 poses | numpy, 4 threads | 102.6x, 94.4x | ship opt-in |
| Z-map bull-nose, 697 k moves | `cut_passes_threaded`, 8 | 5.70x | ship opt-in, confirm at 30 W |
| SDF ball sweeps, 20 k moves | `SdfStock`, serial | 5.73x | ship opt-in, confirm at 30 W |
| LSCM, 14,641 vertices | numpy CGNR | 2.04x | keep CPU |
| Z-map ball | `cut_passes_threaded`, 8 | 1.19x | keep CPU |
| Z-map flat | `cut_passes_threaded`, 8 | 0.99x | keep CPU (36 under-removal cells) |

## Stock simulation on the GPU (2026-11-17, dev/gpu-stock)

`LITHOCAM_GPU_STOCK` (module `gpu.stock`; default on since the owner's decision of 2026-11-17): unset or 1, the GPU at
or above the break-even when warp-lang and a CUDA device are present, else the CPU; `always`, the GPU at any size; 0,
the CPU. `LITHOCAM_FORCE_CPU=1`, a missing warp-lang or a missing CUDA device keep the CPU. Every stock run states its
path: a message, `StockRun.device` ("cpu" or the GPU device), the saved result's metadata, and the studio log line
"Stock cut on the GPU (float32, cuda:0, ...)" or "Stock cut on the CPU (float64, ...)". The test suite runs the CPU
stock (tests/conftest.py sets LITHOCAM_GPU_STOCK=0) except the test_gpu_* modules, which run under the guard.

The CPU stock path computes the tool poses with the same batch forward kinematics (`process.batch_fk`);
`LITHOCAM_STOCK_FK=sample` keeps the old one-sample-at-a-time path. The two differ by roundoff (measured in
REPORT_round2.txt). Wired: `studio.process.simulate_stock` (the studio stock, saved results with stock, the setup sheet, milled from
stock, the stock of a replayed posted program), `studio.livestock.stock_before_step` (the rest step's leftover),
the statue example's `stock_stages`, `statue.coverage_from_program` (distance queries) and
`studio.core.cut_passes_arrays` (Z-map, bull-nose only, per the ship table). Wires and chisels stay on the CPU, in
program order between the GPU batches. The GPU path computes the tool poses with one batch forward kinematics per
segment (`process.tool_poses_mm`, within 1e-12 mm of the per-sample poses on the relief).

Measured on real workloads at the enforced 30 W limit, back to back, LITHOCAM_THREADS=4, machine shared with other
agents (CPU load stated per row; outputs/2026-11-17/gpu_stock/REPORT.txt):

| Workflow | CPU | GPU | Ratio | GPU minus CPU field |
|---|---|---|---|---|
| Relief stock, 76,190 cuts, 2 mm, 305 x 305 x 37 (load 26 to 38 %) | 182.3 s | 11.2 s | 16.3x | 1.4e-6 mm both signs, no firm sign change |
| Replay of the relief's posted URScript, 74,669 cuts (stock only; parse 11 s on both) | 177.7 s | 11.5 s | 15.5x | 1.9e-6 mm |
| Statue stock step (statue_fast2 head and fold, 5 mm, 120,119 cuts; load 60 to 80 %) | 703.0 s | 15.8 s | 44x | 3.3e-6 mm over, 4.1e-6 mm under, no sign change; every reported figure equal |
| Statue posted coverage (Finish + Detail, 692,608 posted moves; load 63 to 98 %) | 378.6 s | 80.7 s | 4.7x | figures and gap identical |

Break-even (outputs/2026-11-17/gpu_stock/scripts/bench_breakeven.py, warm GPU, CPU load 32 %): the relief stock on its
first 1,257 / 10,636 moves: 18.0 s / 53.4 s CPU, 2.8 s / 3.3 s GPU (6.4x / 16.4x); smaller runs were not measured, so
`MIN_MOVES` = 1,250. The first GPU call in a process adds the warp start and module load. Z-map bull nose through
`studio.core.cut_passes_arrays` (threaded C++ on 4 threads against the GPU, 0.5 mm cells): 13,134 moves 3.0x,
119,201 moves 6.1x, 478,401 moves 6.4x, 1,434,004 moves 7.0x; `ZMAP_MIN_MOVES` = 15,000. On these workloads at 30 W
this confirms the bull-nose and SDF rows of the ship table.

The statue coverage took 2,008 s before 2026-11-17; most of it was a CPU defect (one full mask per table angle), fixed
on the default path with the same bits (Finish 271 s to 93 s).

Bounds: SDF stock over-removal (the tight bound) and under-removal both stated as 1e-4 mm (`gpu.stock.OVER_MM`,
`UNDER_MM`); measured maxima 2.9e-6 mm on every tool model, also on a block 1.5 m from the origin. Figures read from a
GPU stock are widened by them (`gpu.stock.widen`, `material_widened`: only voxels the GPU changed). Mesh distance
(coverage) 4e-6 mm measured, 1e-3 mm stated (`gpu.meshdist.EPS_MM`); contact tests and posted chords within it of a
threshold or of the deepest chord are recomputed on the CPU, so the coverage figures are the CPU's. Z-map bull-nose:
over-removal 1e-4 mm; under-removal at the cutter edge as before (a cell centre within 1e-6 R of the edge stays uncut,
up to the local wall height; on rasters aligned with the cells this is a whole row: 33 to 244 cells, up to 4.7 mm, in
a 7,616-move test with passes a whole number of cells and R from the cell rows).

CPU fix found by the A/B: `SdfStock._n_samples` took ceil(dist / (cell / 2)); a move a whole number of half cells long
got one pose more or less from a 1e-16 change of the tool axis and the CPU stock moved by up to 0.49 mm (relief, 2,147
firm voxels). A 1e-9 slack fixes it on both devices. It changes the CPU stock only for moves at such a boundary
(relief: 97,723 voxels, removed volume +2.8e-5 relative; the replay: unchanged).

## Finer statue stock on cropped grids (2026-11-21, dev/gpu-stock3; off by default)

`LITHOCAM_FINE_STOCK` (module `lithocam.finestock`): unset or 0, nothing new runs and the statue stock step is
unchanged. A number is a cell in mm (1 for 1 mm): the statue example's stock step (`stock_stages`) then also cuts the
same moves, in the same order, into one more stock per region (`--region-z`, `--region-box`; the whole part without
regions) on a grid that covers only the region's faces plus 10 mm (at least band + 2 cells), on the lattice of the
stock box grid at that cell. The result gets a `fine` entry per region and stage: cuts in the crop, removed volume,
stone and gouge volume of the crop, and the signed leftover s = -sdf at every region face centroid (area fractions
over 0.3, 0.7 and 1 mm, gouge area, the mean and RMS of s on the faces within 1 mm). The GPU cuts through
`gpu.stock.StockCutter` (same switch rules as the stock, `LITHOCAM_GPU_STOCK`); without a GPU the CPU cuts through
`process.cut_step`. A crop over `LITHOCAM_FINE_STOCK_MAX_VOXELS` (default 300 million) is refused with the reason.
Only moves whose swept tool can reach the crop are cut into it (the tool's reach around both tips plus the band; a
move outside changes no voxel of the crop, tested).

Why: on the statue_fast2 head and fold (Finish 29,278 + Detail 90,841 cuts, from the planned 6 mm rough stock) the
5 mm whole-box grid reads s with an error of 0.28 mm (head) and 0.34 mm (fold) RMS against a 0.5 mm grid, 90 % of
faces within about -0.5 to +0.5 mm: as large as the 0.3 to 0.7 mm RMS robot-milled stone reaches after finishing. It
reads 251 of 1,493 cm2 of the head as cut past the face by more than 0.05 mm; the 0.5 mm grid reads 8.2 cm2. At 1 mm
the error is 0.027 and 0.031 mm RMS against 0.5 mm (order about 1.5 in the cell). The dominant term is the trilinear
read of the stored distance across the cusps between passes and curved cut faces; then the pose sampling of sampled
tool bodies (scallop below cell/8); float32 (1e-4 mm) is negligible.

Cost, measured 2026-11-21 (one guarded run, GPU otherwise idle, peak draw 35 W, peak 54 C; outputs/2026-11-21/
gpu_stock3/INTERIM.md): head crop 1 mm 478 x 190 x 320 = 29.1 M voxels (111 MB), fold 7.2 M (28 MB); Warp memory
high 222 MB for both; GPU cutting 4.8 s (head) and 1.6 s (fold); wall 29.5 s and 7.4 s, most of it on the host
(resampling the rough stock, the part's occupancy). At 0.5 mm: 226 M voxels for the head, 1.72 GB, 30 s of GPU
cutting, 269 s wall. The whole stock box at 1 mm would be 479 M voxels (1.83 GB field, over the default limit); at
0.5 mm 3.8 G voxels (14.5 GB), which does not fit the 8 GB card.

Back to back in one process (rebased on e39c076, warm GPU): the stock step with the switch unset gives figures and a
5 mm field bit for bit equal to the code before this change; with LITHOCAM_FINE_STOCK=1 it takes 40.6 s instead of
11.7 s (the 1 mm head and fold crops 32.9 s, of which GPU cutting 6.1 s) and its 5 mm part is unchanged. The CPU
fallback on the fold crop cuts in 77.2 s against 1.45 s on the GPU; fields within 4.4e-6 mm (over-removal) and
4.8e-6 mm (under-removal), no sign change, face values within 8.4e-7 mm, every face figure equal except one area
fraction moved by 0.1 cm2 by the widening.

Bounds: GPU minus CPU per voxel within `gpu.stock.OVER_MM` and `UNDER_MM` (1e-4 mm; tests/test_gpu_finestock.py at
1 mm and 0.5 mm, also 1.5 m from the origin); the face area figures of a GPU crop count each face against its
threshold widened by these bounds. CPU tests: tests/test_finestock.py (switch, lattice, move filter, crop equal to
the whole grid inside it, resample equal to the example's, face figures, refusal, a real UR10e expansion against
`process.simulate_stock`).

Host setup since dev/speed4 (2026-11-21), on the CPU, the same bits: `finestock.resample` gathers the eight corners
with per-axis indices and weights over blocks of x slices (LITHOCAM_THREADS threads), the same float64 arithmetic in
the same order as the per-slice code; `statue.occupancy` keeps only the ray parity of `sdfstock._axis_scan` (each
crossing toggles the first sample it lies below, decided by the same float comparison; a running sum gives the
parity) and skips the distances. Back to back in one process (three runs each, interleaved, LITHOCAM_THREADS=8, GPU
cutting, system CPU load 19 to 33 % of 16 logical CPUs): the 1 mm head and fold stock step 37.8 s before, 12.4 s
after (median, 3.0x); head resample 12.7 s to 1.8 s, occupancy 11.5 s to 1.1 s; fields bit for bit equal, every
figure equal. The GPU cutting was not touched (Warp memory high 135 MB, peak draw 36.2 W, peak 52 C). Why not on the
GPU: the CPU route keeps the bits, and the host setup left (about 3 s) is below the GPU cutting and binning (about
4.5 s). Tests: `tests/test_speed4_host.py`.

## Incident 2026-11-16: D: NVMe controller fault

At 02:36, three minutes after the decision benchmark started at 02:33, the NVMe controller of the Samsung 990 PRO
that holds D: reset (stornvme 129, then 11). The System log then recorded thousands of disk 51, Ntfs 50 and Ntfs 140
events, and writes made after 02:36 were lost, including the benchmark JSON and log. The cause is not established.
Drive SMART is clean (0 media errors, 0 error-log entries, 0 warning-temperature time). A host-side cause (PCIe link or
driver) is suspected. The GPU benchmark was running at the time; that is a coincidence in time, not evidence.
After the 04:15 restart the System log shows no disk errors.

Policy from now on:
- One short guarded test first (a smoke run of one kernel). Read its log before any long run.
- No heavy writes to D: while a GPU run is active. Send `--out` and the guard log to C:.
- Mains power only.
- Run under `tools/gpu_guard.py`. It also samples the SSD temperature, pauses at 78 C, resumes at 65 C, and refuses
  to start if the System log has disk errors since boot (exit 3).
- If the guard reports a disk error, or Windows reports one during a run, stop and read
  `<rescue folder>/READ_ME_FIRST.md`.

## SSD temperature in the guard

The drive that holds the working directory is found with `IOCTL_STORAGE_GET_DEVICE_NUMBER`. Its NVMe health log (page
0x02: composite temperature and sensors 1 to 8) is read with `IOCTL_STORAGE_QUERY_PROPERTY`
(`StorageDeviceProtocolSpecificProperty`) on a handle opened with access 0. **This needs no admin rights.** Checked
on this machine on 2026-11-16 from a non-elevated shell: the 990 PRO read 48 C composite, sensors 48 and 55 C. The
guard pauses on the hottest of composite and sensors. Routes that did not work without admin:
`Get-StorageReliabilityCounter` and `MSFT_StorageReliabilityCounter` ("Access to a CIM resource was not available"),
`MSAcpi_ThermalZoneTemperature` (access denied), `MSStorageDriver_ATAPISmartData` (not supported). No smartctl or
Samsung tool exists on the machine. One quirk: the health-log query needs `ProtocolDataRequestSubValue = 0`; the value
0xFFFFFFFF returns error 1117.

If the IOCTL route fails on another machine, the guard tries `Get-StorageReliabilityCounter`. If that fails too it
prints `SSD temperature not readable without admin; run the guard from an elevated shell` once and continues
GPU-only. `--require-ssd` refuses to start (exit 4) in that case. To run it elevated: Start menu, type `PowerShell`,
right-click Windows PowerShell, Run as administrator, then:

```text
cd <repo>\python
$env:LITHOCAM_THREADS = "2"
python tools\gpu_guard.py run --require-ssd --log <log dir>\gpu_guard_samples.csv -- python tools\bench_gpu.py --smoke --cases zmap --out <out dir>\bench_smoke
```

Guard defaults: GPU pause 80 C, resume 60 C; SSD pause 78 C, resume 65 C (the drive's warning limit is 82 C; the
controller sensor reached 73 C under CPU load). Resume needs both devices at or below their resume levels. Every
sample (GPU and SSD temperatures, state) goes to a CSV, by default in the user temp folder. Unit tests with injected
readings: `tests/test_gpu_guard.py` (no GPU, no drive access).

## Thermal policy (D18)

The owner's ruling: the GPU may run up to 80 C under heavy load. Above 80 C, throttle back to 30 W. Take cool-down
breaks between heavy sessions, and restart Windows between batches of long runs.

Device limits, as this GPU reports them (`nvidia-smi -q -d TEMPERATURE`): target temperature 87 C, slowdown 95 C,
shutdown 100 C, maximum operating 102 C. No public NVIDIA datasheet value for the Quadro RTX 4000 laptop part was
found (one search); the device's own figures above are the ones to use.

NVML's definitions of the clock event reasons (docs.nvidia.com, NVML API, group nvmlClocksEventReasons):
- SW power cap: "The clocks have been optimized to ensure not to exceed currently set power limits."
- SW thermal slowdown: the clocks are optimized so that GPU and memory temperatures stay below their maximum
  operating temperatures.
- HW slowdown, HW thermal slowdown, HW power brake: "reducing the core clocks by a factor of 2 or more".

Measured today: idle 59 to 63 C at P8 (with the statue simulation heating the chassis); the smoke tests peaked at
64 C and 21.7 W. Under load the SM clock held at 780 MHz with the SW power cap and SW thermal slowdown active at
63 C, so the platform throttles well below 80 C. The driver counters since boot: SW power capping 104,031 s (about
29 h), SW thermal slowdown 74,759 s (about 21 h), HW thermal slowdown 0.

Protocol for heavy GPU sessions:
1. On AC power, with a cooling pad and the lid open. No planner, statue or OCR job on the machine.
2. Start below 60 C. Record `python tools/gpu_guard.py status` before and after.
3. Run under the guard: `python tools/gpu_guard.py run -- <command>`. It suspends the process at 80 C and resumes
   it at 60 C. `bench_gpu.py` also waits at 80 C before each run (`--abort-at 80` stops instead).
4. One session at most 20 minutes, then cool below 60 C. Restart Windows after a batch of long runs, then read the
   power limit and clocks again before the next bench.

`tools/gpu_guard.py` only reads nvidia-smi and suspends the one process it started (or the one `--pid` names). It
never kills a process and never changes a GPU setting.

## Power limit: what this driver allows

`nvidia-smi -q -d POWER` on 2026-11-15 (driver 610.47, WDDM):

| Field | Value |
|---|---|
| Current power limit (enforced) | 30.00 W |
| Requested power limit | 80.00 W |
| Default power limit | 80.00 W |
| Min / max power limit | 1.00 W / 80.00 W |
| `power.limit` (the software limit `-pl` sets) | [N/A] |
| `power.management` | [Requested functionality has been deprecated] |

`nvidia-smi --help-query-gpu` defines the enforced limit as "the minimum of various power limiters". The software
limit already requests 80 W, so the 30 W ceiling comes from another limiter, most likely the laptop platform
(unverified: the source is not exposed to nvidia-smi). `nvidia-smi -pl 80` therefore cannot raise the ceiling above
30 W. Whether `-pl` is accepted at all on this mobile part was not tested: it needs an elevated shell.

Commands for the owner (an elevated PowerShell or cmd; nothing here was run by an agent):

```text
nvidia-smi -q -d POWER                 # read the limits (no admin needed)
nvidia-smi -pl 30                      # D18 throttle: software limit 30 W
nvidia-smi -pl 80                      # back to the default software limit
nvidia-smi -q -d POWER                 # confirm "Requested Power Limit" changed
```

If `-pl` answers that changing the power limit is not supported, the driver offers a clock lock instead, which
also needs admin rights:

```text
nvidia-smi -lgc 300,780                # cap the SM clock at 780 MHz (today's loaded clock)
nvidia-smi -rgc                        # reset the GPU clocks to default
```

A software limit or a clock lock set this way is expected to reset when the driver reloads (a reboot); check with
`nvidia-smi -q -d POWER` and `nvidia-smi -q -d CLOCK` after a restart (not verified on this machine).
