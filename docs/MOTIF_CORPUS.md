# Relief examples from the motif corpus

The author's motif corpus is a set of temple bas-relief meshes reconstructed from photographs with Depth Anything 3:
Libish Murugesan (2026), "3D Mesh Corpus: Tamil Temple Bas-Relief Motifs, 4 temples, Brihadeshwara, Rajagopalaswamy in
Thanjavur, Narashimaswamy Namakal and Kulavilakkamman Temples, Kalamangalam (Depth_Anything_3_Motifs_CLI)", Zenodo,
doi 10.5281/zenodo.19846595, licence CC BY 4.0 (checked on the Zenodo record, 2026-11-14). The depth is relative
(monocular), so the relief depth of a panel is a design choice, not a survey.

| Piece | Where |
|---|---|
| Catalogue, range-request fetch, checksums, cache | `python/src/lithocam/motifs.py` |
| Example: fetch, height field, station, scan compare, simulation | `examples/motif_corpus_relief.py` |
| Tests (offline) | `python/tests/test_motifs.py` |

## Nothing in the repository

The corpus is fetched at run time and never committed. Its archives are 1.6 to 6.7 GB, so `motifs.fetch` reads only
the wanted STL out of a ZIP on Zenodo with HTTP range requests (the ZIP64 central directory, the local header, the
deflated data), inflates it into the user cache (`%LOCALAPPDATA%/lithocam/data/motif_corpus` on Windows,
`$XDG_CACHE_HOME/lithocam/motif_corpus` or `~/.cache/lithocam/motif_corpus` elsewhere; `LITHOCAM_DATA` overrides) and
checks the size and CRC-32 against the archive's directory and the size, CRC-32 and SHA-256 against
`motifs.CATALOG`. A cached file is reused when its SHA-256 matches. A cache inside the repository is refused. The
photographs and figures in the archives are not read.

## The panels

`python examples/motif_corpus_relief.py --list` prints the catalogue (three Kalamangalam panels, 123-269 MB each
uncompressed, 53-90 MB transferred). The checksums were taken from the Zenodo files on 2026-11-14.

## The example

    python examples/motif_corpus_relief.py --fetch [--panel kalamangalam_121101] [--out DIR] [--simulate] [--stock]

1. Fetch and check the panel.
2. Level the mesh (robust plane under the relief), raster the largest centred square to a 256 x 256 height field
   (highest z per cell, holes filled from the nearest cells), normalise the relief to 0..12 mm and save it with its
   credit and licence in the cache (`<panel>_relief.npz`), a 300 x 300 mm panel on a 30 mm base.
3. Write a UR10e station (program "Relief"): face with lead-in and lead-out arcs (docs/EDGE_RULES.md), z-level
   roughing, steep / shallow semi-finishing, 5-axis surfacing. Feeds and speeds are EXAMPLE values. The station's part
   path is `${LITHOCAM_DATA}/motif_corpus/...`, so it opens on any machine that has fetched the panel.
4. Scan compare: the corpus mesh, put in the panel frame by the same levelling and scaling, against the planned part
   (lithocam.scanreg.compare): the departure of the plan from the reconstruction (raster, hole filling, the clipped
   0.5 % and 0.1 % tails).
5. `--simulate` expands the program on the coarse check grid (stride 8, wide stepovers) and prints the lead-arc report
   and the time estimate (docs/ESTIMATE.md); `--stock` also cuts the voxel stock and compares milled with design.

Credit line written into every output: see `motifs.CREDIT`.
