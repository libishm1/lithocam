# Wire pipeline example data

Every file here is written by `python examples/wire_pipeline.py --prepare` from the project's own designed parts.
No file comes from a third party. Licence: Apache-2.0, as the rest of the repository.

| Part | Source |
|---|---|
| `twisted_column.*` | `python/tests/data/step_ruled/twisted_column.step` |
| `hypar_block.*` | `examples/parts/hypar_block.py` at its example parameters |

Per part: the mesh (`.stl`), the ruled faces (`_ruled.json`, `lithocam.ruled`) and the face adjacency
(`_adjacency.json`, `lithocam.wireplan.groups`).
