# The `.romi` file format

**Version:** 2 (mesh block v2, backward compatible with v1)
**Status:** stable
**Reference reader:** [`tools/romi_reader.py`](../tools/romi_reader.py)
**Reference writer:** [`tools/pgd_model_builder.py`](../tools/pgd_model_builder.py) → `export_romi_package()`

A `.romi` (*Reduced Order Model for Injection*) file is a self-contained package that holds:

- the tetrahedral finite-element mesh of the moulded part, and
- for each material family, the separated representation of the displacement
  field (spatial modes `F` and regression coefficients `A`, see
  [pgd-method.md](pgd-method.md)).

A consumer can rebuild the full 3D displacement field of the part, for any
process and material parameters, with a single matrix–vector product.

## 1. Container

A `.romi` file is a standard **ZIP archive** (deflate compression). Entries:

| Entry | Required | Content |
|---|---|---|
| `model` | yes | Binary mesh block (§2) |
| `families/<FAMILY>/aa.bin` | yes, ≥ 1 family | Regression coefficient matrix `A` (§3) |
| `families/<FAMILY>/ff.bin` | yes, ≥ 1 family | Spatial mode matrix `F` (§3) |
| `defaults.json` | no | Default parameter values per family (§4.1) |
| `bounds.json` | no | Validity range of the process parameters (§4.2) |
| `csv_node_ids.bin` | no | Node IDs in mesh order (§5) |
| `blob_node_ids.bin` | no | Node IDs in DOE result order (§5) |

`<FAMILY>` is a material family identifier, e.g. `PP`, `PBT-GF25`. A file can
hold several families. Consumers must ignore unknown entries.

**Conventions for every binary entry**

- Byte order: **little-endian**
- `int32`: two's-complement 32-bit signed integer
- `int64`: two's-complement 64-bit signed integer
- `float32`: IEEE-754 binary32
- Units: millimetres for coordinates and displacements

## 2. Mesh block (`model`)

### 2.1 Version 2 (current)

| Offset | Type | Count | Field |
|---|---|---|---|
| 0 | int32 | 1 | `n_nodes` |
| 4 | int32 | 1 | `n_elements` |
| 8 | int32 | 1 | `has_original_ids` — `0` or `1` |
| 12 | float32 | `3·n_nodes` | Node positions, `X0 Y0 Z0 X1 Y1 Z1 …` (mm) |
| … | int32 | `n_nodes` | Original node IDs — **only if `has_original_ids == 1`** |
| … | int32 | `4·n_elements` | Connectivity: 4 node indices per linear tetrahedron, **0-based**, referencing the position array |

Total size: `12 + 12·n_nodes + 4·n_nodes·has_original_ids + 16·n_elements` bytes.

*Original node IDs* are the identifiers of the source simulation software
(e.g. `207258…`). They let a client store measurement or inspection
definitions against stable IDs that survive a regeneration of the file.

### 2.2 Version 1 (legacy)

| Offset | Type | Count | Field |
|---|---|---|---|
| 0 | int32 | 1 | `n_nodes` |
| 4 | int32 | 1 | `n_elements` |
| 8 | float32 | `3·n_nodes` | Node positions |
| … | int32 | `4·n_elements` | Connectivity (0-based) |

### 2.3 Telling v1 and v2 apart

There is no magic number. A reader must:

1. read the int32 at offset 8 as `flag`;
2. if `flag ∈ {0, 1}` **and** the entry size equals the v2 size formula, it is v2;
3. else, if the entry size equals `8 + 12·n_nodes + 16·n_elements`, it is v1;
4. else, reject the file.

Step 2 is reliable because in a v1 file offset 8 holds the X coordinate of the
first node, whose bit pattern is almost never 0 or 1; the size check removes
the remaining ambiguity.

## 3. Reduced model of a family

Both `aa.bin` and `ff.bin` use the same **matrix encoding**:

| Offset | Type | Count | Field |
|---|---|---|---|
| 0 | int32 | 1 | `rows` |
| 4 | int32 | 1 | `cols` |
| 8 | float32 | `rows·cols` | Values, **row-major** |

### 3.1 `ff.bin` — spatial modes `F`

- Shape: `(3·n_nodes, K)`, where `K` is the number of modes (10 in the delivered models).
- Row `3i + c` holds component `c ∈ {X, Y, Z}` of node `i`: **XYZ interleaved**.
- Row order follows **the node order of the `model` block** (the writer
  permutes the rows when the DOE results use a different node order, see §5).
- Column `k` is the spatial mode `F_k(x)`. The modes are orthonormal. The
  reference writer makes the largest-magnitude entry of each mode positive
  (the sign of a mode and of its weights is otherwise arbitrary).

### 3.2 `aa.bin` — regression coefficients `A`

- Shape: `(P, K)`, where `P` is the number of regression features.
- Column `k` holds the coefficients that give the parametric weight `H_k(p)`.
- `P = 11` for two-basis viscosity families (PP), `P = 14` for three-basis
  families (PBT-GF25). Feature order is fixed (§3.3).

### 3.3 Feature vector and reconstruction

With the parameters defined in [pgd-method.md §4](pgd-method.md#4-parametric-regression):

| Index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Feature | 1 | x1 | x2 | x3 | x4 | x5 | x6 | x1·x2 | x1·x3 | x1² | x2² | x7 | x1·x7 | x7² |

Features 11–13 exist only when `P = 14`.

```
H = φ(p)ᵀ · A          (1×P)·(P×K) → K weights
u = F · Hᵀ             (3·n_nodes × K)·(K) → displacement vector
u_node_i = (u[3i], u[3i+1], u[3i+2])   in mm
deformed position = position_i + u_node_i
```

## 4. JSON metadata

### 4.1 `defaults.json`

Default parameters per family (median of the DOE). Keys `x1…x7` as in §3.3.

```json
{
  "PBT-GF25": { "x1": 1.3446, "x2": -8.6902, "x3": 0.3587,
                "x4": 250.0, "x5": 125.0, "x6": 60.0, "x7": 0.00296 }
}
```

### 4.2 `bounds.json`

Range of the DOE, i.e. the validity domain of the model. Clients should keep
the inputs inside it: the regression is not reliable in extrapolation (see software-spec.md §4.4).

```json
{
  "temperature":     { "min": 240.0,  "max": 260.0,  "defaultValue": 250.0 },
  "flowRate":        { "min": 75.0,   "max": 175.0,  "defaultValue": 125.0 },
  "packingPressure": { "min": 50.0,   "max": 70.0,   "defaultValue": 60.0 },
  "density":         { "min": 1.1759, "max": 1.4614, "defaultValue": 1.3446 }
}
```

Units: °C, cm³/s, MPa, g/cm³.

## 5. Node ID tables

| Entry | Type | Content |
|---|---|---|
| `csv_node_ids.bin` | int64[`n_nodes`] | Original node ID of each mesh node, in `model` order |
| `blob_node_ids.bin` | int64[`n_nodes`] | Original node ID of each row triplet in the DOE result files |

No header; the count is `entry_size / 8`. These tables document the permutation
applied to `ff.bin`. Since mesh v2, `csv_node_ids.bin` duplicates the original
IDs stored in `model`.

## 6. Reader checklist

1. Open the ZIP, read `model`, detect v1/v2 (§2.3).
2. For each `families/<F>/` directory, read `aa.bin` and `ff.bin`; check that
   `aa.cols == ff.cols` and `ff.rows == 3·n_nodes`.
3. Read `bounds.json` and `defaults.json` if present.
4. For given parameters, build φ (§3.3), compute `H = φᵀA` then `u = F·H`.

`float32` storage gives ~7 significant digits, well below the reduced-model error.

## 7. Versioning

| Version | Date | Change |
|---|---|---|
| 1 | 2025 | Initial format: mesh + families + JSON metadata |
| 2 | 2026-09 | `has_original_ids` flag and original node ID table in `model` |
