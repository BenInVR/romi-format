# PGD model builder — software specification

The *PGD model builder* ([`tools/pgd_model_builder.py`](../tools/pgd_model_builder.py))
is the test and reference software that turns a design of experiments (DOE) of
injection-moulding simulations into a reduced-order model, packaged as a
[`.romi`](romi-format.md) file.

```
 DOE database (SQLite) ─┐
 Mesh (nodes, elements) ├─►  PGD model builder  ─►  model.romi  ─►  viewers / quality-prediction apps
 Material config (JSON) ┘         │
                                  └─►  FF.txt, aa.txt, deformation exports, error report
```

## 1. Scope

| In scope | Out of scope |
|---|---|
| Static fields: final 3D displacement (warpage) of the part | Time-dependent fields (pressure, temperature curves) — see [pgd-method.md §3](pgd-method.md#3-spacetimeparameter-representation--documented-not-implemented) |
| Linear tetrahedral meshes | Other element types |
| Material families PP (2 viscosity bases) and PBT-GF25 (3 bases) | New families need new basis functions |

## 2. Inputs

### 2.1 DOE database

An SQLite file with one table named **`DOE`**, one row per simulation. Two
schemas are recognised automatically (detection on the presence of the
`ID_experience` column).

**Schema A (PP DOE)**

| Column | Type | Used | Description |
|---|---|---|---|
| `ID_experience` | INTEGER PK | yes | Experiment ID (ordering key) |
| `Matiere` | TEXT | yes | Material name — key into the material config |
| `T_process` | REAL | yes | Melt temperature, °C |
| `Debit` | REAL | yes | Injection flow rate, cm³/s |
| `P_maintien` | REAL | yes | Packing pressure, MPa |
| `Densite` | REAL | optional | Density, g/cm³ (else taken from the material config) |
| `Deformation_globale` | TEXT | yes | Displacement field, see §2.2 |
| other columns | – | no | Ignored by the builder |

**Schema B (PBT DOE)**

| Column | Type | Used | Description |
|---|---|---|---|
| `id` | INTEGER PK | yes | Experiment ID |
| `Matiere_reference` | TEXT | yes | Material name |
| `Matiere_famille` | TEXT | yes | Material family (`PBT-FV` is an alias of `PBT-GF25`) |
| `T_process`, `Debit`, `P_maintien` | TEXT/REAL | yes | As schema A |
| `Melt_density` | TEXT/REAL | optional | Density, g/cm³ |
| `Deformation_globale` | TEXT | yes | Displacement field, see §2.2 |

Reference DOEs: PP — 245 runs = 7 materials × full-factorial subset of
T ∈ {215…255 °C}, Q ∈ {14…26 cm³/s}, P ∈ {20…50 MPa}, 53 647 nodes.
PBT — 237 runs, 7 grades, 115 650 nodes.

### 2.2 `Deformation_globale` field format

Tab-separated text (UTF-8, `.` decimal separator), one header line, then one
line per node, **same node order in every row of the DOE**:

```
NodID	X_Comp.[mm]	Y_Comp.[mm]	Z_Comp.[mm]
207258	+9.20536E-01	-1.20311E-01	+3.10027E-02
...
```

### 2.3 Mesh files

| File | Format | Content |
|---|---|---|
| Nodes | CSV with header `Node,X,Y,Z` | Original node ID and coordinates (mm) |
| Elements | CSV with header `Element,N1,N2,N3,N4` | Element ID and the 4 original node IDs of each tetrahedron |

The node set must match the one of `Deformation_globale`; the order may differ
(the builder permutes the modes, see [romi-format.md §5](romi-format.md#5-node-id-tables)).

### 2.4 Material configuration

JSON file mapping every material name found in the DOE to its viscosity
descriptors. Three ways of giving them, per material:

```json
{
  "materials": {
    "MAT_DIRECT":   { "family": "PP", "densite": 0.901,
                      "a0": 10.53, "b0": -0.502, "a1": -0.00902, "b1": 0.000934 },
    "MAT_CROSSWLF": { "family": "PP", "densite": 0.903, "min_T": 200, "max_T": 270,
                      "cross_wlf": { "n": 0.3, "tau": 30000, "D1": 1e13,
                                     "D2": 263.15, "D3": 0, "A1": 28, "A2": 51.6 } },
    "MAT_CURVES":   { "family": "PP", "densite": 0.884,
                      "material_json": "materials/MAT.json" }
  }
}
```

Numerical values above are illustrative. A material JSON (`material_json`) holds raw viscosity points:

```json
{ "name": "MAT", "family": "PP",
  "data": { "shearRate": [ ... ], "temperature": [ ... ], "viscosity": [ ... ] } }
```

Units: shear rate s⁻¹, temperature °C, viscosity Pa·s. Three-basis families
use `a0, b0, c0, a1, b1, c1`. Materials present in the DOE but absent from the
config are excluded from training. Keys starting with `_` are comments.

### 2.5 Settings

| Setting | Default | Description |
|---|---|---|
| Number of modes `K` | 10 | Truncation of the separated representation |
| Model name | – | File name of the `.romi` output |
| Output directory | – | Where all outputs are written |

### 2.6 Running the builder

| Mode | Command |
|---|---|
| Graphical interface | `python tools/pgd_model_builder.py` |
| Configuration template | `python tools/pgd_model_builder.py --db DOE.db --template materials.json [--materials-dir DIR]` |
| Build | `python tools/pgd_model_builder.py --db DOE.db --config materials.json --out OUT [--nodes N.csv --elements E.csv --name NAME] [--modes 10] [--materials M1 M2 …] [--export-runs] [--export-snapshot]` |

The template lists every material of the DOE; materials whose name matches a
material JSON of `--materials-dir` point to it, the others get zero
coefficients to fill in. In the interface, materials can also be unticked to
exclude them from training.

## 3. Processing

1. **Extraction** — read the `DOE` table in read-only mode, parse every
   `Deformation_globale` into the snapshot matrix `T` of size
   `3·N_nodes × J` (XYZ interleaved).
2. **Material descriptors** — compute `(a0, b0[, c0], a1, b1[, c1])` per
   material ([pgd-method.md §5](pgd-method.md#5-viscosity-descriptors)).
3. **Grouping** — split experiments by material family; one model per family.
4. **Separated representation** — truncated SVD (deterministic start vector,
   sign of each mode fixed, so that two builds give identical files) of each family snapshot,
   `F = U_K`, `H = (Σ_K V_Kᵀ)ᵀ` ([pgd-method.md §2](pgd-method.md#2-spaceparameter-separated-representation-static-fields--supported)).
5. **Regression** — build the feature matrix Φ (11 or 14 features) and solve
   `Φ A = H` by least squares ([pgd-method.md §4](pgd-method.md#4-parametric-regression)).
6. **Validation** — rebuild every training snapshot and report errors (§4.3).
7. **Packaging** — write the mesh block, permute `F` to mesh node order,
   write `aa.bin`, `ff.bin`, `defaults.json`, `bounds.json`, node ID tables.

## 4. Outputs

### 4.1 `.romi` package

See [romi-format.md](romi-format.md). Produced when the mesh files are given.

### 4.2 Text exports

| File | Format |
|---|---|
| `Families/<FAMILY>/FF.txt` | `3·N_nodes` lines × `K` columns, fixed width `%16.7e`, DOE node order |
| `Families/<FAMILY>/aa.txt` | `P` lines × `K` columns, `%16.7e` |
| `Node_IDs.txt` | Header `NodeID`, one ID per line, DOE node order |
| `Deformations/Export_Deformation_ID<n>.txt` | Same format as §2.2, one file per experiment (optional) |
| `Deformations_Globales.txt` | Snapshot matrix `T`, tab-separated, `%.10g` (optional) |

### 4.3 Quality report (log)

For each family:

- singular value `σ_k` and cumulative energy of each mode;
- rank of the feature matrix Φ;
- global relative error `‖T − F(ΦA)ᵀ‖_F / ‖T‖_F`;
- per-experiment relative error `‖T_j − T̂_j‖ / ‖T_j‖` (min / mean / max);
- the same per material.

### 4.4 Indicative accuracy (PP DOE)

> Indicative only: accuracy depends on the DOE (number and spread of runs,
> materials) and on the number of modes `K`. Reproduce with
> `tools/accuracy_study.py`.

PP DOE: 245 runs, 7 material entries (4 distinct viscosity laws, densities
0.884–0.923 g/cm³), 160 941 DOFs. Error of a run = `‖u − û‖ / ‖u‖` over the
whole field, in %.

| K | Energy captured | Projection only¹ | Training (mean / max) | Leave-one-out (mean / max) |
|---|---|---|---|---|
| 2 | 99.972 % | 1.61 | 1.83 / 3.99 | 1.86 / 4.05 |
| 4 | 99.991 % | 0.92 | 1.38 / 3.10 | 1.42 / 3.24 |
| 6 | 99.996 % | 0.58 | 1.24 / 3.00 | 1.29 / 3.15 |
| 8 | 99.998 % | 0.45 | 1.22 / 2.98 | 1.27 / 3.14 |
| **10** | **99.998 %** | **0.38** | **1.21 / 2.96** | **1.26 / 3.11** |
| 15 | 99.999 % | 0.30 | 1.20 / 2.96 | 1.25 / 3.11 |

¹ Error of the truncated decomposition alone, with the exact weights `H` (no regression).

Reading:

- **Process parameters (interpolation inside the DOE)**: about 1.3 % mean
  error on runs not used for training. Beyond 6–8 modes the error is limited
  by the regression, not by the number of modes.
- **New material (leave-one-material-out, K = 10)**: all runs of one material
  entry are removed from training, then predicted.

  | Held-out material | Density (g/cm³) | a(235 °C) | b(235 °C) | Mean error |
  |---|---|---|---|---|
  | RF365MO (2 entries) | 0.903 / 0.901 | 7.36 | 0.225 | 3.4 % |
  | PPC5660 + RF365MO blend (2 entries) | 0.897 / 0.901 | 7.74 | 0.035 | 3.8–4.6 % |
  | PPC5660, generic | 0.901 | 8.41 | −0.282 | 14 % |
  | PPC5660, IPC | 0.884 | 8.41 | −0.282 | 46 % |
  | Recycled PP (rPPC10) | 0.923 | 7.73 | 0.033 | 436 % |

  A new material close to the DOE materials is predicted within a few
  percent. When the held-out material is alone at one end of the descriptor
  space (the only density above 0.903 for the recycled grade, the lowest
  density and most extreme viscosity law for PPC5660-IPC), the quadratic
  regression extrapolates and the error explodes. With only 4 distinct
  viscosity laws in this DOE, this behaviour is not fully predictable from
  the descriptors alone. Clients must keep the inputs inside `bounds.json`
  (the web viewer enforces it), and a new material should lie within the
  range of the DOE materials.

## 5. Acceptance tests

| # | Test | Pass criterion |
|---|---|---|
| T1 | Read a `.romi` with `tools/romi_reader.py` | Mesh and every family load; shape checks pass |
| T2 | Mesh v1 and v2 files | Both detected; v2 exposes the original node IDs |
| T3 | Rebuild a training point (`x` from the DOE) | Relative error equal to the builder's per-experiment report |
| T4 | Evaluate at `defaults.json` | Finite field, magnitude in the range of the DOE |
| T5 | Leave-one-out and leave-one-material-out (`tools/accuracy_study.py`) | Error of the held-out runs reported (generalisation), see §4.4 |
| T6 | Cross-check a client implementation (web viewer, Unity viewer) | Same displacement as the reference reader within float32 precision |
| T7 | Industrial use | Model used by an industrial end user of the project on its own part (PBT-GF25 family); positive qualitative feedback, no formal test report |

## 6. Runtime requirements

- Python ≥ 3.10, `numpy`; `scipy` optional (faster truncated SVD); `tkinter`
  for the graphical interface only.
- Memory: about `8 · 3·N_nodes · J` bytes for the snapshot (~ 320 MB for the PP DOE).
