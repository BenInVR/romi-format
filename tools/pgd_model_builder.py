"""
pgd_model_builder.py
====================
Reference builder of R3GROUP reduced-order models (.romi) for injection moulding.

Pipeline (see docs/software-spec.md and docs/pgd-method.md):

1. read the displacement field of every run of a DOE (SQLite table ``DOE``);
2. compute the viscosity descriptors of each material: projection of
   log10(viscosity) on the family basis functions F1, F2 (, F3);
3. per material family, truncated SVD of the snapshot matrix -> spatial modes F
   and parametric weights H;
4. least-squares polynomial regression of H on the process / material
   parameters -> coefficient matrix A;
5. write FF.txt / aa.txt and, when a mesh is given, the .romi package
   (format: docs/romi-format.md).

Usage
-----
Graphical interface::

    python pgd_model_builder.py

Command line::

    python pgd_model_builder.py --db DOE.db --config materials.json --out OUT_DIR \\
        [--nodes nodes.csv --elements elements.csv --name MODEL_NAME] [--modes 10]

    python pgd_model_builder.py --db DOE.db --template OUT_DIR/material_config.json \\
        [--materials-dir DIR]      # write a material configuration template

Dependencies: numpy. Optional: scipy (faster truncated SVD), tkinter (GUI).
"""

import argparse
import io
import json
import re
import sqlite3
import struct
import threading
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

HAS_SCIPY = False
try:
    import contextlib
    import os
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(os.devnull, "w") as _dn, contextlib.redirect_stderr(_dn):
            from scipy.sparse.linalg import svds as _scipy_svds
    HAS_SCIPY = True
except Exception:
    pass

# ── Viscosity basis functions per material family ────────────────
# log10(eta) = a*F1(g) + b*F2(g) [+ c*F3(g)],  x = log10(shear rate)
# a = a0 + a1*T, b = b0 + b1*T [, c = c0 + c1*T], T in degC.
# Coefficients are given from the highest degree down to x^0.

FAMILY_BASIS = {
    "PP": {
        "n_basis": 2,
        "coefs": [
            np.array([0.001689650893807, -0.020141973523350, -0.011548758215166, 0.402116129240042]),
            np.array([-0.004062128094291, 0.059407219948120, -0.301000855109094,
                      0.506096838186120, 0.247997234554958, -0.787542221111500]),
        ],
    },
    "PBT-GF25": {
        "n_basis": 3,
        "coefs": [
            np.array([-0.000027531836391, 0.000053358631797, 0.001520790581399,
                      -0.000235609185578, 0.004058513778416, -0.296742750606145]),
            np.array([-0.002024990920195, 0.023168087601619, -0.073424311955460,
                      0.030009085515556, -0.094468735857169, 0.535720822650723]),
            np.array([0.000800391014453, 0.001378812379281, -0.089704147862658,
                      0.292345063011461, 0.048829970703885, -0.403384145809666]),
        ],
    },
}

# Family names found in DOE databases that map to a basis above.
FAMILY_ALIASES = {
    "PBT-FV": "PBT-GF25",
}

# Shear rates (1/s) used to sample a Cross-WLF law before fitting.
SHEAR_RATES = np.array([
    1, 10, 50, 100, 200, 300, 1000, 2000,
    5500, 6000, 6500, 7000, 8000, 8500, 9000, 9500, 10000, 100000,
], dtype=np.float64)


def resolve_family(name):
    """Map a family alias to its canonical name (e.g. PBT-FV -> PBT-GF25)."""
    return FAMILY_ALIASES.get(name, name)


def eval_basis(gamma, family="PP"):
    """Evaluate the basis functions of a family. Returns [F1(gamma), F2(gamma), ...]."""
    fb = FAMILY_BASIS.get(resolve_family(family), FAMILY_BASIS["PP"])
    x = np.log10(np.asarray(gamma, dtype=np.float64))
    return [np.polyval(c, x) for c in fb["coefs"]]


def compute_ab_from_viscosity(gamma, T, V, family="PP"):
    """Fit the viscosity descriptors of a material on measured points.

    Solves in the least-squares sense
        [F1, F2(, F3), F1*T, F2*T(, F3*T)] . x = log10(V)
    Returns (a0, b0, a1, b1) for 2 bases, (a0, b0, c0, a1, b1, c1) for 3 bases.
    gamma in 1/s, T in degC, V in Pa.s.
    """
    gamma = np.asarray(gamma, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)

    bases = eval_basis(gamma, family)
    A = np.column_stack(bases + [f * T for f in bases])
    x, *_ = np.linalg.lstsq(A, np.log10(V), rcond=None)
    return tuple(x)


def cross_wlf_viscosity(gamma, T_celsius, n, tau, D1, D2, D3, A1, A2):
    """Cross-WLF viscosity (Pa.s). The pressure term D3*p is neglected (p = 0)."""
    T_K = T_celsius + 273.15
    dT = T_K - D2
    eta0 = D1 * np.exp(-A1 * dT / (A2 + dT))
    return eta0 / (1.0 + (eta0 * gamma / tau) ** (1.0 - n))


def compute_ab_from_crosswlf(cwlf, min_T, max_T, family="PP"):
    """Viscosity descriptors from Cross-WLF parameters.

    The law is sampled at SHEAR_RATES x {min_T, (min_T+max_T)/2, max_T}
    (54 points), then fitted with compute_ab_from_viscosity().
    """
    gammas, temperatures, viscosities = [], [], []
    for T in (min_T, (min_T + max_T) / 2.0, max_T):
        for g in SHEAR_RATES:
            gammas.append(g)
            temperatures.append(T)
            viscosities.append(max(cross_wlf_viscosity(g, T, **cwlf), 1e-30))
    return compute_ab_from_viscosity(gammas, temperatures, viscosities, family=family)


# ── DOE database reading ─────────────────────────────────────────

_RE_NODEID = re.compile(r"^\d+\t", re.MULTILINE)
_RE_WS = re.compile(r"[\t\r\n ]+")


def _ensure_str(blob):
    """Return the field as str (some databases store it as bytes)."""
    return blob.decode("utf-8") if isinstance(blob, (bytes, bytearray)) else blob


def _parse_blob(blob, n_nodes):
    """Parse a Deformation_globale field -> (n_nodes, 3) float64.

    Format: one header line, then 'NodeID<TAB>X<TAB>Y<TAB>Z' per node. The node
    IDs are stripped with a regex and the numbers parsed at C speed.
    """
    blob = _ensure_str(blob)
    body = blob[blob.index("\n") + 1:]
    flat = _RE_WS.sub(" ", _RE_NODEID.sub("", body)).strip()
    vals = np.array(flat.split(" "), dtype=np.float64) if flat else np.empty(0)
    if vals.size != n_nodes * 3:
        raise ValueError(f"Deformation_globale has {vals.size // 3} nodes, expected {n_nodes}")
    return vals.reshape(n_nodes, 3)


def _extract_node_ids(blob, n_nodes):
    """Node IDs of a Deformation_globale field, in file order."""
    lines = _ensure_str(blob).strip().split("\n")
    return np.array([int(lines[i + 1].split("\t", 1)[0]) for i in range(n_nodes)], dtype=np.int64)


def _detect_schema(cur):
    """Detect which of the two supported DOE table schemas is used.

    Schema 'PP'  : ID_experience, Matiere, Densite, ...
    Schema 'PBT' : id, Matiere_reference, Matiere_famille, Melt_density, ...
    """
    cur.execute("PRAGMA table_info(DOE)")
    col_set = {r[1] for r in cur.fetchall()}

    if "ID_experience" in col_set:
        return {
            "type": "PP",
            "id_col": "ID_experience",
            "matiere_col": "Matiere",
            "famille_col": None,
            "densite_col": "Densite" if "Densite" in col_set else None,
            "order_col": "ID_experience",
        }
    return {
        "type": "PBT",
        "id_col": "id",
        "matiere_col": "Matiere_reference",
        "famille_col": "Matiere_famille",
        "densite_col": "Melt_density" if "Melt_density" in col_set else None,
        "order_col": "id",
    }


def extract_from_db(db_path, log, progress=None):
    """Read the DOE table (read-only).

    Returns (experiments, node_ids, snapshot):
    - experiments: list of dicts {id, matiere, famille, T_process, debit, P_maintien, densite}
    - node_ids: node IDs in the order of the Deformation_globale fields
    - snapshot: (3*n_nodes, n_runs) matrix, XYZ interleaved per node

    All runs must list the nodes in the same order; this is checked on the
    first and last node ID of every run.
    """
    t0 = time.time()
    log("Opening the database...")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = conn.cursor()

    schema = _detect_schema(cur)
    log(f"Schema: {schema['type']} (material={schema['matiere_col']}, density={schema['densite_col']})")

    cur.execute("SELECT COUNT(*) FROM DOE")
    n_exp = cur.fetchone()[0]

    cur.execute("SELECT Deformation_globale FROM DOE LIMIT 1")
    blob0 = _ensure_str(cur.fetchone()[0])
    n_nodes = blob0.strip().count("\n")
    log(f"{n_exp} runs, {n_nodes} nodes, {n_nodes * 3} DOFs")

    node_ids = _extract_node_ids(blob0, n_nodes)
    first_last = (int(node_ids[0]), int(node_ids[-1]))

    cols = [schema["id_col"], schema["matiere_col"], "T_process", "Debit", "P_maintien"]
    if schema["famille_col"]:
        cols.append(schema["famille_col"])
    if schema["densite_col"]:
        cols.append(schema["densite_col"])
    cols.append("Deformation_globale")
    cur.execute(f"SELECT {', '.join(cols)} FROM DOE ORDER BY {schema['order_col']}")

    snapshot = np.empty((n_nodes * 3, n_exp), dtype=np.float64)
    experiments = []

    log("Parsing displacement fields...")
    for idx in range(n_exp):
        row = list(cur.fetchone())
        eid, mat, tp, deb, pm = row[:5]
        rest = row[5:]
        famille = rest.pop(0) if schema["famille_col"] else None
        dens = rest.pop(0) if schema["densite_col"] else None
        blob = _ensure_str(rest.pop(0))

        lines = blob.strip().split("\n")
        ids = (int(lines[1].split("\t", 1)[0]), int(lines[-1].split("\t", 1)[0]))
        if ids != first_last:
            raise ValueError(f"run {eid}: node order differs from the first run")

        data = _parse_blob(blob, n_nodes)
        snapshot[0::3, idx] = data[:, 0]
        snapshot[1::3, idx] = data[:, 1]
        snapshot[2::3, idx] = data[:, 2]

        experiments.append({
            "id": int(eid),
            "matiere": str(mat),
            "famille": resolve_family(str(famille)) if famille else None,
            "T_process": float(tp),
            "debit": float(deb),
            "P_maintien": float(pm),
            "densite": float(dens) if dens not in (None, "") else None,
        })

        if progress and (idx % 5 == 0 or idx == n_exp - 1):
            progress(idx + 1, n_exp)
        if (idx + 1) % 50 == 0 or idx == n_exp - 1:
            log(f"  {idx + 1}/{n_exp}  ({time.time() - t0:.1f}s)")

    conn.close()
    log(f"Extraction done: {time.time() - t0:.1f}s")
    return experiments, node_ids, snapshot


# ── Reduced model ────────────────────────────────────────────────

def _density(e, mc):
    """Density of a run: DOE column if present, else the material configuration."""
    d = e["densite"] if e["densite"] is not None else mc.get("densite")
    if d is None:
        raise ValueError(f"no density for material '{e['matiere']}' (DOE column or 'densite' in the config)")
    return float(d)


def _feature_row(e, mc):
    """Regression features of a run (order fixed by docs/romi-format.md section 3.3).

    2 bases (PP)  -> 11 features: [1, x1, x2, x3, x4, x5, x6, x1*x2, x1*x3, x1^2, x2^2]
    3 bases (PBT) -> 14 features: the same + [x7, x1*x7, x7^2]
    x1 density, x2 = a(T), x3 = b(T), x4 T_process, x5 flow rate, x6 packing pressure, x7 = c(T)
    """
    x1 = _density(e, mc)
    x2 = mc["a0"] + mc["a1"] * e["T_process"]
    x3 = mc["b0"] + mc["b1"] * e["T_process"]
    x4 = e["T_process"]
    x5 = e["debit"]
    x6 = e["P_maintien"]
    row = [1, x1, x2, x3, x4, x5, x6, x1 * x2, x1 * x3, x1 ** 2, x2 ** 2]
    if mc.get("n_basis", 2) >= 3:
        x7 = mc["c0"] + mc["c1"] * e["T_process"]
        row += [x7, x1 * x7, x7 ** 2]
    return row


def _n_features_for_family(family):
    """Number of regression features of a family (11 for 2 bases, 14 for 3)."""
    nb = FAMILY_BASIS.get(family, FAMILY_BASIS["PP"])["n_basis"]
    return 11 + 3 * (nb - 2)


def _svd_truncated(matrix, n_modes, log):
    """Leading n_modes singular triplets (scipy.svds when available)."""
    t_svd = time.time()
    if HAS_SCIPY and min(matrix.shape) > n_modes + 2:
        # fixed start vector: ARPACK otherwise starts from a random one
        U, S, Vt = _scipy_svds(matrix, k=n_modes, v0=np.ones(min(matrix.shape)))
        order = np.argsort(S)[::-1]
        U, S, Vt = U[:, order], S[order], Vt[order, :]
        log(f"  SVD scipy.svds: {time.time() - t_svd:.1f}s")
    else:
        Uf, Sf, Vtf = np.linalg.svd(matrix, full_matrices=False)
        U, S, Vt = Uf[:, :n_modes], Sf[:n_modes], Vtf[:n_modes, :]
        log(f"  SVD numpy: {time.time() - t_svd:.1f}s")
    # The sign of each (U_k, V_k) pair is arbitrary: make the largest entry of
    # every spatial mode positive so that repeated builds give identical files.
    signs = np.sign(U[np.argmax(np.abs(U), axis=0), np.arange(U.shape[1])])
    signs[signs == 0] = 1
    return U * signs, S, Vt * signs[:, None]


def _family_of(mc, e):
    return resolve_family(mc.get("family") or e.get("famille") or "PP")


def compute_model(snapshot, experiments, mat_config, n_modes, log):
    """Build one reduced model per material family.

    Runs whose material is absent from mat_config are excluded.
    Returns {family: (FF, aa, run_indices)} with FF (3*n_nodes, K) and aa (P, K).
    """
    t0 = time.time()

    families_in_data = {}
    skipped = set()
    for i, e in enumerate(experiments):
        if e["matiere"] not in mat_config:
            skipped.add(e["matiere"])
            continue
        families_in_data.setdefault(_family_of(mat_config[e["matiere"]], e), []).append(i)

    if skipped:
        log(f"Materials excluded (absent from the configuration): {', '.join(sorted(skipped))}")
    if not families_in_data:
        raise ValueError("no run left: none of the DOE materials is in the configuration")
    log(", ".join(f"family {f}: {len(idx)} runs" for f, idx in families_in_data.items()))

    results = {}
    for fam, indices in families_in_data.items():
        n_fam = len(indices)
        sub_snap = snapshot[:, indices]
        sub_exps = [experiments[i] for i in indices]
        n_feat = _n_features_for_family(fam)
        k = min(n_modes, n_fam)
        if k < n_modes:
            log(f"  only {n_fam} runs: number of modes reduced to {k}")

        log(f"\n== Family {fam} ({n_fam} runs) ==")
        log(f"Truncated SVD: {sub_snap.shape[0]}x{n_fam} -> {k} modes...")
        U, S, Vt = _svd_truncated(sub_snap, k, log)
        FF = U
        weights = (S[:, None] * Vt).T                     # H: (n_runs, K)

        total_sq = np.linalg.norm(sub_snap, "fro") ** 2
        cum_energy = np.cumsum(S ** 2) / total_sq * 100
        for j in range(k):
            log(f"    Mode {j + 1:2d}: sigma={S[j]:.4e}  cumulative energy={cum_energy[j]:.4f}%")

        log(f"Polynomial regression ({n_feat} features, least squares)...")
        Phi = np.array([_feature_row(e, mat_config[e["matiere"]]) for e in sub_exps], dtype=np.float64)
        if Phi.shape[1] != n_feat:
            raise ValueError(f"family {fam}: materials have {Phi.shape[1]} features, expected {n_feat} "
                             "(check n_basis / c0, c1 in the configuration)")
        aa, _, rank, _ = np.linalg.lstsq(Phi, weights, rcond=None)
        log(f"  Rank of Phi: {rank}/{n_feat}")
        if rank < n_feat:
            log("  WARNING: rank-deficient features (too few distinct materials / process levels)")

        pred = FF @ (Phi @ aa).T
        err_rel = np.linalg.norm(sub_snap - pred) / np.linalg.norm(sub_snap) * 100
        log(f"  Global relative error: {err_rel:.4f}%")

        err_per_exp = (np.linalg.norm(sub_snap - pred, axis=0)
                       / np.maximum(np.linalg.norm(sub_snap, axis=0), 1e-30) * 100)
        log(f"  Error per run: min={err_per_exp.min():.3f}%  mean={err_per_exp.mean():.3f}%  "
            f"max={err_per_exp.max():.3f}%")

        mat_groups = {}
        for j, e in enumerate(sub_exps):
            mat_groups.setdefault(e["matiere"], []).append(j)
        for mat, jj in sorted(mat_groups.items()):
            sub_err = err_per_exp[jj]
            log(f"    {mat:25s}: mean={sub_err.mean():.3f}%  max={sub_err.max():.3f}%  ({len(jj)} runs)")

        results[fam] = (FF, aa, indices)

    log(f"\nModel(s) computed in {time.time() - t0:.1f}s")
    return results


# ── Text exports ─────────────────────────────────────────────────

def export_individual_deformations(experiments, node_ids, snapshot, out_dir, log, progress=None):
    """One file per run: Deformations/Export_Deformation_ID<n>.txt (DOE field format)."""
    t0 = time.time()
    d = Path(out_dir) / "Deformations"
    d.mkdir(parents=True, exist_ok=True)
    n_exp = len(experiments)
    log(f"Writing {n_exp} displacement files...")

    for idx, e in enumerate(experiments):
        col = snapshot[:, idx]
        arr = np.column_stack([node_ids, col[0::3], col[1::3], col[2::3]])
        np.savetxt(
            str(d / f"Export_Deformation_ID{e['id']}.txt"), arr,
            fmt=["%d", "%+.5E", "%+.5E", "%+.5E"], delimiter="\t",
            header="NodID\tX_Comp.[mm]\tY_Comp.[mm]\tZ_Comp.[mm]", comments="",
        )
        if progress and (idx % 10 == 0 or idx == n_exp - 1):
            progress(idx + 1, n_exp)

    log(f"Individual displacement files: {time.time() - t0:.1f}s")


def export_combined_matrix(snapshot, out_dir, log):
    """Snapshot matrix (3*n_nodes x n_runs) -> Deformations_Globales.txt."""
    t0 = time.time()
    path = Path(out_dir) / "Deformations_Globales.txt"
    log(f"Writing snapshot matrix {snapshot.shape[0]}x{snapshot.shape[1]}...")
    np.savetxt(str(path), snapshot, delimiter="\t", fmt="%.10g")
    log(f"Snapshot matrix: {time.time() - t0:.1f}s")


def export_model_files(model_results, out_dir, log):
    """Families/<family>/FF.txt and aa.txt (DOE node order)."""
    out = Path(out_dir)
    for fam, (FF, aa, _indices) in model_results.items():
        fam_dir = out / "Families" / fam
        fam_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(str(fam_dir / "FF.txt"), FF, fmt="%16.7e", delimiter="")
        np.savetxt(str(fam_dir / "aa.txt"), aa, fmt="%16.7e", delimiter="")
        log(f"  {fam}/FF.txt ({FF.shape[0]}x{FF.shape[1]}), {fam}/aa.txt ({aa.shape[0]}x{aa.shape[1]})")


def export_node_ids(node_ids, out_dir, log):
    """Node_IDs.txt: node IDs in DOE order."""
    path = Path(out_dir) / "Node_IDs.txt"
    np.savetxt(str(path), node_ids, fmt="%d", header="NodeID", comments="")
    log(f"Node IDs: {path}")


# ── .romi package ────────────────────────────────────────────────

def create_model_binary(nodes_path, elements_path, log):
    """Build the 'model' mesh block (docs/romi-format.md section 2, version 2).

    nodes_path    : CSV 'Node,X,Y,Z' with header (original node IDs, mm)
    elements_path : CSV 'Element,N1,N2,N3,N4' with header (linear tetrahedra)

    Layout (little-endian): int32 n_nodes, int32 n_elements, int32 has_original_ids (=1),
    float32[3*n_nodes] positions, int32[n_nodes] original IDs,
    int32[4*n_elements] connectivity (0-based indices into the positions).

    Returns (binary_data, csv_node_ids), csv_node_ids being the node order of
    the mesh (needed to reorder FF).
    """
    log("Building the mesh block...")
    raw = np.loadtxt(str(nodes_path), delimiter=",", skiprows=1)
    if raw.ndim != 2 or raw.shape[1] < 4:
        raise ValueError(f"the nodes file must have 4 columns (Node,X,Y,Z), found shape {raw.shape}")
    node_ids = raw[:, 0].astype(np.int64)
    positions = raw[:, 1:4].astype(np.float32)
    n_nodes = len(node_ids)
    if np.any(node_ids > np.iinfo(np.int32).max) or np.any(node_ids < 0):
        raise ValueError("node IDs must fit in a non-negative int32")

    lookup = np.full(int(node_ids.max()) + 1, -1, dtype=np.int32)
    lookup[node_ids] = np.arange(n_nodes, dtype=np.int32)

    elem_nodes = np.loadtxt(str(elements_path), delimiter=",", skiprows=1, dtype=np.int64)[:, 1:5]
    n_elements = len(elem_nodes)
    if elem_nodes.max() >= len(lookup) or elem_nodes.min() < 0:
        raise ValueError("the elements file references node IDs absent from the nodes file")
    connectivity = lookup[elem_nodes]
    if np.any(connectivity < 0):
        raise ValueError(f"{int(np.sum(connectivity < 0))} element node references are absent from the nodes file")

    buf = io.BytesIO()
    buf.write(struct.pack("<iii", n_nodes, n_elements, 1))
    buf.write(positions.tobytes())
    buf.write(node_ids.astype(np.int32).tobytes())
    buf.write(connectivity.astype(np.int32).tobytes())

    log(f"  {n_nodes} nodes, {n_elements} elements, original IDs included, {buf.tell()} bytes")
    return buf.getvalue(), node_ids


def _reorder_ff(FF, blob_node_ids, csv_node_ids, log):
    """Reorder the rows of FF from DOE node order to mesh node order."""
    if np.array_equal(blob_node_ids, csv_node_ids):
        return FF
    if len(blob_node_ids) != len(csv_node_ids) or set(blob_node_ids.tolist()) != set(csv_node_ids.tolist()):
        raise ValueError("the mesh and the DOE results do not have the same node set")

    log(f"  Reordering FF: DOE and mesh node orders differ ({len(blob_node_ids)} nodes)")
    blob_id_to_idx = {int(nid): i for i, nid in enumerate(blob_node_ids)}
    perm = np.array([blob_id_to_idx[int(cid)] for cid in csv_node_ids], dtype=np.intp)
    dof_perm = (3 * perm[:, None] + np.arange(3)).ravel()
    return FF[dof_perm, :]


def _family_runs(experiments, mat_config, family):
    return [e for e in experiments
            if e["matiere"] in mat_config and _family_of(mat_config[e["matiere"]], e) == family]


def _compute_default_params(experiments, mat_config, family, log):
    """defaults.json entry of a family.

    Process parameters: median over the runs of the family. Material
    descriptors (x1, x2, x3, x7): those of the material whose density is the
    closest to the median density, evaluated at the median temperature, so
    that the default point is a real material of the DOE.
    """
    fam_exps = _family_runs(experiments, mat_config, family)
    if not fam_exps:
        return None

    x4 = float(np.median([e["T_process"] for e in fam_exps]))
    x5 = float(np.median([e["debit"] for e in fam_exps]))
    x6 = float(np.median([e["P_maintien"] for e in fam_exps]))
    dens = np.array([_density(e, mat_config[e["matiere"]]) for e in fam_exps])
    ref = fam_exps[int(np.argmin(np.abs(dens - np.median(dens))))]
    mc = mat_config[ref["matiere"]]

    x1 = _density(ref, mc)
    x2 = mc["a0"] + mc["a1"] * x4
    x3 = mc["b0"] + mc["b1"] * x4
    x7 = mc["c0"] + mc["c1"] * x4 if mc.get("n_basis", 2) >= 3 else 0.0

    defaults = {"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, "x6": x6, "x7": x7}
    log(f"  Defaults {family} ({ref['matiere']}): x1={x1:.3f} x2={x2:.3f} x3={x3:.3f} "
        f"x4={x4:.0f} x5={x5:.0f} x6={x6:.0f} x7={x7:.3f}")
    return defaults


def _compute_bounds(experiments, mat_config, log):
    """bounds.json: min / max / default of the inputs over the modelled runs."""
    runs = [e for e in experiments if e["matiere"] in mat_config]
    if not runs:
        return None

    def rng(vals):
        return {"min": float(min(vals)), "max": float(max(vals)), "defaultValue": float(np.median(vals))}

    bounds = {
        "temperature": rng([e["T_process"] for e in runs]),
        "flowRate": rng([e["debit"] for e in runs]),
        "packingPressure": rng([e["P_maintien"] for e in runs]),
        "density": rng([_density(e, mat_config[e["matiere"]]) for e in runs]),
    }
    log("  Bounds: " + ", ".join(f"{k}=[{v['min']:g}, {v['max']:g}]" for k, v in bounds.items()))
    return bounds


def export_romi_package(model_name, model_binary, model_results, output_dir, log,
                        blob_node_ids=None, csv_node_ids=None,
                        experiments=None, mat_config=None):
    """Write <output_dir>/<model_name>.romi (docs/romi-format.md).

    If blob_node_ids and csv_node_ids are given, FF is reordered to the node
    order of the mesh block. If experiments and mat_config are given,
    defaults.json and bounds.json are written.
    """
    safe_name = model_name.strip().replace(" ", "_")
    romi_path = Path(output_dir) / f"{safe_name}.romi"
    log(f"\nWriting {safe_name}.romi...")

    def matrix_bytes(m):
        return struct.pack("<ii", m.shape[0], m.shape[1]) + np.ascontiguousarray(m, dtype="<f4").tobytes()

    with zipfile.ZipFile(str(romi_path), "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model", model_binary)

        defaults_all = {}
        for fam, (FF, aa, _) in model_results.items():
            if blob_node_ids is not None and csv_node_ids is not None:
                FF = _reorder_ff(FF, blob_node_ids, csv_node_ids, log)
            zf.writestr(f"families/{fam}/aa.bin", matrix_bytes(aa))
            zf.writestr(f"families/{fam}/ff.bin", matrix_bytes(FF))
            log(f"  families/{fam}/aa.bin ({aa.shape[0]}x{aa.shape[1]}), ff.bin ({FF.shape[0]}x{FF.shape[1]})")

            if experiments is not None and mat_config is not None:
                defaults = _compute_default_params(experiments, mat_config, fam, log)
                if defaults:
                    defaults_all[fam] = defaults

        if defaults_all:
            zf.writestr("defaults.json", json.dumps(defaults_all, indent=2))
        if experiments is not None and mat_config is not None:
            bounds = _compute_bounds(experiments, mat_config, log)
            if bounds:
                zf.writestr("bounds.json", json.dumps(bounds, indent=2))
        if csv_node_ids is not None:
            zf.writestr("csv_node_ids.bin", np.asarray(csv_node_ids, dtype="<i8").tobytes())
        if blob_node_ids is not None:
            zf.writestr("blob_node_ids.bin", np.asarray(blob_node_ids, dtype="<i8").tobytes())

    log(f".romi written: {romi_path} ({romi_path.stat().st_size / 1024 / 1024:.1f} MB)")
    return str(romi_path)


# ── Material configuration ───────────────────────────────────────

def load_material_json(json_path):
    """Read a material JSON {name, family, data: {shearRate[], temperature[], viscosity[]}}.

    Returns (name, family, coefs) with coefs = (a0, b0, a1, b1) or (a0, b0, c0, a1, b1, c1).
    """
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    family = resolve_family(raw.get("family", "PP"))
    data = raw["data"]
    coefs = compute_ab_from_viscosity(data["shearRate"], data["temperature"], data["viscosity"], family=family)
    return raw["name"], family, coefs


def _make_entry(coefs, family, densite):
    """Configuration entry from a coefficient tuple (a0, b0[, c0], a1, b1[, c1])."""
    nb = len(coefs) // 2
    keys = ["a0", "b0", "c0"][:nb] + ["a1", "b1", "c1"][:nb]
    entry = {k: float(v) for k, v in zip(keys, coefs)}
    entry.update(n_basis=nb, family=family, densite=densite)
    return entry


def load_material_config(cfg_path, log):
    """Load the material configuration (docs/software-spec.md section 2.4).

    Returns {material_name: {a0, b0, a1, b1[, c0, c1], n_basis, family, densite}}.
    Each material is given by one of:
    - direct coefficients  : {"a0", "b0", "a1", "b1"[, "c0", "c1"], "family", "densite"}
    - Cross-WLF parameters : {"cross_wlf": {n, tau, D1, D2, D3, A1, A2}, "min_T", "max_T", ...}
    - viscosity points     : {"viscosity_data": {shearRate[], temperature[], viscosity[]}, ...}
    - material JSON file   : {"material_json": "path/to/material.json", ...} (path relative to the config)
    Keys starting with '_' are ignored.
    """
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    materials = raw.get("materials", raw)
    result = {}

    for name, params in materials.items():
        if name.startswith("_"):
            continue
        family = resolve_family(params.get("family", "PP"))
        densite = params.get("densite")

        if "material_json" in params:
            jp = Path(params["material_json"])
            if not jp.is_absolute():
                jp = Path(cfg_path).parent / jp
            _, family, coefs = load_material_json(str(jp))
            source = "JSON"
        elif "cross_wlf" in params:
            coefs = compute_ab_from_crosswlf(
                params["cross_wlf"], params.get("min_T", 200), params.get("max_T", 270), family=family)
            source = "Cross-WLF"
        elif "viscosity_data" in params:
            vd = params["viscosity_data"]
            coefs = compute_ab_from_viscosity(vd["shearRate"], vd["temperature"], vd["viscosity"], family=family)
            source = "viscosity points"
        else:
            nb = FAMILY_BASIS.get(family, FAMILY_BASIS["PP"])["n_basis"]
            keys = ["a0", "b0", "c0"][:nb] + ["a1", "b1", "c1"][:nb]
            missing = [k for k in keys if k not in params]
            if missing:
                raise ValueError(f"material '{name}': missing {', '.join(missing)}")
            coefs = tuple(float(params[k]) for k in keys)
            source = "coefficients"

        result[name] = _make_entry(coefs, family, densite)
        nb = len(coefs) // 2
        labels = ", ".join(f"{'abc'[i]}={coefs[i]:.4f}{coefs[nb + i]:+.6f}*T" for i in range(nb))
        log(f"  {name} ({family}): {labels}  [{source}]")

    return result


def generate_template_config(db_path, output_path, materials_dir=None):
    """Write a material configuration template listing the materials of the DOE.

    When materials_dir holds material JSON files whose name matches a DOE
    material, the template points to them; otherwise coefficients are set to 0
    and must be filled in. Returns the list of material names.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = conn.cursor()
    schema = _detect_schema(cur)
    mat_col, fam_col, dens_col = schema["matiere_col"], schema["famille_col"], schema["densite_col"]

    cur.execute(f"SELECT DISTINCT {mat_col} FROM DOE ORDER BY {mat_col}")
    mat_names = [r[0] for r in cur.fetchall()]

    families = {}
    if fam_col:
        for m in mat_names:
            cur.execute(f"SELECT DISTINCT {fam_col} FROM DOE WHERE {mat_col}=?", (m,))
            row = cur.fetchone()
            families[m] = resolve_family(str(row[0])) if row and row[0] else "PP"

    json_map = {}
    if materials_dir and Path(materials_dir).is_dir():
        for jp in Path(materials_dir).glob("*.json"):
            try:
                with open(jp, "r", encoding="utf-8") as f:
                    json_map[json.load(f).get("name", jp.stem)] = str(jp)
            except Exception:
                pass

    config = {
        "_doc": (
            "Viscosity descriptors per material. Three options: "
            "1) direct coefficients (a0, b0, a1, b1 [, c0, c1]), "
            "2) 'cross_wlf': {n, tau, D1, D2, D3, A1, A2} + min_T, max_T, "
            "3) 'material_json': path to a material JSON (shearRate/temperature/viscosity). "
            "a(T) = a0 + a1*T, b(T) = b0 + b1*T [, c(T) = c0 + c1*T], T in degC. "
            "'densite' is used when the DOE has no density column."
        ),
        "materials": {},
    }

    for m in mat_names:
        family = families.get(m, "PP")
        nb = FAMILY_BASIS.get(family, FAMILY_BASIS["PP"])["n_basis"]
        entry = {k: 0.0 for k in ["a0", "b0", "c0"][:nb] + ["a1", "b1", "c1"][:nb]}
        entry["family"] = family

        if dens_col:
            cur.execute(f"SELECT DISTINCT {dens_col} FROM DOE WHERE {mat_col}=?", (m,))
            rows = cur.fetchall()
            if rows and rows[0][0] not in (None, ""):
                entry["densite"] = float(rows[0][0])

        matched = json_map.get(m)
        if matched:
            try:
                rel = Path(matched).relative_to(Path(output_path).parent)
            except ValueError:
                rel = Path(matched)
            entry = {"material_json": str(rel), "family": family, "densite": entry.get("densite")}

        config["materials"][m] = entry

    conn.close()
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    return mat_names


# ── Full pipeline ────────────────────────────────────────────────

def run_pipeline(db, out, config, log, progress=None, n_modes=10, materials=None,
                 nodes=None, elements=None, name=None,
                 export_individual=False, export_combined=False, export_model=True):
    """Run the whole build. Returns the .romi path, or None when no mesh is given.

    materials: optional set of material names to keep (others are excluded).
    """
    Path(out).mkdir(parents=True, exist_ok=True)
    experiments, node_ids, snapshot = extract_from_db(db, log, progress)

    if materials is not None:
        keep = [i for i, e in enumerate(experiments) if e["matiere"] in materials]
        if not keep:
            raise ValueError("no run left after material filtering")
        log(f"Material filter: {len(keep)} runs kept, {len(experiments) - len(keep)} excluded")
        experiments = [experiments[i] for i in keep]
        snapshot = snapshot[:, keep]

    export_node_ids(node_ids, out, log)
    if export_individual:
        export_individual_deformations(experiments, node_ids, snapshot, out, log, progress)
    if export_combined:
        export_combined_matrix(snapshot, out, log)
    if not export_model:
        return None

    log("\nLoading the material configuration...")
    mat_config = load_material_config(config, log)
    model_results = compute_model(snapshot, experiments, mat_config, n_modes, log)
    export_model_files(model_results, out, log)

    if nodes and elements and name:
        model_binary, csv_node_ids = create_model_binary(nodes, elements, log)
        return export_romi_package(name, model_binary, model_results, out, log,
                                   blob_node_ids=node_ids, csv_node_ids=csv_node_ids,
                                   experiments=experiments, mat_config=mat_config)
    return None


# ── Graphical interface ──────────────────────────────────────────

def run_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("PGD reduced model builder - R3GROUP")
            self.geometry("820x850")
            self.running = False
            self.material_vars = {}
            self._build()

        def _build(self):
            f = ttk.Frame(self, padding=10)
            f.pack(fill=tk.BOTH, expand=True)
            f.columnconfigure(1, weight=1)
            f.rowconfigure(7, weight=1)
            f.rowconfigure(11, weight=3)

            self.name_var, self.db_var, self.out_var = tk.StringVar(), tk.StringVar(), tk.StringVar()
            self.cfg_var, self.matdir_var = tk.StringVar(), tk.StringVar()
            self.nodes_var, self.elems_var = tk.StringVar(), tk.StringVar()

            ttk.Label(f, text="Model name:").grid(row=0, column=0, sticky="w", pady=3)
            ttk.Entry(f, textvariable=self.name_var).grid(row=0, column=1, columnspan=2, sticky="ew", padx=5, pady=3)

            self._row(f, 1, "DOE database (.db):", self.db_var, self._pick_db)
            self._row(f, 2, "Output folder:", self.out_var, self._pick_out)
            self._row(f, 3, "Material config (.json):", self.cfg_var, self._pick_cfg)
            self._row(f, 4, "Material JSON folder (optional):", self.matdir_var, self._pick_matdir)
            self._row(f, 5, "Nodes file (CSV):", self.nodes_var, self._pick_nodes)
            self._row(f, 6, "Elements file (CSV):", self.elems_var, self._pick_elems)

            mat_lf = ttk.LabelFrame(f, text="Materials")
            mat_lf.grid(row=7, column=0, columnspan=3, sticky="nsew", pady=5)
            btn_mat = ttk.Frame(mat_lf)
            btn_mat.pack(fill=tk.X)
            ttk.Button(btn_mat, text="Load from database", command=self._load_materials).pack(side=tk.LEFT, padx=5, pady=2)
            ttk.Button(btn_mat, text="Select all", command=lambda: self._set_all(True)).pack(side=tk.LEFT, padx=2)
            ttk.Button(btn_mat, text="Select none", command=lambda: self._set_all(False)).pack(side=tk.LEFT, padx=2)

            self.mat_canvas = tk.Canvas(mat_lf, height=80)
            self.mat_inner = ttk.Frame(self.mat_canvas)
            mat_sb = ttk.Scrollbar(mat_lf, orient="vertical", command=self.mat_canvas.yview)
            self.mat_canvas.configure(yscrollcommand=mat_sb.set)
            mat_sb.pack(side=tk.RIGHT, fill=tk.Y)
            self.mat_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            win = self.mat_canvas.create_window((0, 0), window=self.mat_inner, anchor="nw")
            self.mat_inner.bind("<Configure>", lambda e: self.mat_canvas.configure(scrollregion=self.mat_canvas.bbox("all")))
            self.mat_canvas.bind("<Configure>", lambda e: self.mat_canvas.itemconfigure(win, width=e.width))

            opts = ttk.Frame(f)
            opts.grid(row=8, column=0, columnspan=3, sticky="w", pady=5)
            ttk.Label(opts, text="Modes:").pack(side=tk.LEFT)
            self.modes_var = tk.IntVar(value=10)
            ttk.Spinbox(opts, from_=1, to=50, textvariable=self.modes_var, width=4).pack(side=tk.LEFT, padx=(2, 20))
            self.chk_indiv = tk.BooleanVar(value=False)
            self.chk_combined = tk.BooleanVar(value=True)
            self.chk_model = tk.BooleanVar(value=True)
            ttk.Checkbutton(opts, text="Per-run displacement files", variable=self.chk_indiv).pack(side=tk.LEFT, padx=4)
            ttk.Checkbutton(opts, text="Snapshot matrix", variable=self.chk_combined).pack(side=tk.LEFT, padx=4)
            ttk.Checkbutton(opts, text="Reduced model (FF + aa)", variable=self.chk_model).pack(side=tk.LEFT, padx=4)

            btns = ttk.Frame(f)
            btns.grid(row=9, column=0, columnspan=3, pady=5)
            ttk.Button(btns, text="Generate config template", command=self._gen_template).pack(side=tk.LEFT, padx=5)
            self.btn_run = ttk.Button(btns, text="Build", command=self._start)
            self.btn_run.pack(side=tk.LEFT, padx=5)

            self.progress = ttk.Progressbar(f, mode="determinate")
            self.progress.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(0, 5))

            lf = ttk.LabelFrame(f, text="Log")
            lf.grid(row=11, column=0, columnspan=3, sticky="nsew")
            self.log_text = tk.Text(lf, wrap="word", state="disabled", font=("Consolas", 9))
            sb = ttk.Scrollbar(lf, command=self.log_text.yview)
            self.log_text.configure(yscrollcommand=sb.set)
            self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            sb.pack(side=tk.RIGHT, fill=tk.Y)

        def _row(self, parent, row, label, var, cmd):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=5, pady=3)
            ttk.Button(parent, text="...", width=3, command=cmd).grid(row=row, column=2, pady=3)

        def _pick(self, var, kind, **kw):
            p = filedialog.askdirectory(**kw) if kind == "dir" else filedialog.askopenfilename(**kw)
            if p:
                var.set(p)

        def _pick_db(self):
            self._pick(self.db_var, "file", filetypes=[("SQLite", "*.db"), ("All", "*.*")])

        def _pick_out(self):
            self._pick(self.out_var, "dir")

        def _pick_cfg(self):
            self._pick(self.cfg_var, "file", filetypes=[("JSON", "*.json"), ("All", "*.*")])

        def _pick_matdir(self):
            self._pick(self.matdir_var, "dir", title="Folder of material JSON files")

        def _pick_nodes(self):
            self._pick(self.nodes_var, "file", title="Nodes file (CSV: Node,X,Y,Z)",
                       filetypes=[("CSV/TXT", "*.txt *.csv"), ("All", "*.*")])

        def _pick_elems(self):
            self._pick(self.elems_var, "file", title="Elements file (CSV: Element,N1,N2,N3,N4)",
                       filetypes=[("CSV/TXT", "*.txt *.csv"), ("All", "*.*")])

        def _load_materials(self):
            db = self.db_var.get()
            if not db or not Path(db).exists():
                messagebox.showwarning("Error", "Select a valid database first.")
                return
            for w in self.mat_inner.winfo_children():
                w.destroy()
            self.material_vars.clear()
            try:
                conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
                cur = conn.cursor()
                mat_col = _detect_schema(cur)["matiere_col"]
                cur.execute(f"SELECT {mat_col}, COUNT(*) FROM DOE GROUP BY {mat_col} ORDER BY {mat_col}")
                rows = cur.fetchall()
                conn.close()
                for name, count in rows:
                    var = tk.BooleanVar(value=True)
                    self.material_vars[name] = var
                    ttk.Checkbutton(self.mat_inner, text=f"{name}  ({count} runs)", variable=var).pack(anchor="w", padx=4)
                self.log(f"{len(rows)} materials found in the database")
            except Exception as ex:
                messagebox.showerror("Error", str(ex))

        def _set_all(self, value):
            for v in self.material_vars.values():
                v.set(value)

        def log(self, msg):
            def _do():
                self.log_text.configure(state="normal")
                self.log_text.insert(tk.END, msg + "\n")
                self.log_text.see(tk.END)
                self.log_text.configure(state="disabled")
            self.after(0, _do)

        def set_progress(self, cur, total):
            self.after(0, lambda: self.progress.configure(value=cur / total * 100))

        def _gen_template(self):
            db, out = self.db_var.get(), self.out_var.get()
            if not db or not Path(db).exists():
                messagebox.showwarning("Error", "Select a valid database first.")
                return
            if not out:
                messagebox.showwarning("Error", "Select an output folder first.")
                return
            Path(out).mkdir(parents=True, exist_ok=True)
            tpl = Path(out) / "material_config_template.json"
            mats = generate_template_config(db, str(tpl), materials_dir=self.matdir_var.get() or None)
            self.cfg_var.set(str(tpl))
            self.log(f"Template written: {tpl}")
            self.log(f"Materials: {', '.join(mats)}")
            self.log(">> Fill in the viscosity descriptors of each material, then build.")

        def _start(self):
            if self.running:
                return
            db, out = self.db_var.get(), self.out_var.get()
            if not db or not Path(db).exists():
                messagebox.showwarning("Error", "Invalid database.")
                return
            if not out:
                messagebox.showwarning("Error", "Output folder required.")
                return
            if self.chk_model.get() and not Path(self.cfg_var.get() or "_").exists():
                messagebox.showwarning("Error", "A material configuration is required for the reduced model.")
                return
            nodes, elems = self.nodes_var.get(), self.elems_var.get()
            if nodes or elems:
                if not nodes or not Path(nodes).exists():
                    messagebox.showwarning("Error", "Invalid nodes file.")
                    return
                if not elems or not Path(elems).exists():
                    messagebox.showwarning("Error", "Invalid elements file.")
                    return
                if not self.name_var.get().strip():
                    messagebox.showwarning("Error", "A model name is required for the .romi export.")
                    return
            self.running = True
            self.btn_run.configure(state="disabled")
            self.progress.configure(value=0)
            self.log_text.configure(state="normal")
            self.log_text.delete("1.0", tk.END)
            self.log_text.configure(state="disabled")
            threading.Thread(target=self._run, daemon=True).start()

        def _run(self):
            try:
                selected = ({m for m, v in self.material_vars.items() if v.get()}
                            if self.material_vars else None)
                run_pipeline(
                    self.db_var.get(), self.out_var.get(), self.cfg_var.get(), self.log, self.set_progress,
                    n_modes=self.modes_var.get(), materials=selected,
                    nodes=self.nodes_var.get() or None, elements=self.elems_var.get() or None,
                    name=self.name_var.get().strip() or None,
                    export_individual=self.chk_indiv.get(), export_combined=self.chk_combined.get(),
                    export_model=self.chk_model.get(),
                )
                self.log("\n=== DONE ===")
                self.set_progress(1, 1)
            except Exception as ex:
                self.log(f"\nERROR: {ex}")
                self.log(traceback.format_exc())
            finally:
                self.running = False
                self.after(0, lambda: self.btn_run.configure(state="normal"))

    App().mainloop()


# ── Entry point ──────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Build a .romi reduced-order model from a DOE database. "
                                             "Without arguments, the graphical interface opens.")
    ap.add_argument("--db", help="DOE SQLite database")
    ap.add_argument("--config", help="material configuration JSON")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--nodes", help="nodes CSV (Node,X,Y,Z), needed for the .romi")
    ap.add_argument("--elements", help="elements CSV (Element,N1,N2,N3,N4), needed for the .romi")
    ap.add_argument("--name", help="model name (.romi file name)")
    ap.add_argument("--modes", type=int, default=10, help="number of modes K (default 10)")
    ap.add_argument("--materials", nargs="+", help="keep only these DOE materials")
    ap.add_argument("--export-runs", action="store_true", help="write one displacement file per run")
    ap.add_argument("--export-snapshot", action="store_true", help="write the snapshot matrix")
    ap.add_argument("--template", metavar="PATH", help="write a material configuration template and exit")
    ap.add_argument("--materials-dir", help="folder of material JSON files, for --template")
    args = ap.parse_args()

    if not args.db:
        run_gui()
        return
    if args.template:
        mats = generate_template_config(args.db, args.template, materials_dir=args.materials_dir)
        print(f"Template written: {args.template} ({len(mats)} materials)")
        return
    if not (args.config and args.out):
        ap.error("--config and --out are required to build a model")
    if bool(args.nodes) != bool(args.elements) or (args.nodes and not args.name):
        ap.error("--nodes, --elements and --name go together")

    path = run_pipeline(args.db, args.out, args.config, print, n_modes=args.modes,
                        materials=set(args.materials) if args.materials else None,
                        nodes=args.nodes, elements=args.elements, name=args.name,
                        export_individual=args.export_runs, export_combined=args.export_snapshot)
    if path:
        print(f"\n.romi: {path}")


if __name__ == "__main__":
    main()
