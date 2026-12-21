"""
romi_reader.py
==============
Reference reader for the R3GROUP .romi reduced-order-model package.

Reads the mesh, the reduced model of every material family, and evaluates
the displacement field for a given set of process / material parameters.

Specification: docs/romi-format.md
Dependencies : numpy

Usage:
    python romi_reader.py model.romi                       # print summary
    python romi_reader.py model.romi --eval                # evaluate at defaults.json
    python romi_reader.py model.romi --eval --family PP \
        --x1 0.90 --x2 8.5 --x3 -0.29 --x4 235 --x5 20 --x6 35
"""

import argparse
import json
import struct
import zipfile
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Mesh:
    positions: np.ndarray            # (n_nodes, 3) float32, mm
    connectivity: np.ndarray         # (n_elements, 4) int32, 0-based node indices
    original_ids: np.ndarray | None  # (n_nodes,) int32, or None for v1 files
    version: int


@dataclass
class FamilyModel:
    aa: np.ndarray   # (n_features, n_modes) regression coefficients
    ff: np.ndarray   # (3 * n_nodes, n_modes) spatial modes, XYZ interleaved


@dataclass
class Romi:
    mesh: Mesh
    families: dict[str, FamilyModel]
    defaults: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)
    csv_node_ids: np.ndarray | None = None
    blob_node_ids: np.ndarray | None = None


def _read_matrix(data: bytes) -> np.ndarray:
    rows, cols = struct.unpack_from("<ii", data, 0)
    expected = 8 + rows * cols * 4
    if len(data) != expected:
        raise ValueError(f"matrix size mismatch: {len(data)} bytes, expected {expected}")
    return np.frombuffer(data, dtype="<f4", offset=8).reshape(rows, cols)


def _read_mesh(data: bytes) -> Mesh:
    n_nodes, n_elements = struct.unpack_from("<ii", data, 0)
    flag = struct.unpack_from("<i", data, 8)[0]
    size_v1 = 8 + n_nodes * 12 + n_elements * 16
    size_v2 = 12 + n_nodes * 12 + n_nodes * 4 + n_elements * 16

    if flag in (0, 1) and len(data) == (size_v2 if flag == 1 else size_v2 - n_nodes * 4):
        version, off = 2, 12
    elif len(data) == size_v1:
        version, off, flag = 1, 8, 0
    else:
        raise ValueError(f"unrecognised mesh block ({len(data)} bytes)")

    positions = np.frombuffer(data, dtype="<f4", count=n_nodes * 3, offset=off).reshape(n_nodes, 3)
    off += n_nodes * 12
    original_ids = None
    if flag == 1:
        original_ids = np.frombuffer(data, dtype="<i4", count=n_nodes, offset=off)
        off += n_nodes * 4
    connectivity = np.frombuffer(data, dtype="<i4", count=n_elements * 4, offset=off).reshape(n_elements, 4)
    return Mesh(positions, connectivity, original_ids, version)


def read_romi(path: str) -> Romi:
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        mesh = _read_mesh(z.read("model"))

        families = {}
        for name in names:
            if name.startswith("families/") and name.endswith("/aa.bin"):
                fam = name[len("families/"):-len("/aa.bin")]
                aa = _read_matrix(z.read(f"families/{fam}/aa.bin"))
                ff = _read_matrix(z.read(f"families/{fam}/ff.bin"))
                if aa.shape[1] != ff.shape[1]:
                    raise ValueError(f"{fam}: aa has {aa.shape[1]} modes, ff has {ff.shape[1]}")
                if ff.shape[0] != 3 * mesh.positions.shape[0]:
                    raise ValueError(f"{fam}: ff has {ff.shape[0]} rows, expected 3*n_nodes")
                families[fam] = FamilyModel(aa, ff)

        def _json(n):
            return json.loads(z.read(n)) if n in names else {}

        def _ids(n):
            return np.frombuffer(z.read(n), dtype="<i8") if n in names else None

        return Romi(mesh, families, _json("defaults.json"), _json("bounds.json"),
                    _ids("csv_node_ids.bin"), _ids("blob_node_ids.bin"))


def feature_vector(x1, x2, x3, x4, x5, x6, x7=0.0, n_features=11) -> np.ndarray:
    """Regression features (docs/pgd-method.md, section 4)."""
    phi = [1.0, x1, x2, x3, x4, x5, x6, x1 * x2, x1 * x3, x1 * x1, x2 * x2]
    if n_features >= 14:
        phi += [x7, x1 * x7, x7 * x7]
    return np.asarray(phi[:n_features], dtype=np.float64)


def evaluate(model: FamilyModel, **params) -> np.ndarray:
    """Return the displacement field (n_nodes, 3) in mm."""
    phi = feature_vector(**params, n_features=model.aa.shape[0])
    weights = phi @ model.aa.astype(np.float64)          # H_k(p), k = 1..K
    u = model.ff.astype(np.float64) @ weights            # sum_k F_k * H_k(p)
    return u.reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("romi")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--family")
    for k in ("x1", "x2", "x3", "x4", "x5", "x6", "x7"):
        ap.add_argument(f"--{k}", type=float)
    args = ap.parse_args()

    r = read_romi(args.romi)
    m = r.mesh
    print(f"mesh v{m.version}: {m.positions.shape[0]} nodes, {m.connectivity.shape[0]} tetrahedra, "
          f"original IDs {'present' if m.original_ids is not None else 'absent'}")
    for fam, fm in r.families.items():
        print(f"family {fam}: {fm.aa.shape[0]} features x {fm.aa.shape[1]} modes, ff {fm.ff.shape}")
    if r.bounds:
        print("bounds:", json.dumps(r.bounds))

    if args.eval:
        fam = args.family or next(iter(r.families))
        params = dict(r.defaults.get(fam, {}))
        for k in ("x1", "x2", "x3", "x4", "x5", "x6", "x7"):
            if getattr(args, k) is not None:
                params[k] = getattr(args, k)
        params.setdefault("x7", 0.0)
        u = evaluate(r.families[fam], **params)
        mag = np.linalg.norm(u, axis=1)
        print(f"evaluated {fam} at {params}")
        print(f"|u| min={mag.min():.4f} mm  mean={mag.mean():.4f} mm  max={mag.max():.4f} mm")


if __name__ == "__main__":
    main()
