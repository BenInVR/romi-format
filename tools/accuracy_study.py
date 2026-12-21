"""
accuracy_study.py
=================
Indicative accuracy of the reduced model on a DOE, as a function of the number
of modes K:

- training error       : model built on all runs, evaluated on the same runs
- leave-one-out (LOO)  : each run held out in turn (SVD + regression rebuilt)
- leave-one-material-out (LOMO): all runs of one material held out in turn

Error of a run j: ||u_j - u_hat_j|| / ||u_j|| over the whole field (all nodes, XYZ).

Usage:
    python accuracy_study.py DOE.db material_config.json [--modes 2 4 6 8 10 15] [--out results.json]

Uses pgd_model_builder.py (same folder) for the DOE extraction and the material configuration.
"""

import argparse
import json
import time

import numpy as np

import pgd_model_builder as pmb


def rel_err(true, pred):
    return np.linalg.norm(true - pred, axis=0) / np.linalg.norm(true, axis=0) * 100


def stats(e):
    return {"mean": float(np.mean(e)), "median": float(np.median(e)), "max": float(np.max(e))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("config")
    ap.add_argument("--modes", type=int, nargs="+", default=[2, 4, 6, 8, 10, 15])
    ap.add_argument("--out", default="accuracy_results.json")
    args = ap.parse_args()

    exps, _, snap = pmb.extract_from_db(args.db, print)
    mc = pmb.load_material_config(args.config, print)
    keep = [i for i, e in enumerate(exps) if e["matiere"] in mc]
    exps = [exps[i] for i in keep]
    snap = snap[:, keep]
    phi = np.array([pmb._feature_row(e, mc[e["matiere"]]) for e in exps], dtype=np.float64)
    mats = np.array([e["matiere"] for e in exps])
    n = len(exps)
    kmax = max(args.modes)
    print(f"{n} runs, {snap.shape[0]} DOFs, modes {args.modes}")

    # Training error
    u, s, vt = np.linalg.svd(snap, full_matrices=False)
    energy = np.cumsum(s**2) / np.sum(s**2) * 100
    train = {}
    for k in args.modes:
        ff, h = u[:, :k], (s[:k, None] * vt[:k]).T
        aa, *_ = np.linalg.lstsq(phi, h, rcond=None)
        train[k] = stats(rel_err(snap, ff @ (phi @ aa).T))
        train[k]["svd_only"] = stats(rel_err(snap, ff @ h.T))
        train[k]["energy_pct"] = float(energy[k - 1])
        print(f"train K={k}: {train[k]}")

    # Truncated SVD of any column subset through the Gram matrix G = T^T T
    # (J x J, computed once): T_s = U S V^T with G_s = V S^2 V^T, U = T_s V / S.
    gram = snap.T @ snap

    def svd_subset(cols):
        w, v = np.linalg.eigh(gram[np.ix_(cols, cols)])
        order = np.argsort(w)[::-1][:kmax]
        s_ = np.sqrt(np.maximum(w[order], 0))
        v_ = v[:, order]
        return (snap[:, cols] @ v_) / s_, s_, v_.T

    def cross_validate(groups, label):
        errs = {k: np.empty(n) for k in args.modes}
        t0 = time.time()
        for gi, test in enumerate(groups):
            tr = np.setdiff1d(np.arange(n), test)
            uu, ss, vv = svd_subset(tr)
            for k in args.modes:
                ff, h = uu[:, :k], (ss[:k, None] * vv[:k]).T
                aa, *_ = np.linalg.lstsq(phi[tr], h, rcond=None)
                errs[k][test] = rel_err(snap[:, test], ff @ (phi[test] @ aa).T)
            if gi % 20 == 0:
                print(f"  {label} {gi + 1}/{len(groups)} ({time.time() - t0:.0f}s)", flush=True)
        return errs

    loo = cross_validate([np.array([i]) for i in range(n)], "LOO")
    lomo_groups = [np.where(mats == m)[0] for m in sorted(set(mats))]
    lomo = cross_validate(lomo_groups, "LOMO")

    result = {
        "n_runs": n, "n_dofs": int(snap.shape[0]),
        "training": {str(k): v for k, v in train.items()},
        "leave_one_out": {str(k): stats(loo[k]) for k in args.modes},
        "leave_one_material_out": {
            str(k): {"overall": stats(lomo[k]),
                     "per_material": {str(m): float(np.mean(lomo[k][g])) for m, g in zip(sorted(set(mats)), lomo_groups)}}
            for k in args.modes},
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
