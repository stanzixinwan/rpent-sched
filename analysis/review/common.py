"""Shared loaders and statistics for the offline review (analysis/review/).

Reads only existing result files; writes nothing under results/ except
results/paper/review/. Episode walls and pairing keys come from
analysis/collect_unified.py so point estimates match results/paper/unified/levers.csv.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import collect_unified as cu  # noqa: E402

RES = ROOT / "results"
OUT = RES / "paper" / "review"
OUT.mkdir(parents=True, exist_ok=True)
DIRS = dict(cu.DIRS)
DIRS["X11"] = "platform_b/molmo_replicas/20261121-215351"
B = 10000
RNG = np.random.default_rng(20261210)


def episodes(exp: str, arm: str) -> pd.DataFrame:
    """One row per finished episode: N, rep, spec (suite,task,seed), occ key, wall, vla/molmo calls."""
    root = RES / DIRS[exp]
    an = pd.read_csv(root / "anatomy" / "episodes.csv")
    an["cellname"] = an["cell"].str.rsplit("/", n=1).str[-1]
    an["armdir"] = an["cell"].str.rsplit("/", n=2).str[-2]
    an = an[an.armdir == arm]
    an_key = {}
    for r in an.itertuples():
        an_key.setdefault((r.cellname, str(r.suite), str(r.task), str(r.seed)), []).append(r)
    rows = []
    for n, rep, cell in cu.cells(root, arm):
        for k, w in cu.episode_walls(cell).items():
            spec = k[:3]
            a = an_key.get((cell.name, *spec), [None])[0]
            rows.append(dict(exp=exp, arm=arm, N=n, rep=rep, spec="/".join(spec), key="/".join(k), wall=w,
                             vla_calls=getattr(a, "vla_calls", np.nan), molmo_calls=getattr(a, "molmo_calls", np.nan),
                             makespan=cu.makespan(cell)))
    return pd.DataFrame(rows)


def paired(exp: str, base: str, arm: str) -> pd.DataFrame:
    b, a = episodes(exp, base), episodes(exp, arm)
    m = a.merge(b, on=["N", "rep", "key"], suffixes=("", "_b"))
    m["lr"] = np.log(m.wall / m.wall_b)
    return m


def pct(x):
    return 100 * (np.exp(x) - 1)


def cluster_boot(df: pd.DataFrame, stat, cluster="rep", b=B):
    """Resample clusters with replacement; stat(df) -> float. Returns (point, lo, hi, p_two_sided, draws)."""
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = list(groups)
    point = stat(df)
    draws = np.empty(b)
    for i in range(b):
        pick = RNG.choice(len(keys), len(keys), replace=True)
        draws[i] = stat(pd.concat([groups[keys[j]] for j in pick], ignore_index=True))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = min(1.0, 2 * min((draws >= 0).mean(), (draws <= 0).mean()))
    return point, lo, hi, p, draws


def cluster_boot_fast(lr: np.ndarray, cl: np.ndarray, b=B):
    """Episode-weighted mean of lr, clusters resampled. Vectorised via per-cluster sums/counts."""
    ks = np.unique(cl)
    s = np.array([lr[cl == k].sum() for k in ks]); n = np.array([(cl == k).sum() for k in ks])
    pick = RNG.integers(0, len(ks), size=(b, len(ks)))
    draws = s[pick].sum(1) / n[pick].sum(1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = min(1.0, 2 * min((draws >= 0).mean(), (draws <= 0).mean()))
    return lr.mean(), lo, hi, p, len(ks)


def cluster_t(lr: np.ndarray, cl: np.ndarray):
    """t interval on per-cluster means (df = clusters - 1)."""
    m = np.array([lr[cl == k].mean() for k in np.unique(cl)])
    k = len(m)
    if k < 2:
        return np.nan, np.nan, np.nan
    se = m.std(ddof=1) / math.sqrt(k)
    t = stats.t.ppf(0.975, k - 1)
    p = 2 * stats.t.sf(abs(m.mean() / se), k - 1) if se > 0 else 0.0
    return m.mean() - t * se, m.mean() + t * se, p


def mixed(y: np.ndarray, X: np.ndarray, groups: list[np.ndarray], names=None):
    """REML linear mixed model with crossed random intercepts (one per entry of groups).
    Returns beta, se, p (normal), variance components."""
    n = len(y)
    Zs = []
    for g in groups:
        _, idx = np.unique(g, return_inverse=True)
        Z = np.zeros((n, idx.max() + 1)); Z[np.arange(n), idx] = 1; Zs.append(Z @ Z.T)

    def parts(th):
        v = np.exp(th)
        V = v[-1] * np.eye(n) + sum(vi * ZZ for vi, ZZ in zip(v[:-1], Zs))
        L = np.linalg.cholesky(V)
        Vi_X = np.linalg.solve(L.T, np.linalg.solve(L, X)); Vi_y = np.linalg.solve(L.T, np.linalg.solve(L, y))
        XtViX = X.T @ Vi_X
        beta = np.linalg.solve(XtViX, X.T @ Vi_y)
        r = y - X @ beta
        Vi_r = np.linalg.solve(L.T, np.linalg.solve(L, r))
        ll = -0.5 * (2 * np.log(np.diag(L)).sum() + np.linalg.slogdet(XtViX)[1] + r @ Vi_r)
        return -ll, beta, XtViX, v

    v0 = np.log(np.full(len(Zs) + 1, max(y.var() / (len(Zs) + 1), 1e-6)))
    res = optimize.minimize(lambda th: parts(th)[0], v0, method="L-BFGS-B", bounds=[(-25, 5)] * len(v0))
    _, beta, XtViX, v = parts(res.x)
    se = np.sqrt(np.diag(np.linalg.inv(XtViX)))
    p = 2 * stats.norm.sf(np.abs(beta / se))
    return beta, se, p, v


def holm(p: pd.Series) -> pd.Series:
    p = p.astype(float)
    ok = p.notna()
    q = p[ok].sort_values()
    m = len(q)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(q.values)])
    out = pd.Series(np.nan, index=p.index)
    out[q.index] = np.minimum(adj, 1.0)
    return out


def proxy(cell: Path, svc: str) -> pd.DataFrame:
    rows = [json.loads(l) for l in open(cell / f"proxy_{svc}.jsonl")]
    d = pd.DataFrame([r for r in rows if r.get("type") == "rpc" and r["method"] != "healthz" and r.get("episode")])
    return d
