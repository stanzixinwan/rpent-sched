"""Review items 1, 2, 3, 7, 8: cluster bootstrap + mixed model + Holm for the lever table and
the X11 vCPU ladder; X10 2x2 interaction; X10 throughput per repeat; time-average
concurrency; VLA-call covariate.

    .venv/bin/python analysis/review/stats_review.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import (DIRS, OUT, RES, B, RNG, cluster_boot_fast, cluster_t, cu, episodes, holm, mixed,
                    paired, pct)

LEVERS = [("G6", "nobatch", "greedy"), ("X8", "store", "lazy"), ("X9", "one", "two"),
          ("X10", "one", "one_batch"), ("X10", "one", "two"), ("X10", "one", "two_batch"),
          ("G3", "none", "history_srpt"), ("G3", "none", "intent_srpt")]
X11_BUDGETS = [18, 24, 32, 44]


def effect_row(m: pd.DataFrame, label: dict) -> dict:
    lr, cl = m.lr.values, m.rep.values
    g, lo, hi, p, k = cluster_boot_fast(lr, cl)
    tlo, thi, tp = cluster_t(lr, cl)
    # mixed model on the stacked log walls: log(wall) ~ arm + (1|repeat) + (1|spec)
    y = np.log(np.r_[m.wall_b.values, m.wall.values])
    arm = np.r_[np.zeros(len(m)), np.ones(len(m))]
    X = np.c_[np.ones_like(arm), arm]
    rep = np.r_[m.rep.values, m.rep.values]
    spec = np.r_[m.spec.values, m.spec.values]
    beta, se, pm, v = mixed(y, X, [rep, spec])
    # sensitivity: also let the arm effect vary by repeat, (1|repeat:arm)
    b2, se2, pm2, v2 = mixed(y, X, [rep, spec, np.char.add(rep.astype(str), arm.astype(str))])
    # makespan per repeat (paired by repeat)
    mk = m.groupby("rep").agg(a=("makespan", "first"), b=("makespan_b", "first"))
    mlr = np.log(mk.a / mk.b).values
    mg, mlo, mhi, mp, _ = cluster_boot_fast(mlr, mk.index.values)
    return {**label, "repeats": k, "paired_episodes": len(m),
            "episode_pct": pct(g), "boot_lo": pct(lo), "boot_hi": pct(hi), "boot_p": p,
            "clt_lo": pct(tlo), "clt_hi": pct(thi), "clt_p": tp,
            "mm_pct": pct(beta[1]), "mm_lo": pct(beta[1] - 1.96 * se[1]), "mm_hi": pct(beta[1] + 1.96 * se[1]),
            "mm_p": pm[1], "mm_var_rep": v[0], "mm_var_spec": v[1], "mm_var_resid": v[2],
            "mm2_lo": pct(b2[1] - 1.96 * se2[1]), "mm2_hi": pct(b2[1] + 1.96 * se2[1]), "mm2_p": pm2[1],
            "mm2_var_rep_arm": v2[2],
            "makespan_pct": pct(mg), "makespan_boot_lo": pct(mlo), "makespan_boot_hi": pct(mhi)}


def item1():
    rows = []
    for exp, base, arm in LEVERS:
        m = paired(exp, base, arm)
        for n, g in m.groupby("N"):
            rows.append(effect_row(g, dict(experiment=exp, baseline=base, arm=arm, N=n)))
    lev = pd.DataFrame(rows)
    for c in ("boot_p", "clt_p", "mm_p", "mm2_p"):
        lev[c + "_holm"] = holm(lev[c])
    lev["sig_holm_mm2"] = lev.mm2_p_holm < 0.05
    lev["sig_holm_mm"] = lev.mm_p_holm < 0.05
    lev["sig_holm_clt"] = lev.clt_p_holm < 0.05
    lev["sig_holm_boot"] = lev.boot_p_holm < 0.05
    lev.to_csv(OUT / "item1_levers_cluster.csv", index=False)

    rows = []
    for c in X11_BUDGETS:
        m = paired("X11", f"one_c{c}", f"two_batch_c{c}")
        for n, g in m.groupby("N"):
            rows.append(effect_row(g, dict(experiment="X11", baseline=f"one_c{c}", arm=f"two_batch_c{c}", N=n)))
    for arm in ("one", "two_batch"):  # vCPU ladder vs 18 vCPUs, within arm
        for c in X11_BUDGETS[1:]:
            m = paired("X11", f"{arm}_c18", f"{arm}_c{c}")
            for n, g in m.groupby("N"):
                rows.append(effect_row(g, dict(experiment="X11", baseline=f"{arm}_c18", arm=f"{arm}_c{c}", N=n)))
    x11 = pd.DataFrame(rows)
    for c in ("boot_p", "clt_p", "mm_p", "mm2_p"):
        x11[c + "_holm"] = holm(x11[c])
    x11["sig_holm_mm2"] = x11.mm2_p_holm < 0.05
    x11["sig_holm_mm"] = x11.mm_p_holm < 0.05
    x11["sig_holm_clt"] = x11.clt_p_holm < 0.05
    x11.to_csv(OUT / "item1_x11_cluster.csv", index=False)
    return lev, x11


def item2():
    arms = ["one", "one_batch", "two", "two_batch"]
    E = {a: episodes("X10", a) for a in arms}
    m = E["one"][["N", "rep", "key", "wall", "makespan"]].rename(columns={"wall": "w_one", "makespan": "m_one"})
    for a in arms[1:]:
        m = m.merge(E[a][["N", "rep", "key", "wall", "makespan"]].rename(columns={"wall": f"w_{a}", "makespan": f"m_{a}"}),
                    on=["N", "rep", "key"])
    out = []
    for n, g in m.groupby("N"):
        L = {a: np.log(g[f"w_{a}"].values) for a in arms}
        inter = L["two_batch"] - L["two"] - L["one_batch"] + L["one"]
        p_, lo, hi, p, k = cluster_boot_fast(inter, g.rep.values)
        tlo, thi, tp = cluster_t(inter, g.rep.values)
        # additive-on-log prediction vs measured combined effect
        add = (L["two"] - L["one"]).mean() + (L["one_batch"] - L["one"]).mean()
        mk = g.groupby("rep").first()
        Lm = {a: np.log(mk[f"m_{a}"].values) for a in arms}
        mint = Lm["two_batch"] - Lm["two"] - Lm["one_batch"] + Lm["one"]
        mp_, mlo, mhi, mpp, _ = cluster_boot_fast(mint, mk.index.values)
        mtlo, mthi, mtp = cluster_t(mint, mk.index.values)
        out.append(dict(N=n, episodes_in_all_4=len(g), repeats=k,
                        ep_interaction_ratio=np.exp(p_), ep_boot_lo=np.exp(lo), ep_boot_hi=np.exp(hi), ep_boot_p=p,
                        ep_clt_lo=np.exp(tlo), ep_clt_hi=np.exp(thi), ep_clt_p=tp,
                        ep_multiplicative_pred_pct=pct(add), ep_combined_meas_pct=pct((L["two_batch"] - L["one"]).mean()),
                        mk_interaction_ratio=np.exp(mp_), mk_boot_lo=np.exp(mlo), mk_boot_hi=np.exp(mhi), mk_boot_p=mpp,
                        mk_clt_lo=np.exp(mtlo), mk_clt_hi=np.exp(mthi), mk_clt_p=mtp,
                        mk_per_rep_interaction=";".join(f"{np.exp(x):.3f}" for x in mint)))
    d = pd.DataFrame(out)
    d.to_csv(OUT / "item2_x10_interaction.csv", index=False)
    return d


def item3():
    c = pd.read_csv(RES / "paper" / "start_failures" / "cells.csv")
    c = c[c.experiment.str.startswith("molmo_replicas/20261121-024728/")].copy()
    c["arm"] = c.experiment.str.rsplit("/", n=1).str[-1]
    rows = []
    for (arm, n), g in c.groupby(["arm", "level"]):
        x = g.sort_values("repeat")
        rows.append(dict(arm=arm, N=n, per_repeat_started=";".join(f"{v:.1f}" for v in x.eph_started),
                         per_repeat_raw=";".join(f"{v:.1f}" for v in x.eph_raw),
                         mean_started=x.eph_started.mean(), sd_started=x.eph_started.std(ddof=1)))
    per = pd.DataFrame(rows)
    gains = []
    for n in (16, 32):
        b = c[(c.arm == "one") & (c.level == n)].set_index("repeat")
        for arm in ("one_batch", "two", "two_batch"):
            a = c[(c.arm == arm) & (c.level == n)].set_index("repeat")
            for col in ("eph_started", "eph_raw"):
                r = np.log(a[col] / b[col]).dropna()
                ratio_of_means = a[col].mean() / b[col].mean() - 1
                _, lo, hi, p, k = cluster_boot_fast(r.values, r.index.values)
                tlo, thi, tp = cluster_t(r.values, r.index.values)
                # unpaired bootstrap of ratio of means (repeats are not true pairs)
                av, bv = a[col].values, b[col].values
                ia = RNG.integers(0, len(av), (B, len(av))); ib = RNG.integers(0, len(bv), (B, len(bv)))
                d = av[ia].mean(1) / bv[ib].mean(1) - 1
                gains.append(dict(N=n, arm=arm, metric=col, ratio_of_means_pct=100 * ratio_of_means,
                                  paired_geo_pct=pct(r.mean()), paired_boot_lo=pct(lo), paired_boot_hi=pct(hi),
                                  paired_t_lo=pct(tlo), paired_t_hi=pct(thi), paired_t_p=tp,
                                  unpaired_boot_lo=100 * np.percentile(d, 2.5), unpaired_boot_hi=100 * np.percentile(d, 97.5),
                                  per_repeat_gain=";".join(f"{100 * (np.exp(v) - 1):.1f}" for v in r.values),
                                  min_repeat_gain=100 * (np.exp(r.min()) - 1)))
    g = pd.DataFrame(gains)
    per.to_csv(OUT / "item3_x10_throughput_per_repeat.csv", index=False)
    g.to_csv(OUT / "item3_x10_throughput_gain.csv", index=False)
    return per, g


def neff(cell) -> tuple[float, float, int]:
    """Time-average active episodes over [first start, last end], and over the manifest makespan."""
    iv = []
    for f in (cell / "traces").glob("episode_*.jsonl"):
        s = e = None
        for line in f.open():
            if '"episode_start"' in line:
                s = json.loads(line)["t"]
            elif '"episode_end"' in line:
                e = json.loads(line)["t"]
        if s and e:
            iv.append((s, e))
    t0 = min(s for s, _ in iv); t1 = max(e for _, e in iv)
    busy = sum(e - s for s, e in iv)
    man = json.loads((cell / "manifest.json").read_text())
    return busy / (t1 - t0), busy / (man["t_end"] - man["t_start"]), len(iv)


def item7():
    rows = []
    spec = [("E8", d.name) for d in sorted((RES / DIRS["E8"]).glob("c*")) if d.is_dir()] + \
           [("X10", a) for a in ("one", "one_batch", "two", "two_batch")] + \
           [("X11", d.name) for d in sorted((RES / DIRS["X11"]).iterdir()) if d.is_dir() and "_c" in d.name]
    for exp, arm in spec:
        for n, rep, cell in cu.cells(RES / DIRS[exp], arm):
            a, b, k = neff(cell)
            rows.append(dict(experiment=exp, arm=arm, N=n, rep=rep, episodes=k, neff_span=a, neff_makespan=b))
    d = pd.DataFrame(rows)
    s = d.groupby(["experiment", "arm", "N"], as_index=False).agg(
        repeats=("rep", "size"), neff_span=("neff_span", "mean"), neff_span_sd=("neff_span", "std"),
        neff_makespan=("neff_makespan", "mean"))
    s["neff_over_N"] = s.neff_span / s.N
    d.to_csv(OUT / "item7_concurrency_cells.csv", index=False)
    s.to_csv(OUT / "item7_concurrency.csv", index=False)
    return s


def item8():
    rows, per_call = [], []
    for exp, base, arm in [("G6", "nobatch", "greedy"), ("X9", "one", "two"), ("X10", "one", "one_batch"),
                           ("X10", "one", "two"), ("X10", "one", "two_batch")]:
        m = paired(exp, base, arm).dropna(subset=["vla_calls", "vla_calls_b"])
        # 20% of episodes make no VLA call (end before any pick); keep them, use log(1 + calls)
        for n, g in m.groupby("N"):
            y = np.log(np.r_[g.wall_b.values, g.wall.values])
            a = np.r_[np.zeros(len(g)), np.ones(len(g))]
            lv = np.log1p(np.r_[g.vla_calls_b.values, g.vla_calls.values])
            rep = np.r_[g.rep.values, g.rep.values]; spec = np.r_[g.spec.values, g.spec.values]
            b0, s0, p0, _ = mixed(y, np.c_[np.ones_like(a), a], [rep, spec])
            b1, s1, p1, _ = mixed(y, np.c_[np.ones_like(a), a, lv - lv.mean()], [rep, spec])
            # OLS on paired differences: lr = beta0 + beta1 * dlog(vla_calls)
            dl = (np.log1p(g.vla_calls) - np.log1p(g.vla_calls_b)).values
            Xd = np.c_[np.ones(len(g)), dl]
            coef = np.linalg.lstsq(Xd, g.lr.values, rcond=None)[0]
            # cluster bootstrap of the adjusted intercept
            ks = np.unique(g.rep.values); draws = []
            for _ in range(2000):
                pick = RNG.choice(ks, len(ks))
                idx = np.concatenate([np.where(g.rep.values == k)[0] for k in pick])
                draws.append(np.linalg.lstsq(Xd[idx], g.lr.values[idx], rcond=None)[0][0])
            rows.append(dict(experiment=exp, arm=arm, N=n, pairs=len(g),
                             vla_calls_base=g.vla_calls_b.mean(), vla_calls_arm=g.vla_calls.mean(),
                             share_pairs_same_calls=(g.vla_calls == g.vla_calls_b).mean(),
                             mm_unadj_pct=pct(b0[1]), mm_unadj_lo=pct(b0[1] - 1.96 * s0[1]), mm_unadj_hi=pct(b0[1] + 1.96 * s0[1]),
                             mm_adj_pct=pct(b1[1]), mm_adj_lo=pct(b1[1] - 1.96 * s1[1]), mm_adj_hi=pct(b1[1] + 1.96 * s1[1]),
                             mm_elasticity_vla=b1[2],
                             diff_adj_pct=pct(coef[0]), diff_adj_boot_lo=pct(np.percentile(draws, 2.5)),
                             diff_adj_boot_hi=pct(np.percentile(draws, 97.5)), diff_slope=coef[1]))
            for lab, w, v in (("base", g.wall_b, g.vla_calls_b), ("arm", g.wall, g.vla_calls)):
                k = v > 0  # per-call time only over episodes that made VLA calls
                per_call.append(dict(experiment=exp, arm=base if lab == "base" else arm, N=n,
                                     episodes_with_calls=int(k.sum()), vla_calls_mean=v[k].mean(),
                                     wall_per_vla_call_s=(w[k] / v[k]).mean(), median=(w[k] / v[k]).median(),
                                     ratio_of_sums=w[k].sum() / v[k].sum()))
    d = pd.DataFrame(rows)
    pc = pd.DataFrame(per_call).drop_duplicates(["experiment", "arm", "N"])
    d.to_csv(OUT / "item8_vla_covariate.csv", index=False)
    pc.to_csv(OUT / "item8_wall_per_vla_call.csv", index=False)
    return d, pc


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    import sys
    which = sys.argv[1:] or ["1", "2", "3", "7", "8"]
    if "1" in which:
        lev, x11 = item1()
        cols = ["experiment", "arm", "N", "repeats", "paired_episodes", "episode_pct", "boot_lo", "boot_hi", "clt_lo",
                "clt_hi", "mm_lo", "mm_hi", "mm_p_holm", "mm2_lo", "mm2_hi", "mm2_p_holm", "clt_p_holm", "boot_p_holm"]
        print(lev[cols].round(3).to_string(index=False)); print(x11[cols].round(3).to_string(index=False))
    if "2" in which:
        print(item2().round(3).T.to_string())
    if "3" in which:
        per, g = item3(); print(per.round(1).to_string(index=False)); print(g.round(1).to_string(index=False))
    if "7" in which:
        print(item7().round(2).to_string(index=False))
    if "8" in which:
        d, pc = item8(); print(d.round(3).to_string(index=False)); print(pc.round(2).to_string(index=False))
