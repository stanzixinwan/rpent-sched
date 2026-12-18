"""Reviewer point 3: compare predictors of lever gains on the same cells.

    .venv/bin/python analysis/review/predictors.py

Every predictor sees only the baseline arm of the cell it predicts (plus single-model c(b)):
  amdahl   time-share bound (paper Sec. 5.2): remove the targeted queue(s); for batching also
           VLA service x (1 - c(b)/b), b = min(N, 16).
  bneck    asymptotic bottleneck analysis: R = max(D + Z, N * D_max), D_max the largest
           per-episode demand on one server (Molmo: D_m / replicas; VLA: D_v c(b)/b).
  mva      exact MVA with load-dependent stations (mva_prediction.py), ratio to its own baseline.
  replay   trace replay with no interference (sim_review 'none').
  replay+x replay with slowdowns calibrated in the *other* experiments (sim_review 'cross'):
           X10 <- X9 replica co-run + G6 batch; X9 <- X10 replica; G6 <- X10 batch.
Output: results/paper/review/r3_predictors.csv (per cell) and r3_predictors_summary.csv.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from common import OUT
import mva_prediction as mp

ARMS = {'one_batch': (1, 16), 'two': (2, 1), 'two_batch': (2, 16), 'greedy': (1, 16)}


def amdahl(cal, srv, bm, N):
    g = 0.0
    if srv == 2:
        g += cal['molmo_wait']
    if bm > 1:
        b = min(N, bm)
        g += cal['vla_wait'] + cal['vla_svc'] * (1 - mp.c(b) / b)
    return -100 * g / cal['wall']


def bneck_R(cal, srv, bm, N):
    Dm, Dv = cal['molmo_svc'], cal['vla_svc']
    Z = cal['wall'] - (cal['molmo_wait'] + Dm + cal['vla_wait'] + Dv)
    b = min(N, bm)
    Dv_eff = Dv * mp.c(b) / b
    return max(Z + Dm + Dv_eff, N * max(Dm / srv, Dv_eff))


def main():
    tr = pd.read_csv(OUT / 'item4_tracesim_interference.csv')
    rows = []
    for exp, (_, barm, arms, Ns) in mp.EXPS.items():
        for N in Ns:
            cal = mp.cell(exp, barm, N)
            mb = mp.predict(cal, 1, 1, N)['wall']
            rb = bneck_R(cal, 1, 1, N)
            for arm, (srv, bm) in arms.items():
                if arm == barm:
                    continue
                t = tr[(tr.experiment == exp) & (tr.N == N) & (tr.arm == arm)].set_index('variant')
                rows.append(dict(
                    experiment=exp, N=N, arm=arm, meas=t.meas_pct.iloc[0],
                    amdahl=amdahl(cal, srv, bm, N),
                    bneck=100 * (bneck_R(cal, srv, bm, N) / rb - 1),
                    mva=100 * (mp.predict(cal, srv, bm, N)['wall'] / mb - 1),
                    replay=t.loc['none', 'pred_pct'], replay_x=t.loc['cross', 'pred_pct'],
                    combo=(srv == 2 and bm > 1)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'r3_predictors.csv', index=False)
    P = ['amdahl', 'bneck', 'mva', 'replay', 'replay_x']
    out = []
    for p in P:
        e = d[p] - d.meas
        # pairwise ordering of levers within the same experiment and N
        agree = tot = 0
        for _, g in d.groupby(['experiment', 'N']):
            for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
                tot += 1; agree += np.sign(a[p] - b[p]) == np.sign(a.meas - b.meas)
        out.append(dict(predictor=p, mae_all=e.abs().mean(), mae_single=e[~d.combo].abs().mean(),
                        mae_combo=e[d.combo].abs().mean(), bias=e.mean(), max_abs=e.abs().max(),
                        order_agree=f'{agree}/{tot}', corr=np.corrcoef(d[p], d.meas)[0, 1]))
    s = pd.DataFrame(out)
    s.to_csv(OUT / 'r3_predictors_summary.csv', index=False)
    print(d.round(1).to_string(index=False)); print(s.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
