"""Reviewer point 1: when does migration happen? Replay X10 N=32 (and N=16) baseline traces with
Molmo service times scaled by f_m and VLA service times by f_v (as a stand-in for other model
mixes), and predict single levers and the combination.

    .venv/bin/python analysis/review/sensitivity.py

'absorbed' = 1 - (best single-lever gain) / (combination gain): near 1 means each single lever
is absorbed by the other service (migration); near 0 means one lever already gets the combined gain.
Writes r1_sensitivity.csv.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from common import OUT
import sim_review as sr

F = [0.25, 0.5, 1.0, 2.0]


def scaled(eps, fm, fv):
    e2 = copy.deepcopy(eps)
    for v in e2.values():
        v['seq'] = [(g, s, x * (fm if s == 'molmo' else fv)) for g, s, x in v['seq']]
    return e2


def main():
    rows = []
    for N in (16, 32):
        tr = sr.traces('X10', N)
        for fm in F:
            for fv in F:
                E = [scaled(e, fm, fv) for e in tr]
                w = {k: np.mean([sr.simulate(e, N, *cfg)['wall'] for e in E])
                     for k, cfg in {'base': (1, 1), 'batch': (1, 16), 'replica': (2, 1), 'both': (2, 16)}.items()}
                g = {k: 100 * (1 - w[k] / w['base']) for k in ('batch', 'replica', 'both')}
                rows.append(dict(N=N, f_molmo=fm, f_vla=fv, base_wall=w['base'], **{f'gain_{k}': v for k, v in g.items()},
                                 absorbed=1 - max(g['batch'], g['replica']) / g['both'] if g['both'] > 0.5 else np.nan))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'r1_sensitivity.csv', index=False)
    print(d.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
