"""Reviewer point 4: time-aligned view of where episodes are, X10 at N=32 (A100).

    .venv/bin/python analysis/review/timeline.py [--repeat 0]

For each arm (one, one_batch, two, two_batch) and one repeat, count at every second how many
episodes are in Molmo queue, Molmo service, VLA queue, VLA service, SAM3 (wait+service) or
elsewhere (client and simulator), from proxy records (t_arrive, t_dispatch, t_done) and the
episode start/end events. Writes r4_timeline.csv, r4_timeline_shares.csv and r4_timeline.pdf.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import OUT, RES
import mva_prediction as mp

ARMS = [('one', 'baseline'), ('one_batch', '+VLA batching'), ('two', '+Molmo replica'), ('two_batch', 'both')]
STATES = ['molmo_q', 'molmo_s', 'vla_q', 'vla_s', 'sam3', 'other']
LABEL = {'molmo_q': 'Molmo queue', 'molmo_s': 'Molmo service', 'vla_q': 'VLA queue', 'vla_s': 'VLA service',
         'sam3': 'SAM3', 'other': 'Client + simulator'}
COLOR = {'molmo_q': '#c0392b', 'molmo_s': '#e8a29a', 'vla_q': '#eb6834', 'vla_s': '#f5c08a',
         'sam3': '#1baf7a', 'other': '#cfd8e3'}


def run_series(d, dt=0.05):
    st, en = {}, {}
    for f in glob.glob(os.path.join(d, 'traces', '*.jsonl')):
        for line in open(f):
            if '"episode_start"' in line or '"episode_end"' in line:
                j = json.loads(line)
                (st if j['type'] == 'episode_start' else en)[j['episode']] = j['t']
    eps = [e for e in en if e in st]
    t0 = min(st[e] for e in eps); t1 = max(en[e] for e in eps)
    T = np.arange(0, t1 - t0, dt)
    cnt = {s: np.zeros(len(T)) for s in STATES}
    active = np.zeros(len(T))

    def add(state, a, b, w=1):
        i, k = int((a - t0) / dt), int(np.ceil((b - t0) / dt))
        cnt[state][max(i, 0):max(k, 0)] += w
    for e in eps:
        add('other', st[e], en[e]); active[int((st[e] - t0) / dt):int(np.ceil((en[e] - t0) / dt))] += 1
    for svc in ('molmo', 'vla', 'sam3'):
        for line in open(os.path.join(d, f'proxy_{svc}.jsonl')):
            j = json.loads(line)
            if j.get('type') != 'rpc' or j['method'] == 'healthz' or j['episode'] not in en:
                continue
            for state, a, b in ((f'{svc}_q' if svc != 'sam3' else 'sam3', j['t_arrive'], j['t_dispatch']),
                                (f'{svc}_s' if svc != 'sam3' else 'sam3', j['t_dispatch'], j['t_done'])):
                add(state, a, b); add('other', a, b, -1)  # move the interval out of 'other'
    return T, cnt, active


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--repeat', type=int, default=0)
    a = ap.parse_args()
    base = mp.EXPS['X10'][0]
    rows, shares = [], []
    fig, axs = plt.subplots(2, 2, figsize=(3.45, 2.3), sharey=True, sharex=True)
    axs = axs.ravel()
    for ax, (arm, title) in zip(axs, ARMS):
        d = sorted(glob.glob(str(RES / base / arm / f'N32_r{a.repeat}')))[0]
        T, cnt, active = run_series(d)
        for i, t in enumerate(T):
            rows.append(dict(arm=arm, t=t, **{s: cnt[s][i] for s in STATES}))
        tot = sum(cnt[s].sum() for s in STATES)
        shares.append(dict(arm=arm, makespan_s=T[-1], **{s: cnt[s].sum() / tot for s in STATES}))
        ax.stackplot(T / 60, [cnt[s] for s in STATES], colors=[COLOR[s] for s in STATES], linewidth=0)
        ax.set_title(title, fontsize=7, pad=2)
        ax.tick_params(labelsize=6.5)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel('episodes', fontsize=7); axs[2].set_ylabel('episodes', fontsize=7)
    axs[2].set_xlabel('minutes', fontsize=7); axs[3].set_xlabel('minutes', fontsize=7)
    hs = [plt.Rectangle((0, 0), 1, 1, color=COLOR[s]) for s in STATES]
    fig.legend(hs, [LABEL[s] for s in STATES], ncol=3, fontsize=6.3, loc='lower center',
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=0.3, w_pad=0.3)
    fig.savefig(OUT / 'r4_timeline.pdf', bbox_inches='tight')
    pd.DataFrame(rows).to_csv(OUT / 'r4_timeline.csv', index=False)
    s = pd.DataFrame(shares); s.to_csv(OUT / 'r4_timeline_shares.csv', index=False)
    print(s.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
