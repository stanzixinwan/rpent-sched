"""Review items 4, 5, 6: trace replay with interference factors, counterfactual Thor c(b),
and the batching bound from the measured batch-size distribution.

    .venv/bin/python analysis/review/sim_review.py

Replay model = analysis/trace_sim.py, extended with two slowdown factors:
  s_mm  Molmo replica co-run: while both replicas are busy each progresses at rate 1/s_mm
        (fluid processor sharing; with one replica busy, rate 1).
  s_vb  VLA batch: a batch of b >= 2 takes s_vb * mean(service) * c(b)/c(1).
With s_mm = s_vb = 1 it reproduces trace_sim.py exactly (checked in item4, column 'none').
"""
from __future__ import annotations

import collections
import heapq
import math

import numpy as np
import pandas as pd

import common as C
from common import DIRS, OUT, RES, cu, proxy
import mva_prediction as mp
import trace_sim as ts

EXPS = mp.EXPS  # X10, X9, G6 as in paper Sec. 5.3 (notes Sec. 16)


def cnorm(cb: dict[int, float]):
    ks = sorted(cb)

    def c(b):
        b = min(b, ks[-1])
        if b in cb:
            return cb[b] / cb[1]
        lo = max(k for k in ks if k <= b); hi = min(k for k in ks if k >= b)
        f = (math.log2(b) - math.log2(lo)) / (math.log2(hi) - math.log2(lo))
        return (cb[lo] + f * (cb[hi] - cb[lo])) / cb[1]
    return c


C_A100 = mp.c


def thor_cb() -> dict[int, float]:
    d = RES / "model_profile" / "20261201-002025" / "analysis"
    b = pd.read_csv(d / "batch.csv"); e = pd.read_csv(d / "energy.csv")
    solo = float(e[(e.service == "vla") & (e.phase == "timing")].lat_p50_ms.iloc[0])
    return {int(r.batch): float(r.lat_p50_ms) / solo for r in b.itertuples()}


def simulate(eps, N, molmo_servers, vla_bmax, c=C_A100, s_mm=1.0, s_vb=1.0):
    order = sorted(eps, key=lambda e: eps[e]['start'])
    ev = []; seqn = 0

    def push(tm, kind, *a):
        nonlocal seqn; seqn += 1; heapq.heappush(ev, (tm, seqn, kind, a))
    st = {e: dict(i=0, wait={'molmo': 0., 'vla': 0.}) for e in order}
    mq, vq = collections.deque(), collections.deque()
    run = {}  # molmo running: e -> [remaining_work, last_t, version]
    vbusy = False

    def rate():
        return 1.0 / s_mm if len(run) >= 2 else 1.0

    def resched(tm):
        r = rate()
        for e, j in run.items():
            j[2] += 1
            push(tm + j[0] / r, 'mdone', e, j[2])

    def advance(tm):
        r = rate()
        for j in run.values():
            j[0] -= (tm - j[1]) * r; j[1] = tm

    def nxt(e, tm):
        s = st[e]; seq = eps[e]['seq']
        if s['i'] < len(seq):
            push(tm + seq[s['i']][0], 'arrive', e)
        else:
            push(tm + eps[e]['tail'], 'end', e)

    def start_ep(e, tm):
        st[e]['t0'] = tm; nxt(e, tm)

    def try_m(tm):
        changed = False
        while len(run) < molmo_servers and mq:
            e, ta = mq.popleft(); st[e]['wait']['molmo'] += tm - ta
            advance(tm); run[e] = [eps[e]['seq'][st[e]['i']][2], tm, 0]; changed = True
        if changed:
            resched(tm)

    def try_v(tm):
        nonlocal vbusy
        if vbusy or not vq:
            return
        b = [vq.popleft() for _ in range(min(vla_bmax, len(vq)))]
        S = sum(eps[e]['seq'][st[e]['i']][2] for e, _ in b) / len(b) * c(len(b)) * (s_vb if len(b) > 1 else 1.0)
        for e, ta in b:
            st[e]['wait']['vla'] += tm - ta
        vbusy = True; push(tm + S, 'vdone', [e for e, _ in b])

    for e in order[:N]:
        start_ep(e, 0.0)
    k = N
    while ev:
        tm, _, kind, a = heapq.heappop(ev)
        if kind == 'arrive':
            e = a[0]; svc = eps[e]['seq'][st[e]['i']][1]
            (mq if svc == 'molmo' else vq).append((e, tm)); try_m(tm); try_v(tm)
        elif kind == 'mdone':
            e, ver = a
            if e not in run or run[e][2] != ver:
                continue
            advance(tm); del run[e]; st[e]['i'] += 1; nxt(e, tm)
            resched(tm); try_m(tm)
        elif kind == 'vdone':
            vbusy = False
            for e in a[0]:
                st[e]['i'] += 1; nxt(e, tm)
            try_v(tm)
        elif kind == 'end':
            st[a[0]]['wall'] = tm - st[a[0]]['t0']
            if k < len(order):
                start_ep(order[k], tm); k += 1
    n = len(order)
    return dict(wall=sum(st[e]['wall'] for e in order) / n,
                molmo_wait=sum(st[e]['wait']['molmo'] for e in order) / n,
                vla_wait=sum(st[e]['wait']['vla'] for e in order) / n)


_TR = {}


def traces(exp, N):
    if (exp, N) not in _TR:
        base, barm = EXPS[exp][0], EXPS[exp][1]
        _TR[exp, N] = [ts.episodes(str(d)) for d in sorted((RES / base / barm).glob(f'N{N}_r*'))]
    return _TR[exp, N]


def avg(exp, N, srv, bm, **kw):
    rs = [simulate(e, N, srv, bm, **kw) for e in traces(exp, N)]
    return {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}


# ---------- interference factors ----------
def molmo_svc(exp, arm, N=None):
    d = pd.concat([proxy(c, 'molmo') for n, _, c in cu.cells(RES / DIRS[exp], arm) if N is None or n == N])
    return d


def overlap_frac(cell):
    d = proxy(cell, 'molmo')
    if 'replica' not in d:
        return d.assign(ov=0.0)
    iv = d[['t_dispatch', 't_done', 'replica']].values
    ov = []
    for a0, b0, r0 in iv:
        o = sum(max(0.0, min(b0, b) - max(a0, a)) for a, b, r in iv if r != r0)
        ov.append(o / (b0 - a0) if b0 > a0 else 0.0)
    return d.assign(ov=ov)


def s_mm_from(exp, two, one, Ns=None):
    """Full-overlap slowdown 1+k from mean(two)/mean(one) = 1 + k * mean(overlap), pooled over N."""
    num = den = 0.0; per = {}
    for N in sorted({n for n, _, _ in cu.cells(RES / DIRS[exp], two)}):
        if Ns and N not in Ns:
            continue
        t = pd.concat([overlap_frac(c) for n, _, c in cu.cells(RES / DIRS[exp], two) if n == N])
        o = molmo_svc(exp, one, N)
        k = (t.service_s.mean() / o.service_s.mean() - 1) / t.ov.mean()
        per[N] = 1 + k; num += k * len(t); den += len(t)
    return 1 + num / den, per


def s_vb_from(exp, base, arm, Ns=None):
    """Measured batch (b>=2) service / (baseline mean single service x c(b)/c(1)), pooled."""
    rs = []; per = {}
    for N in sorted({n for n, _, _ in cu.cells(RES / DIRS[exp], arm)}):
        if Ns and N not in Ns:
            continue
        s0 = pd.concat([proxy(c, 'vla') for n, _, c in cu.cells(RES / DIRS[exp], base) if n == N]).service_s.mean()
        x = []
        for n, r, c in cu.cells(RES / DIRS[exp], arm):
            if n != N:
                continue
            d = proxy(c, 'vla').groupby('batch_id').agg(b=('batch_size', 'first'), s=('service_s', 'first'))
            d = d[d.b >= 2]
            x += list(d.s / (s0 * d.b.map(C_A100)))
        per[N] = float(np.mean(x)); rs += x
    return float(np.mean(rs)), per


def b1b():
    col = pd.read_csv(RES / 'paper' / 'unified' / 'colocation.csv')
    r = col[(col['mode'] == 'mps') & (col.kind == 'molmo') & (col['with'] == 'llm=4')]
    return float(r.lat_p50_x.iloc[0])


def item4():
    f = {}
    f['b1b_smm'] = b1b()
    f['x9_smm'], f['x9_smm_perN'] = s_mm_from('X9', 'two', 'one')
    f['x10_smm'], f['x10_smm_perN'] = s_mm_from('X10', 'two', 'one')
    f['x10b_smm'], f['x10b_smm_perN'] = s_mm_from('X10', 'two_batch', 'one_batch')
    f['g6_svb'], f['g6_svb_perN'] = s_vb_from('G6', 'nobatch', 'greedy')
    f['x10_svb'], f['x10_svb_perN'] = s_vb_from('X10', 'one', 'one_batch')
    f['x10b_svb'], f['x10b_svb_perN'] = s_vb_from('X10', 'one', 'two_batch')
    print(f)

    def variants(exp, N, arm):
        """(s_mm, s_vb) per calibration variant. 'cross' never uses the predicted experiment."""
        v = {'none': (1.0, 1.0), 'b1b': (f['b1b_smm'], 1.0)}
        if exp == 'X10':
            v['cross'] = (f['x9_smm'], f['g6_svb'])
            om = f['x10b_smm_perN'][N] if arm == 'two_batch' else f['x10_smm_perN'].get(N, 1.0)
            ob = f['x10b_svb_perN'][N] if arm == 'two_batch' else f['x10_svb_perN'].get(N, 1.0)
            v['oracle'] = (om, ob)
        elif exp == 'X9':
            v['cross'] = (f['x10_smm'], 1.0)
            v['oracle'] = (s_mm_from('X9', 'two', 'one', [N])[0], 1.0)
        elif exp == 'G6':
            v['cross'] = (1.0, f['x10_svb'])
            v['oracle'] = (1.0, f['g6_svb_perN'][N])
        return v

    meas = pd.read_csv(RES / 'paper' / 'unified' / 'mva_prediction_tracesim.csv')
    rows = []
    for exp, (base, barm, arms, Ns) in EXPS.items():
        for N in Ns:
            b = avg(exp, N, 1, 1)
            for arm, (srv, bm) in arms.items():
                if arm == barm:
                    continue
                mrow = meas[(meas.experiment == exp) & (meas.N == N) & (meas.arm == arm)].iloc[0]
                for var, (smm, svb) in variants(exp, N, arm).items():
                    p = avg(exp, N, srv, bm, s_mm=smm, s_vb=svb)
                    pred = 100 * (p['wall'] / b['wall'] - 1)
                    rows.append(dict(experiment=exp, N=N, arm=arm, variant=var, s_mm=smm, s_vb=svb,
                                     pred_pct=pred, meas_pct=mrow.meas_pct_change, residual_pts=pred - mrow.meas_pct_change,
                                     pred_molmo_wait=p['molmo_wait'], meas_molmo_wait=mrow.meas_molmo_wait_s,
                                     pred_vla_wait=p['vla_wait'], meas_vla_wait=mrow.meas_vla_wait_s,
                                     orig_pred_pct=mrow.pred_pct_change))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'item4_tracesim_interference.csv', index=False)
    s = d.groupby('variant').residual_pts.agg(mean_abs=lambda x: x.abs().mean(), mean='mean', max_abs=lambda x: x.abs().max())
    s.to_csv(OUT / 'item4_residual_summary.csv')
    pd.DataFrame([{k: v for k, v in f.items()}]).to_csv(OUT / 'item4_factors.csv', index=False)
    return d, s, f


def item5():
    ct = thor_cb(); cT = cnorm(ct)
    rows = []
    bases = [('G6', [8, 16], [('one_batch', 1, 16)]), ('X9', [8, 16, 32], [('one_batch', 1, 16), ('two_batch', 2, 16)]),
             ('X10', [16, 32], [('one_batch', 1, 16), ('two_batch', 2, 16)])]
    for exp, Ns, arms in bases:
        for N in Ns:
            b = avg(exp, N, 1, 1)
            for arm, srv, bm in arms:
                pa = avg(exp, N, srv, bm, c=C_A100); pt = avg(exp, N, srv, bm, c=cT)
                rows.append(dict(baseline_trace=f"{exp}/{EXPS[exp][1]}", N=N, arm=arm,
                                 pred_pct_A100_c=100 * (pa['wall'] / b['wall'] - 1),
                                 pred_pct_Thor_c=100 * (pt['wall'] / b['wall'] - 1),
                                 vla_wait_base=b['vla_wait'], vla_wait_A100_c=pa['vla_wait'], vla_wait_Thor_c=pt['vla_wait']))
    d = pd.DataFrame(rows)
    cc = pd.DataFrame({'b': sorted(ct), 'thor_c_vs_single': [ct[k] for k in sorted(ct)],
                       'thor_c_norm': [cT(k) for k in sorted(ct)], 'a100_c_norm': [C_A100(k) for k in sorted(ct)]})
    d.to_csv(OUT / 'item5_counterfactual_thor_cb.csv', index=False)
    cc.to_csv(OUT / 'item5_cb_curves.csv', index=False)
    return d, cc


def item6():
    cb_raw = pd.read_csv(RES / 'paper' / 'unified' / 'batch_cost.csv').set_index('batch').c_b_vs_single_call.to_dict()
    lev = pd.read_csv(RES / 'paper' / 'unified' / 'levers.csv')
    rows = []
    for exp, base, arm in [('G6', 'nobatch', 'greedy'), ('X10', 'one', 'one_batch'), ('X10', 'one', 'two_batch')]:
        sh = cu.shares(RES / DIRS[exp])
        for N in sorted({n for n, _, _ in cu.cells(RES / DIRS[exp], arm)}):
            d = pd.concat([proxy(c, 'vla') for n, _, c in cu.cells(RES / DIRS[exp], arm) if n == N])
            bsz = d.batch_size.values
            dist = pd.Series(bsz).value_counts(normalize=True).sort_index()
            s = sh.loc[f'{base}_N{N}']
            per_norm = np.mean([C_A100(int(b)) / b for b in bsz])          # c relative to the b=1 proxy path
            per_raw = np.mean([cu.c_of(cb_raw, int(b)) / b for b in bsz])  # c relative to an ordinary call (paper)
            bmax = min(N, cu.MAX_BATCH)
            orig = s.vla_wait + s.vla_svc * (1 - cu.c_of(cb_raw, bmax) / bmax)
            new_n = s.vla_wait + s.vla_svc * (1 - per_norm)
            new_r = s.vla_wait + s.vla_svc * (1 - per_raw)
            add = s.molmo_wait if arm == 'two_batch' else 0.0
            L = lev[(lev.experiment == exp) & (lev.arm == arm) & (lev.N == N)].iloc[0]
            rows.append(dict(experiment=exp, arm=arm, N=N, calls=len(bsz), mean_batch_per_call=bsz.mean(),
                             dist=";".join(f"{int(k)}:{v:.2f}" for k, v in dist.items()),
                             vla_wait_share=s.vla_wait, vla_svc_share=s.vla_svc,
                             bound_orig_pct=-100 * (orig + add), bound_measured_dist_pct=-100 * (new_n + add),
                             bound_measured_dist_rawc_pct=-100 * (new_r + add),
                             svc_part_orig_pct=-100 * s.vla_svc * (1 - cu.c_of(cb_raw, bmax) / bmax),
                             svc_part_new_pct=-100 * s.vla_svc * (1 - per_norm),
                             measured_episode_pct=L.episode_pct, measured_ci_lo=L.episode_ci_lo,
                             within_new_bound=L.episode_pct >= -100 * (new_n + add),
                             ci_within_new_bound=L.episode_ci_lo >= -100 * (new_n + add)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'item6_batch_bound.csv', index=False)
    # configuration count behind "all ten configurations"
    lev['has_point_bound'] = lev.bound_pct.notna()
    lev['within'] = lev.episode_pct >= lev.bound_pct
    cnt = dict(lever_rows=len(lev), rows_with_point_bound=int(lev.has_point_bound.sum()),
               rows_lazy_range_bound=int((lev.arm == 'lazy').sum()),
               within_point_bound=int((lev.within & lev.has_point_bound).sum()),
               distinct_lever_arms=lev[['experiment', 'arm']].drop_duplicates().shape[0],
               rows_excl_G3=int(((lev.experiment != 'G3')).sum()),
               rows_excl_G3_and_X8=int(((lev.experiment != 'G3') & (lev.experiment != 'X8')).sum()))
    pd.DataFrame([cnt]).to_csv(OUT / 'item6_config_count.csv', index=False)
    return d, cnt


if __name__ == '__main__':
    import sys
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    which = sys.argv[1:] or ['4', '5', '6']
    if '6' in which:
        d, cnt = item6(); print(d.round(3).to_string(index=False)); print(cnt)
    if '5' in which:
        d, cc = item5(); print(cc.round(3).to_string(index=False)); print(d.round(2).to_string(index=False))
    if '4' in which:
        d, s, f = item4(); print(d.round(2).to_string(index=False)); print(s.round(2))
