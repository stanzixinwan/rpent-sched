"""Exact load-dependent MVA prediction of lever arms, calibrated only on each
experiment's baseline arm. Offline; reads proxy logs + episode traces."""
import json, glob, os, math, csv, collections
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, 'results', *p)
EXPS = {  # name: (dir, baseline, {arm: (molmo_servers, vla_maxbatch)}, Ns)
 'X10': ('molmo_replicas/20261121-024728', 'one',
         {'one': (1, 1), 'one_batch': (1, 16), 'two': (2, 1), 'two_batch': (2, 16)}, [16, 32]),
 'X9':  ('molmo_replicas/20261120-203315', 'one', {'one': (1, 1), 'two': (2, 1)}, [8, 16, 32]),
 'G6':  ('g6/20261119-180501', 'nobatch', {'nobatch': (1, 1), 'greedy': (1, 16)}, [8, 16]),
}
cb = {int(r['batch']): float(r['c_b_vs_single_call'])
      for r in csv.DictReader(open(R('paper/unified/batch_cost.csv')))}
def c(b):  # batch time relative to the unbatched (b=1) proxy path; interpolate in log2 b
    ks = sorted(cb); b = min(b, ks[-1])
    if b in cb: return cb[b] / cb[1]
    lo = max(k for k in ks if k <= b); hi = min(k for k in ks if k >= b)
    f = (math.log2(b) - math.log2(lo)) / (math.log2(hi) - math.log2(lo))
    return (cb[lo] + f * (cb[hi] - cb[lo])) / cb[1]

def load_run(d):
    eps = {}
    for f in glob.glob(os.path.join(d, 'traces', '*.jsonl')):
        s = e = None
        for line in open(f):
            if '"episode_start"' in line or '"episode_end"' in line:
                j = json.loads(line)
                if j['type'] == 'episode_start': s = j['t']
                elif j['type'] == 'episode_end': e = j['t']; ex = j.get('exit_code')
        if s and e: eps[os.path.basename(f)[8:-6]] = dict(s=s, e=e, wall=e - s)
    calls = collections.defaultdict(list)  # (svc, ep) -> [(wait, service)]
    for svc in ('molmo', 'vla', 'sam3'):
        for line in open(os.path.join(d, f'proxy_{svc}.jsonl')):
            j = json.loads(line)
            if j.get('type') != 'rpc' or j['method'] == 'healthz' or j['episode'] not in eps: continue
            calls[svc, j['episode']].append((j['wait_s'], j['service_s'], j['t_dispatch'], j['t_done']))
    # time-average concurrency over the makespan
    t0 = min(v['s'] for v in eps.values()); t1 = max(v['e'] for v in eps.values())
    neff = sum(v['wall'] for v in eps.values()) / (t1 - t0)
    # max requests concurrently in service at each service (overlap check)
    over = {}
    for svc in ('molmo', 'vla'):
        ev = sorted([(c[2], 1) for k, cs in calls.items() if k[0] == svc for c in cs] +
                    [(c[3], -1) for k, cs in calls.items() if k[0] == svc for c in cs])
        x = m = 0
        for _, dlt in ev: x += dlt; m = max(m, x)
        over[svc] = m
    return eps, calls, neff, over

def cell(exp, arm, N):
    base, _, _, _ = EXPS[exp]
    runs = sorted(glob.glob(R(base, arm, f'N{N}_r*')))
    agg = collections.defaultdict(list); neffs = []; over = collections.Counter()
    for d in runs:
        eps, calls, neff, ov = load_run(d); neffs.append(neff)
        for k, v in ov.items(): over[k] = max(over[k], v)
        for ep, v in eps.items():
            agg['wall'].append(v['wall'])
            for svc in ('molmo', 'vla', 'sam3'):
                cs = calls.get((svc, ep), [])
                agg[svc + '_n'].append(len(cs))
                agg[svc + '_wait'].append(sum(c[0] for c in cs))
                agg[svc + '_svc'].append(sum(c[1] for c in cs))
    m = {k: float(np.mean(v)) for k, v in agg.items()}
    m['neff'] = float(np.mean(neffs)); m['n_eps'] = len(agg['wall']); m['runs'] = len(runs)
    m['overlap'] = dict(over)
    return m

def mva(N, Z, stations):
    """Exact MVA with load-dependent stations. stations: list of (D, alpha) where
    alpha(j) is the rate multiplier with j customers present (alpha=1 -> FCFS single server).
    Returns per-station residence times and cycle time at population N (integer)."""
    K = len(stations); p = [np.zeros(N + 1) for _ in range(K)]
    for k in range(K): p[k][0] = 1.0
    for n in range(1, N + 1):
        Rk = []
        for k, (D, a) in enumerate(stations):
            Rk.append(D * sum(j / a(j) * p[k][j - 1] for j in range(1, n + 1)))
        X = n / (Z + sum(Rk))
        for k, (D, a) in enumerate(stations):
            new = np.zeros(N + 1)
            for j in range(1, n + 1): new[j] = X * D / a(j) * p[k][j - 1]
            new[0] = max(0.0, 1 - new[1:].sum()); p[k] = new
    return Rk, Z + sum(Rk), X

def predict(cal, servers, bmax, N):
    """cal: baseline calibration at this N. N may be fractional (interpolate)."""
    Dm = cal['molmo_svc']; Dv = cal['vla_svc']
    Z = cal['wall'] - (cal['molmo_wait'] + Dm + cal['vla_wait'] + Dv)
    am = lambda j: min(j, servers)
    # batching server: with j episodes present, batch b=min(j,bmax) done in S*c(b) -> b/c(b) calls per S
    av = lambda j: min(j, bmax) / c(min(j, bmax))
    lo, hi = int(math.floor(N)), int(math.ceil(N)); f = N - lo
    out = []
    for n in {lo, hi}:
        Rk, _, _ = mva(max(n, 1), Z, [(Dm, am), (Dv, av)]); out.append((n, Rk))
    Rk = {n: r for n, r in out}
    rm = (1 - f) * Rk[lo][0] + f * Rk[hi][0]; rv = (1 - f) * Rk[lo][1] + f * Rk[hi][1]
    return dict(molmo_res=rm, vla_res=rv, wall=Z + rm + rv, Z=Z)

def main():
  rows = []; diag = []
  for exp, (base, barm, arms, Ns) in EXPS.items():
      for N in Ns:
          cal = cell(exp, barm, N)
          # self-check of the baseline: neff and nominal N
          base_pred = predict(cal, 1, 1, cal['neff'])
          diag.append(dict(exp=exp, N=N, neff=cal['neff'], overlap=cal['overlap'],
                           calls_m=cal['molmo_n'], calls_v=cal['vla_n'],
                           Sm=cal['molmo_svc'] / cal['molmo_n'], Sv=cal['vla_svc'] / cal['vla_n'],
                           Z=base_pred['Z'], base_fit_wall=base_pred['wall'], base_wall=cal['wall'],
                           base_fit_m=base_pred['molmo_res'], base_m=cal['molmo_wait'] + cal['molmo_svc'],
                           base_fit_v=base_pred['vla_res'], base_v=cal['vla_wait'] + cal['vla_svc'],
                           nominal_wall=predict(cal, 1, 1, N)['wall']))
          for arm, (srv, bm) in arms.items():
              if arm == barm: continue
              meas = cell(exp, arm, N)
              for mode, pop in (('neff_baseline', cal['neff']), ('nominal_N', N)):
                  p = predict(cal, srv, bm, pop); pb = predict(cal, 1, 1, pop)
                  rows.append(dict(
                      experiment=exp, N=N, arm=arm, population=mode, pop_used=round(pop, 2),
                      neff_measured_arm=round(meas['neff'], 2),
                      pred_molmo_res_s=p['molmo_res'], meas_molmo_res_s=meas['molmo_wait'] + meas['molmo_svc'],
                      pred_molmo_wait_s=p['molmo_res'] - cal['molmo_svc'], meas_molmo_wait_s=meas['molmo_wait'],
                      pred_vla_res_s=p['vla_res'], meas_vla_res_s=meas['vla_wait'] + meas['vla_svc'],
                      pred_wall_s=p['wall'], meas_wall_s=meas['wall'],
                      pred_pct_change=100 * (p['wall'] / pb['wall'] - 1),
                      meas_pct_change=100 * (meas['wall'] / cal['wall'] - 1),
                      meas_Z_s=meas['wall'] - meas['molmo_wait'] - meas['molmo_svc'] - meas['vla_wait'] - meas['vla_svc'],
                      pred_Z_s=p['Z']))
  out = R('paper/unified/mva_prediction.csv')
  with open(out, 'w', newline='') as fh:
      w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
      for r in rows: w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
  for d in diag: print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()})
  print(open(out).read())

if __name__ == '__main__':
    main()
