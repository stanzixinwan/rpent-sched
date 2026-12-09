"""Trace-driven closed-system replay: each baseline episode is replayed as its own
sequence of (client gap, service call) pairs; servers are re-simulated under each arm's
configuration (Molmo replicas, VLA greedy batching). Calibrated only on baseline runs."""
import json, glob, os, heapq, collections, math, sys
sys.path.insert(0, os.path.dirname(__file__))
from mva_prediction import EXPS, R, c, cell

def episodes(d):
    starts, ends = {}, {}
    for f in glob.glob(os.path.join(d, 'traces', '*.jsonl')):
        for l in open(f):
            if '"episode_start"' in l or '"episode_end"' in l:
                j = json.loads(l); (starts if j['type'] == 'episode_start' else ends)[j['episode']] = j['t']
    calls = collections.defaultdict(list)
    for svc in ('molmo', 'vla'):
        for l in open(os.path.join(d, f'proxy_{svc}.jsonl')):
            j = json.loads(l)
            if j['method'] == 'healthz' or j['episode'] not in ends: continue
            calls[j['episode']].append((j['t_arrive'], j['t_done'], svc, j['service_s']))
    eps = {}
    for e in ends:
        cs = sorted(calls[e]); prev = starts[e]; seq = []
        for ta, td, svc, s in cs:
            seq.append((max(0.0, ta - prev), svc, s)); prev = td
        eps[e] = dict(start=starts[e], seq=seq, tail=ends[e] - prev)
    return eps

def simulate(eps, N, molmo_servers, vla_bmax):
    order = sorted(eps, key=lambda e: eps[e]['start'])
    t = 0.0; ev = []; k = 0; seqn = 0
    def push(tm, kind, *a):
        nonlocal seqn; seqn += 1; heapq.heappush(ev, (tm, seqn, kind, a))
    st = {e: dict(i=0, wait={'molmo': 0., 'vla': 0.}) for e in order}
    mq, vq = collections.deque(), collections.deque(); mbusy = 0; vbusy = False
    def start_ep(e, tm):
        st[e]['t0'] = tm; nxt(e, tm)
    def nxt(e, tm):
        s = st[e]; seq = eps[e]['seq']
        if s['i'] < len(seq): push(tm + seq[s['i']][0], 'arrive', e)
        else: push(tm + eps[e]['tail'], 'end', e)
    def try_m(tm):
        nonlocal mbusy
        while mbusy < molmo_servers and mq:
            e, ta = mq.popleft(); mbusy += 1; st[e]['wait']['molmo'] += tm - ta
            push(tm + eps[e]['seq'][st[e]['i']][2], 'mdone', e)
    def try_v(tm):
        nonlocal vbusy
        if vbusy or not vq: return
        b = [vq.popleft() for _ in range(min(vla_bmax, len(vq)))]
        S = sum(eps[e]['seq'][st[e]['i']][2] for e, _ in b) / len(b) * c(len(b))
        for e, ta in b: st[e]['wait']['vla'] += tm - ta
        vbusy = True; push(tm + S, 'vdone', [e for e, _ in b])
    for e in order[:N]: start_ep(e, 0.0)
    k = N
    while ev:
        tm, _, kind, a = heapq.heappop(ev)
        if kind == 'arrive':
            e = a[0]; svc = eps[e]['seq'][st[e]['i']][1]
            (mq if svc == 'molmo' else vq).append((e, tm)); try_m(tm); try_v(tm)
        elif kind == 'mdone':
            e = a[0]; mbusy -= 1; st[e]['i'] += 1; nxt(e, tm); try_m(tm)
        elif kind == 'vdone':
            vbusy = False
            for e in a[0]: st[e]['i'] += 1; nxt(e, tm)
            try_v(tm)
        elif kind == 'end':
            st[a[0]]['wall'] = tm - st[a[0]]['t0']
            if k < len(order): start_ep(order[k], tm); k += 1
    n = len(order)
    return dict(wall=sum(st[e]['wall'] for e in order) / n,
                molmo_wait=sum(st[e]['wait']['molmo'] for e in order) / n,
                vla_wait=sum(st[e]['wait']['vla'] for e in order) / n)

if __name__ == '__main__':
    import csv
    rows = list(csv.DictReader(open(R('paper/unified/mva_prediction.csv'))))
    out = []
    for exp, (base, barm, arms, Ns) in EXPS.items():
        for N in Ns:
            runs = sorted(glob.glob(R(base, barm, f'N{N}_r*')))
            E = [episodes(d) for d in runs]
            def avg(srv, bm):
                rs = [simulate(e, N, srv, bm) for e in E]
                return {k: sum(r[k] for r in rs) / len(rs) for k in rs[0]}
            b = avg(1, 1); mb = cell(exp, barm, N)
            out.append((exp, N, barm, b, mb, b))
            for arm, (srv, bm) in arms.items():
                if arm != barm: out.append((exp, N, arm, avg(srv, bm), cell(exp, arm, N), b))
    w = csv.writer(open(R('paper/unified/mva_prediction_tracesim.csv'), 'w', newline=''))
    w.writerow(['experiment', 'N', 'arm', 'pred_molmo_wait_s', 'meas_molmo_wait_s', 'pred_vla_wait_s',
                'meas_vla_wait_s', 'pred_wall_s', 'meas_wall_s', 'pred_pct_change', 'meas_pct_change'])
    base_meas = {}
    for exp, N, arm, p, m, b in out:
        if arm == EXPS[exp][1]: base_meas[exp, N] = m['wall']
        r = [exp, N, arm, p['molmo_wait'], m['molmo_wait'], p['vla_wait'], m['vla_wait'], p['wall'], m['wall'],
             100 * (p['wall'] / b['wall'] - 1), 100 * (m['wall'] / base_meas[exp, N] - 1)]
        w.writerow([round(x, 2) if isinstance(x, float) else x for x in r]); print(*[round(x, 1) if isinstance(x, float) else x for x in r], sep='\t')
