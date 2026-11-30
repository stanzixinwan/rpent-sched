"""A1: closed-loop (re-queue) bound for each lever, from the baseline's own traces.

    python analysis/requeue_bound.py [--out results/paper/unified/requeue]

The first-order bound in collect_unified.py assumes time a lever frees simply
disappears. In a closed loop it does not: an episode that waits less at Molmo
reaches the VLA sooner and queues there (bottleneck migration). This replays
the *baseline* arm's recorded episodes (local time, per-request service time,
recorded launch order and N; see g3_sim.py) through simulated model servers
configured like each lever, and reports the predicted change in mean episode
time and makespan next to the measured one.

Server models:
  base        VLA: 1 server, batch 1.  Molmo: 1 server.  (validated against real)
  batch       VLA: when free, serves every queued request (up to 16) as one batch
              taking c(b) x mean(service) (c from M1, relative to a single call)
  two         Molmo: 2 servers
  two_batch   both

Variant ``+cpu`` additionally stretches local time by processor sharing:
local work of the episodes in a local phase shares ``vcpus`` cores, each
episode using at most ``u`` cores, with local time at N=1 as pure work. This
is the part the queue model leaves out: shorter queues put more episodes on
the CPU at once.

Variant ``+gpu`` multiplies service times by the per-call slowdown measured in
the arm itself (GPU interference): not a prediction, an attribution of the gap
between the queue model and the measurement.

Predictions are paired the same way as the measurement: per (N, repeat) cell,
the arm simulation against the base simulation of the same episodes.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g3_sim import extract_cell  # noqa: E402

R = Path("results")
EXPS = {  # experiment: (dir, baseline arm, {arm: server model})
    "G6": ("g6/20261119-180501", "nobatch", {"greedy": "batch"}),
    "X9": ("molmo_replicas/20261120-203315", "one", {"two": "two"}),
    "X10": ("molmo_replicas/20261121-024728", "one",
            {"one_batch": "batch", "two": "two", "two_batch": "two_batch"}),
}
MAX_BATCH = 16


def cost(c: dict[int, float], b: int) -> float:
    if b in c:
        return c[b]
    ks = sorted(c)
    lo = max(k for k in ks if k < b)
    hi = min(k for k in ks if k > b)
    return c[lo] + (c[hi] - c[lo]) * (b - lo) / (hi - lo)


def svc_means(cell_dir_glob: list[Path]) -> dict[str, float]:
    r = {"vla": [], "molmo": []}
    for cell in cell_dir_glob:
        for s in r:
            p = cell / f"proxy_{s}.jsonl"
            if not p.exists():
                continue
            for line in p.read_text().splitlines():
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if d.get("gated") and d.get("service_s") is not None:
                    r[s].append(float(d["service_s"]))
    return {k: float(np.mean(v)) if v else math.nan for k, v in r.items()}


def simulate(eps, n, model, c, cpu=None, scale=(1.0, 1.0)):
    """Closed loop, FIFO queues. cpu = (vcpus, u, work_scale) for processor-sharing local time."""
    molmo_k = 2 if model in ("two", "two_batch") else 1
    batching = model in ("batch", "two_batch")
    # batch-1 calls in the real batching arm still pay c(1); keep base at its measured service
    ev, seq = [], 0

    def push(t, kind, p):
        nonlocal seq
        heapq.heappush(ev, (t, seq, kind, p))
        seq += 1

    m = len(eps)
    pos = [0] * m
    t0, t1, wait = [0.0] * m, [0.0] * m, [0.0] * m
    q = [[], []]
    free = [1, molmo_k]
    pending = list(range(m))
    # processor sharing for local phases
    local_left = {}  # e -> remaining local work (s at full speed)
    last_t = 0.0

    def rate():
        k = len(local_left)
        if not cpu or k == 0:
            return 1.0
        vcpus, u, _ = cpu
        return min(1.0, vcpus / (u * k))

    def advance(t):
        nonlocal last_t
        if cpu and local_left:
            r = rate()
            for e in local_left:
                local_left[e] -= (t - last_t) * r
        last_t = t

    def start_local(e, t, dur):
        if cpu:
            advance(t)
            local_left[e] = dur * cpu[2]
            reschedule(t)
        else:
            push(t + dur, "arrive", e)

    def reschedule(t):
        # with PS, next completion moves whenever membership changes: push a check
        if local_left:
            r = rate()
            e = min(local_left, key=local_left.get)
            push(t + max(local_left[e], 0.0) / r, "ps", (e, len(local_left), round(local_left[e], 9)))

    def launch(t):
        e = pending.pop(0)
        t0[e] = t
        start_local(e, t, eps[e].local[0])

    def dispatch(s, t):
        while free[s] and q[s]:
            if s == 0 and batching:
                b = min(len(q[0]), MAX_BATCH)
                batch = [q[0].pop(0) for _ in range(b)]
                svc = cost(c, b) / cost(c, 1) * float(np.mean([eps[e].service[pos[e]] for e, _ in batch]))
                if b == 1:
                    svc = eps[batch[0][0]].service[pos[batch[0][0]]]
            else:
                batch = [q[s].pop(0)]
                svc = eps[batch[0][0]].service[pos[batch[0][0]]]
            svc *= scale[s]
            for e, a in batch:
                wait[e] += t - a
            free[s] -= 1
            push(t + svc, "served", (s, [e for e, _ in batch]))

    def arrive(e, t):
        ep = eps[e]
        if pos[e] == len(ep.server):
            t1[e] = t
            if pending:
                launch(t)
            return
        s = ep.server[pos[e]]
        q[s].append((e, t))
        dispatch(s, t)

    for _ in range(min(n, m)):
        launch(0.0)
    while ev:
        t, _, kind, p = heapq.heappop(ev)
        if kind == "ps":
            e, k, left = p
            if e not in local_left or len(local_left) != k:
                continue  # stale
            advance(t)
            if local_left[e] > 1e-6:
                reschedule(t)
                continue
            del local_left[e]
            reschedule(t)
            arrive(e, t)
        elif kind == "arrive":
            arrive(p, t)
        else:
            s, es = p
            free[s] += 1
            for e in es:
                pos[e] += 1
                start_local(e, t, eps[e].local[pos[e]])
            dispatch(s, t)
    wall = np.array(t1) - np.array(t0)
    return float(max(t1)), wall, np.array(wait)


def cells(root: Path, arm: str):
    for cell in sorted((root / arm).glob("N*_r*")):
        if (cell / "manifest.json").exists():
            man = json.loads((cell / "manifest.json").read_text())
            yield int(man["level"]), int(man["repeat"]), cell


def solo_scale(root: Path, base: str, levels_eps: dict) -> float:
    return 1.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/paper/unified/requeue")
    ap.add_argument("--vcpus", type=float, default=18.0, help="episode cgroup quota (c18)")
    ap.add_argument("--u", type=float, default=1.0, help="max cores one episode's local phase uses")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cb = pd.read_csv(R / "paper/unified/batch_cost.csv")
    c = dict(zip(cb.batch.astype(int), cb.c_b_vs_single_call.astype(float)))
    meas = pd.read_csv(R / "paper/unified/levers.csv")

    val, pred = [], []
    for exp, (d, base, arms) in EXPS.items():
        root = R / d
        for n, rep, cell in cells(root, base):
            eps, _ = extract_cell(base, cell)
            if not eps:
                continue
            eps.sort(key=lambda e: e.real["launch"])
            real_wall = np.mean([e.real["wall_s"] for e in eps])
            ms0, w0, q0 = simulate(eps, n, "base", c)
            val.append({"experiment": exp, "N": n, "repeat": rep, "episodes": len(eps),
                        "real_wall_s": real_wall, "sim_wall_s": w0.mean(),
                        "real_wait_s": np.mean([e.real["wait_s"] for e in eps]), "sim_wait_s": q0.mean()})
            # +cpu: local time recorded at N already contains contention at N; treat recorded local
            # time as work at the base contention, i.e. scale so the base sim reproduces it
            for arm, model in arms.items():
                ms1, w1, _ = simulate(eps, n, model, c)
                row = {"experiment": exp, "arm": arm, "N": n, "repeat": rep,
                       "queue_episode_pct": 100 * (np.exp(np.mean(np.log(w1 / w0))) - 1),
                       "queue_makespan_pct": 100 * (ms1 / ms0 - 1)}
                # processor sharing: calibrate work_scale so base+cpu matches base mean wall
                lo, hi = 0.2, 1.5
                for _ in range(25):
                    mid = (lo + hi) / 2
                    _, wb, _ = simulate(eps, n, "base", c, (args.vcpus, args.u, mid))
                    lo, hi = (mid, hi) if wb.mean() < w0.mean() else (lo, mid)
                cpu = (args.vcpus, args.u, (lo + hi) / 2)
                msb, wb, _ = simulate(eps, n, "base", c, cpu)
                msa, wa, _ = simulate(eps, n, model, c, cpu)
                row.update({"cpu_work_scale": cpu[2],
                            "cpu_episode_pct": 100 * (np.exp(np.mean(np.log(wa / wb))) - 1),
                            "cpu_makespan_pct": 100 * (msa / msb - 1)})
                # +gpu: per-call service inflation measured in the arm (GPU interference when the
                # lever lets more model work overlap). VLA in batching arms is per batch and already
                # carries c(b); scale it only against a batching reference (one_batch) when one exists.
                sb = svc_means([x for nn, _, x in cells(root, base) if nn == n])
                sa = svc_means([x for nn, _, x in cells(root, arm) if nn == n])
                ref = svc_means([x for nn, _, x in cells(root, "one_batch") if nn == n]) \
                    if (root / "one_batch").exists() else None
                fm = sa["molmo"] / sb["molmo"]
                if model == "two":
                    fv = sa["vla"] / sb["vla"]
                elif model == "two_batch" and ref:
                    fv = sa["vla"] / ref["vla"]
                else:
                    fv = 1.0
                msg, wg, _ = simulate(eps, n, model, c, scale=(fv, fm))
                row.update({"vla_svc_x": fv, "molmo_svc_x": fm,
                            "gpu_episode_pct": 100 * (np.exp(np.mean(np.log(wg / w0))) - 1),
                            "gpu_makespan_pct": 100 * (msg / ms0 - 1)})
                pred.append(row)

    v = pd.DataFrame(val)
    v.to_csv(out / "validation.csv", index=False)
    p = pd.DataFrame(pred)
    p.to_csv(out / "cells.csv", index=False)
    g = p.groupby(["experiment", "arm", "N"], as_index=False).mean(numeric_only=True).drop(columns="repeat")
    g = g.merge(meas[["experiment", "arm", "N", "episode_pct", "episode_ci_lo", "episode_ci_hi",
                      "makespan_pct", "bound_pct"]], on=["experiment", "arm", "N"], how="left")
    g.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(v.groupby(["experiment", "N"]).mean(numeric_only=True).round(1).to_string())
    print(g[["experiment", "arm", "N", "bound_pct", "queue_episode_pct", "cpu_episode_pct", "vla_svc_x", "molmo_svc_x", "gpu_episode_pct", "episode_pct",
             "episode_ci_lo", "episode_ci_hi", "queue_makespan_pct", "gpu_makespan_pct", "makespan_pct"]]
          .round(1).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
