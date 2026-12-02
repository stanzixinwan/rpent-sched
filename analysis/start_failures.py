"""Episodes that never started (the simulator exited before it was ready) and the
throughput recomputed without them, for every sweep cell under results/.

A start failure: returncode != 0, no tool calls, wall < 20 s. Where the episode
log survives it is also checked for "env_server exited" and the task/seed is read
from the agent command line. Throughput "started" counts only episodes that got
past start-up, over the same makespan; the gap to the raw rate is the bias of the
raw numbers (a failed start "finishes" in ~8 s and costs no model calls).

    python analysis/start_failures.py [results] [--out results/paper/start_failures]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

CELL = re.compile(r"^N(\d+)_r(\d+)$")
TASK = re.compile(r"--suite (\S+) --task (\d+) --seed (\d+)")


def is_start_failure(ep: dict) -> bool:
    return ep.get("returncode", 0) != 0 and not ep.get("tool_calls") and float(ep.get("wall_s", 1e9)) < 20


def cell_rows(root: Path):
    for man in sorted(root.rglob("manifest.json")):
        cell = man.parent
        m = CELL.match(cell.name)
        if not m or "record" in cell.parts or "warmup" in cell.parts or any(p.startswith("_") for p in cell.parts):
            continue
        try:
            d = json.loads(man.read_text())
        except Exception:
            continue
        eps = d.get("episodes")
        if not isinstance(eps, list) or not eps or not d.get("t_end"):
            continue
        span = float(d["t_end"]) - float(d["t_start"])
        fails = [e for e in eps if is_start_failure(e)]
        other = [e for e in eps if e.get("returncode", 0) != 0 and not is_start_failure(e)]
        confirmed, tasks = 0, Counter()
        for e in fails:
            log = cell / "logs" / f"episode_{e['episode']}.log"
            if log.is_file():
                txt = log.read_text(errors="replace")
                confirmed += "env_server exited" in txt
                t = TASK.search(txt)
                if t:
                    tasks[f"{t.group(1)}/{t.group(2)}"] += 1
        rel = cell.relative_to(root)
        yield {
            "experiment": str(rel.parent), "level": int(m.group(1)), "repeat": int(m.group(2)),
            "episodes": len(eps), "start_failures": len(fails), "confirmed_env_server": confirmed,
            "other_failures": len(other), "makespan_s": round(span, 1),
            "eph_raw": round(len(eps) / span * 3600, 2),
            "eph_started": round((len(eps) - len(fails)) / span * 3600, 2),
            "bias_pct": round(100 * len(fails) / len(eps), 2),
            "failed_tasks": ";".join(f"{k}x{v}" for k, v in sorted(tasks.items())),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results", nargs="?", default="results")
    ap.add_argument("--out", default="results/paper/start_failures")
    a = ap.parse_args()
    rows = list(cell_rows(Path(a.results)))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    agg = defaultdict(lambda: [0, 0, 0, 0, Counter(), 0.0, 0])
    for r in rows:
        g = agg[(r["experiment"], r["level"])]
        g[0] += r["episodes"]; g[1] += r["start_failures"]; g[2] += r["confirmed_env_server"]; g[3] += r["other_failures"]
        for kv in filter(None, r["failed_tasks"].split(";")):
            k, v = kv.rsplit("x", 1); g[4][k] += int(v)
        g[5] += r["makespan_s"]; g[6] += 1
    summ = []
    for (exp, lvl), g in sorted(agg.items()):
        summ.append({"experiment": exp, "level": lvl, "cells": g[6], "episodes": g[0], "start_failures": g[1],
                     "confirmed_env_server": g[2], "other_failures": g[3],
                     "eph_raw": round(g[0] / g[5] * 3600, 2), "eph_started": round((g[0] - g[1]) / g[5] * 3600, 2),
                     "bias_pct": round(100 * g[1] / g[0], 2),
                     "failed_tasks": ";".join(f"{k}x{v}" for k, v in sorted(g[4].items()))})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    tot = sum(r["episodes"] for r in rows); bad = sum(r["start_failures"] for r in rows)
    conf = sum(r["confirmed_env_server"] for r in rows)
    tasks = Counter()
    for s in summ:
        for kv in filter(None, s["failed_tasks"].split(";")):
            k, v = kv.rsplit("x", 1); tasks[k] += int(v)
    print(f"{len(rows)} cells, {tot} episodes, {bad} start failures ({100 * bad / tot:.1f}%), "
          f"{conf} confirmed from logs; tasks: {dict(tasks)}; other failures: {sum(r['other_failures'] for r in rows)}")
    print(f"-> {out}/cells.csv, summary.csv")


if __name__ == "__main__":
    main()
