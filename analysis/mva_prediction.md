# Predicting lever arms from baseline-only calibration

Scripts: `analysis/mva_prediction.py` (exact load-dependent MVA) and `analysis/trace_sim.py` (trace-driven closed replay).
Outputs: `results/paper/unified/mva_prediction.csv` (MVA) and `results/paper/unified/mva_prediction_tracesim.csv` (replay).
Each model is calibrated **only** on the baseline arm at the same N (X10/X9 `one`, G6 `nobatch`), using per-call proxy records (`proxy_{molmo,vla}.jsonl`, healthz removed) and episode start/end from `traces/`. Nothing is refit on the arm being predicted. The batching cost uses `batch_cost.csv` normalized to its b=1 entry: c(b)/c(1) for b = 2, 4, 8, 16 is 1.12, 1.34, 1.69 and 2.59.

## What the data says about the model's assumptions
- **The servers handle one request at a time.** The proxy gates Molmo at max_inflight=1, or 2 in the two-replica arms, and gates VLA at max_batch=1. The overlap check in the logs finds at most 2 requests in service at once. That excess is only touching timestamps at call boundaries.
- **The workload is not a stationary closed network.** Every run starts min(N, 32) episodes at t=0, and 32 episodes in total. At N=32 nothing replaces a finished episode, so the population drains. The time-average concurrency is about 0.61·N at N=32 and about 0.75·N at N=16.
- **Molmo calls come in a synchronized burst.** Each episode makes about 3 Molmo calls, at about 1.8 s per call. Most episodes make their first Molmo call 45–100 s after they start, all at about the same time. In X10 `one` at N=32, the queue at arrival rises to about 21, and the wait peaks at about 34 s. That transient is most of the Molmo queueing.

## Model A: exact MVA, which does not fit
The model has a delay station Z (baseline wall time minus the Molmo and VLA residence) and two load-dependent stations. Molmo has a rate of min(n, servers)/S_m. VLA has a rate of min(n, 16)/(S_v·c(b)/c(1)). Demands are per-call service time × calls per episode. When the population is the time-average concurrency, **MVA cannot reproduce its own baseline**. At N=16 it predicts a Molmo residence of 10.6 s against 20.3 s measured. At N=32 it predicts 15.0 s against 55.9 s. The baseline wall time comes out 13–20% low. When the population is the nominal N, wall time at N=32 comes out 15% high, and the VLA residence of the `two` arms is overpredicted by 2.6×. Its predicted % changes are sometimes close, for example X10 two_batch at N=16: -17.0% predicted against -16.8% measured. But the absolute queues are wrong by a factor of 2–4, so those matches do not count as validation. **Steady-state MVA is the wrong model, because the experiment is a synchronized transient.**

## Model B: trace-driven replay, which is the falsifiable prediction
Each baseline episode becomes its own sequence of (client gap, service call, measured service time). The sequences are replayed through re-simulated servers: 1 or 2 FIFO Molmo servers, and a VLA server that is FIFO or greedy-batches up to 16 at S·c(b)/c(1). The launch rule is the same as in the real runs.
On the baseline arms the replay reproduces wall time within 0.3%.

| exp | N | arm | Molmo wait pred / meas (s) | VLA wait pred / meas (s) | wall pred / meas (s) | Δ episode time pred / meas |
|---|---|---|---|---|---|---|
| X10 | 16 | one_batch | 16.3 / 18.7 | 2.9 / 2.6 | 105.8 / 108.0 | −12.2% / −10.2% |
| X10 | 16 | two | 2.5 / 3.9 | 25.8 / 25.0 | 114.4 / 114.2 | −5.0% / −5.1% |
| X10 | 16 | two_batch | 2.8 / 4.4 | 3.3 / 4.1 | 92.9 / 100.1 | −22.9% / −16.8% |
| X10 | 32 | one_batch | 52.3 / 54.4 | 2.6 / 2.8 | 173.6 / 176.0 | −5.6% / −4.3% |
| X10 | 32 | two | 11.1 / 20.0 | 31.4 / 30.7 | 160.7 / 171.6 | −12.6% / −6.7% |
| X10 | 32 | two_batch | 12.6 / 24.1 | 3.2 / 4.5 | 135.0 / 156.3 | −26.6% / −15.0% |
| X9 | 8 | two | 0.4 / 0.3 | 4.6 / 3.5 | 74.9 / 75.5 | −3.8% / −2.9% |
| X9 | 16 | two | 2.3 / 3.7 | 18.6 / 19.6 | 104.3 / 109.2 | −6.3% / −1.7% |
| X9 | 32 | two | 10.6 / 20.8 | 36.2 / 28.3 | 162.5 / 167.7 | −9.9% / −7.0% |
| G6 | 8 | greedy | 3.4 / 2.8 | 1.8 / 2.0 | 76.2 / 76.5 | −3.2% / −2.6% |
| G6 | 16 | greedy | 15.8 / 16.3 | 2.8 / 3.2 | 103.1 / 106.1 | −11.5% / −8.6% |

**How close it is.** The single levers at N ≤ 16 land within about 1–3 points of the measured change: batching at −12.2 vs −10.2, −3.2 vs −2.6 and −11.5 vs −8.6; one Molmo replica at −5.0 vs −5.1 and −3.8 vs −2.9. The VLA waits are predicted almost exactly, including the shift of queueing onto VLA when Molmo is relieved, for example 25.8 s predicted vs 25.0 s measured. The model always overpredicts the gain, and the gap grows when a second Molmo replica is added at high N. For X10 `two` at N=32 it is 6 points, and for two_batch it is 6–12 points.

**Why.** The replay holds per-call service times at their baseline values. In the real runs, two Molmo replicas sharing one GPU slow each other down. Per-call Molmo service rises from about 1.9 s to about 2.6 s at N=32 (+36%), and by about 11% at N=16. In two_batch, VLA service per episode also rises from 7.8 s to 10.2 s. The baseline contains no information about co-location interference, so a calibration that uses only the baseline cannot see it. This is the effect the model leaves out, not noise. Supplying it would need one extra parameter, the replica slowdown, taken from a co-location microbenchmark rather than from the arm.

**Does the combination beat the sum of the single levers?** In the table below, the "beats sum by" column is the combined lever's change minus the sum of the two single levers.
| | one_batch + two (sum) | two_batch | beats sum by |
|---|---|---|---|
| measured N=16 | −15.3 | −16.8 | 1.5 pt |
| measured N=32 | −11.0 | −15.0 | 4.0 pt |
| replay N=16 | −17.2 | −22.9 | 5.7 pt |
| replay N=32 | −18.2 | −26.6 | 8.4 pt |
| MVA (n_eff) N=16 / 32 | −15.1 / −14.9 | −17.0 / −17.9 | 1.8 / 3.0 pt |

Both models predict the sign correctly: the combination is superadditive, and the effect grows with N. The mechanism is that each lever alone moves the queue to the other GPU service, and the combination removes the queue at both. The replay overstates the size of the effect by about 2×, for the interference reason above. Steady-state MVA happens to get the size about right (1.8 and 3.0 against 1.5 and 4.0), but it does so with absolute queues that are wrong, so I would not cite its numbers.

## Caveats
- There are 3 runs per cell for X9 and X10, and 8 for G6. Run-to-run spread in wall time is several seconds, which is comparable to some of the gaps above. The X9 N=16 `two` measured result of −1.7% looks low compared with X10's −5.1% for the same arm.
- Z (simulation, client, startup and teardown) is held at the baseline value. The measured Z drifts by +0.5 to +4.5 s in two_batch, from CPU and GPU contention. That accounts for part of the residual.
- c(b) is taken from the A100 microbenchmark and normalized to its own b=1 point. Using the raw c(b) values would make batches about 15% more expensive than the baseline's unbatched calls.
