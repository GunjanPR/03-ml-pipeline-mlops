# XTRRAGE re-run, 2026-11-29: `/predict` latency before vs after the fast path

* **Date:** 2026-11-28 (local), for the 2026-11-29 re-run set
* **Hardware:** XTRRAGE desktop, AMD Ryzen 7 9800X3D (16 threads), 31 GB RAM, Windows 11 Home. CPU only.
* **Code:** commit `b031ceb` (main). scikit-learn 1.9.1, XGBoost 3.2.0, FastAPI 0.146.0, uvicorn 0.54.0, Python 3.11.
* **Model:** `models:/tabular-classifier@champion` = registry version 4, XGBoost, time split.
* **Command:** uvicorn on the host (1 worker, 127.0.0.1:8020), then
  `python scripts/bench_api.py --url http://127.0.0.1:8020 --requests 1000`
  (1,000 sequential single-record calls + 50 calls of 100 records from the test split, after a 50-call warm-up).

## How "before" was produced

There is no runtime switch for the fast path, so the server was started with
[`bench_xtrrage_2026-11-29/launch_toggles.py`](bench_xtrrage_2026-11-29/launch_toggles.py), which imports
`ml_pipeline.serve` unchanged and, for the "before" run, sets `FAST_PATH_MAX_ROWS = 0` so every
request goes through the sklearn pipeline. The `mlp_predict_path_total` counter confirmed the
path: sklearn run 1,100/1,100 calls on sklearn; fast-path run 1,050 fast (all single-record
calls + warm-up) and 50 sklearn (the 100-row batches, by design).

For the inference-log check, `sync` makes each request wait until its log line has been
written by the log thread (`queue.join()` after the write), emulating the old synchronous log.
The inference log went to a scratch file, not `logs/inference.jsonl`.

## Results (single record, 1,000 calls)

| Setup | p50 | p95 | Server-side handler (mean) | 100-row batch p50 | Batched rows/s |
|---|---|---|---|---|---|
| **Before:** sklearn path, async log | 12.32 ms | 14.92 ms | **11.87 ms** | 16.5 ms | 5,996 |
| **After:** fast path, async log | **1.30 ms** | **1.52 ms** | **0.49 ms** | 16.6 ms | 6,007 |
| sklearn path, sync log | 12.28 ms | 13.07 ms | 11.60 ms | 17.6 ms | 5,660 |
| fast path, sync log | 1.63 ms | 1.80 ms | 0.85 ms | 17.5 ms | 5,616 |

* Fast path: server-side time **11.87 → 0.49 ms (24×)**, end-to-end p50 12.32 → 1.30 ms, with the XGBoost champion.
* Async inference log, on the fast path: server time 0.85 → 0.49 ms (−0.36 ms), p50 1.63 → 1.30 ms.
  On the sklearn path the log cost is within noise (11.60 vs 11.87 ms).
* Batches of 100 rows use sklearn in both setups, so batch numbers do not change.

The original laptop figure (i5-13420H, logistic regression, ~21 ms → 0.70 ms) is a different
model on a different machine; this table is the same-machine before/after for the current champion.

Files: `reports/history/api_latency_xtrrage_2026-11-29_{sklearn,fastpath}.json` (async log),
`..._{sklearn,fastpath}_synclog.json`.
