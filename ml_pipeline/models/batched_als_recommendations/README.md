# Isolated ALS batched exact Top-K benchmark

**Status: completed bounded benchmark independently accepted, 148/148 checks.** All 18 artifacts downloaded and hashed; all 11 saved NumPy rankings equal Spark ordered Top20 IDs. See `../runs/als_batched_topk_001/report.md` and `final_verification/` for actual timings, corrected projections and limitations. No full-population scoring, quality evaluation or production replacement.

## Files and scope
- `exact_topk.py`: NumPy-only exhaustive float32 factor tiles, deterministic score-descending/product-ID-ascending partial selection and running merge, final K sort. Preserves original INT64 IDs; validates shapes, IDs, finite factors/scores, complete catalog.
- `test_exact_topk.py`: randomized full-sort reference; ties across chunks; shuffled large IDs; tiny chunks, K larger than catalog, negative/zero vectors, empty inputs; duplicate/missing IDs, ranks and nonfinite errors; independent accumulation tolerance.
- `benchmark_body.py`: one-model Spark-vs-NumPy gate and bounded 5/100/500/1000 workloads.
- `build_notebook.py`: builds `als_batched_topk_001.py` by embedding the exact tested numeric module (hash captured), and unchanged frozen-recipe strength/ranking helpers from prior pilot. No dependency installation/import-path workaround on serverless.
- `test_deployment.py`: embedded source equality, single fit, absent blocked APIs, strict rank equality independent from score tolerance.
- `../runs/als_batched_topk_001/`: immutable failures and final test logs, launcher, source/deployment/run/artifact receipts.

## Acceptance and timing
A single new fit is necessary because prior ALS models were ephemeral. Exactly one fit uses the approved recipe and explicit replay of prior actual seed, not tuning. Factors are collected once. Every sample uses the same model object and same arrays; nested lowest-ID samples are deterministic but unrepresentative. All 175403 fitted items remain eligible, including seen products; no negative sampling or pruning.

Before advancing, require identical ordered Top20 IDs and score tolerance `rtol=1e-5, atol=1e-6`. Tolerance never excuses rank disagreement. A failure stops all larger stages and records exact ID/order, overlap, margins, ULPs and same-pair diagnostic scores. No score rounding, silent tie relabeling or unproven top40 correction. Spark full-catalog baseline collects only Top20 plus candidate/finite counts. An extra Top21 action is diagnostic only on mismatch, outside timing.

Benchmark batches: 128/16384 initial, 64/8192, 256/16384, 128/32768; three NumPy repeats for non-5 samples. Tune on 100/500, best two on 1000. Spark baseline uses one timed complete-catalog action at each size. Separate preparation, fit, factor collection, matrix construction, tiny BLAS warmup, matmul, partial selection/merge, final sort/output and end-to-end timing. Driver RSS is **sampled**, requested 20ms interval and actual largest gap reported; unavailable API falls back to actual array nbytes, never a claimed peak. Explicit scratch estimates exclude Python/BLAS/Arrow/JVM and are not whole-system RAM. Initial float32 score tile is 8 MiB; a hypothetical full int64 index tile would add 16 MiB. This implementation instead partitions scores and tie IDs one row at a time, instrumenting explicit selection-array bytes.

No physical serverless CPU/RAM or DBU/dollar claim. Complexity stays O(users*items*rank); this avoids Spark candidate rows, not arithmetic. Project 29945 users only after measured 100/500/1000 data, report slope/replicate ranges plus fixed factor/fit overhead and instability. Never execute the full population; at most 598900 output rows is a calculated bound, not generated output.

## Execute / monitor
From project root, `python models/runs/als_batched_topk_001/run_remote.py submit` creates one unscheduled environment4 serverless run, zero retries, 1800-second cap. Submission intent prevents blind resubmission.

`python models/runs/als_batched_topk_001/run_remote.py start` waits at most 420 seconds for actual task RUNNING, saves `execution_started.json`, then returns immediately. RUNNING does not mean the full fit or compatibility has passed. Parent owns subsequent monitoring.

`python models/runs/als_batched_topk_001/run_remote.py poll` monitors only the existing run for a bounded 420 seconds, reads optional workspace progress, and saves final output. Notebook scheduler SUCCESS can contain structured `status=blocked`; inspect result. `artifacts` downloads exact owned JSONs and hashes them. Workspace filesystem/API export support is probed; if unsupported, per-stage visibility is unavailable and compact final-output fallback is used. Never change permissions to fix support.

Production notebooks and Gold tables were not edited. Finalization compared fresh source history and deployed source, downloaded every owned artifact, independently compared all saved rankings/scores, and appended benchmark-only registry/report evidence while preserving historical entries and active ID. Original completed run and deployed benchmark source are frozen; its mixed-config NumPy projection is explicitly superseded by corrected_projection.json. Workspace FILE export uses proven AUTO, not unsupported RAW. Do not submit again.
