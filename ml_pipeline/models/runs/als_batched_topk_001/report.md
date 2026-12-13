# Completed same-model NumPy exact Top-K benchmark — independently accepted

## Executive conclusion
PASS: 148/148 saved-evidence checks, eight local numeric/deployment tests and two downloader regressions. All 18 owned workspace JSON artifacts downloaded; listing sizes and downloaded SHA-256 verified, including every reported output hash. Independent comparison of 11 saved configuration outputs found exact ordered Top20 IDs and score tolerance compliance across 4,405 customer lists / 88,100 ranked scores (nested samples and repeated configurations, NOT distinct customers). No new fit, remote scoring, benchmark or quality evaluation was run during finalization.

Provisional batch **128 users / 32768 items**: median NumPy core scoring 3.806764916 s versus Spark full-catalog transform/rank/collect 113.482340964 s for 1000 users. Strong candidate for repeated ALS experiments, not a production replacement yet. A 29,945-user scoring estimate is approximately two minutes; plan 2–3 minutes for scoring, with initialization and fit separately budgeted. Full-population scoring and quality metrics remain unmeasured.

## 1. Working portable implementation and exactness review
`models/batched_als_recommendations/exact_topk.py` is the portable NumPy-only module. `batched_topk(user_matrix, item_matrix, item_ids, k=20, user_batch=128, item_batch=16384)` returns item-ID and float32-score arrays plus instrumentation; override `item_batch=32768` for the provisional chosen configuration. Supply the existing model's float32 matrices, original unique INT64 item IDs in matching factor-row order, and query users in the desired output order. `factor_matrix(rows, rank, expected_ids)` sorts original IDs without recoding them and rejects missing/extra/duplicate IDs, incorrect rank and nonfinite factors. No new model class, library install or data mapping is required.

Every item chunk is scored, reduced to its exact best K, merged into running best K, then only the final K are sorted. `_select` uses the kth-score threshold; strictly larger scores always survive and exact-score boundary ties use smallest original product IDs via partial selection. Near floats are not silently treated as ties. For disjoint chunks an item outside a chunk's best K cannot enter the global best K under the same total order. Handles chunks smaller than K, catalog smaller than K, empty inputs, negative/zero scores and shuffled large IDs. Overflow/nonfinite computed scores fail loudly rather than dropping candidates. Final order is score descending, product ID ascending. Full-sort randomized and tie fixtures independently reran locally; universal Spark/BLAS floating-point equivalence is NOT claimed.

## 2. Actual completed run, source and unchanged policy
Run 554341031982567; task 1018245058002363; fresh parent/task state SUCCESS and untruncated output exactly equals preserved `result.json`. Workspace `/Users/<your-user>/customer_behavior_models/als_batched_topk_001`; artifacts at the same path plus `_artifacts`. Spark 4.2.0, NumPy 2.1.3, Python 3.12.3; visible OpenBLAS pools reported four threads each, not a physical cluster CPU count. Serverless CPU/RAM were unavailable; no instance, hardware-size or monetary estimate is asserted.

Exactly one already-completed full fit: 25.970455019 s, same model `ALS_ef5ca7646e8b` and same collected factors for all stages. Approved source `customer_behavior_data.gold.events_jan_mar_recurring_buyers VERSION AS OF 1`; training boundary 2020-03-08 09:02:43 UTC, holdout end 2020-04-01 UTC. 6,187,944 training events; 2,290,624 training customer–product pairs; 39,898 user factors and 175,403 item factors at rank10. Weights 1/7/10; daily retention 0.5/0.5/2^(-1/7); weighted decayed sum then square root. Requested original seed remains unset in the original recipe; this isolated benchmark explicitly replays the prior actual runtime seed -7777456287253977377, not a tuned seed. Full fitted catalog including seen items stays eligible; no sampling, pruning or approximate neighbor search.

Nested samples 5/100/500/1000 are lowest IDs among known holdout purchasers with fitted-item targets: 29,945 known purchasers, 29,715 with fitted-item targets. These are deliberately deterministic, unrepresentative, and not a quality evaluation. The 29,945-user projection includes the 230 known purchasers without fitted-item targets for scoring; relevance-denominator policy still needs full evaluation.

## 3. Actual benchmark comparison — every configuration
All times below are actual saved seconds; NumPy repeats = three except the five-user compatibility gate (one). Spark has one timed baseline per size. Speedup compares NumPy core to Spark end-to-end candidate transform/rank/collect, NOT fit+initialization+evaluation speedup.

| Users | Batch users/items | Repeats | NumPy median s | Range s | Spark s | Core speedup |
|---:|---|---:|---:|---:|---:|---:|
| 5 | 128/16384 | 1 | 0.032609537 | 0.032610–0.032610 | 4.478753271 | 137.34× |
| 100 | 128/16384 | 3 | 0.567661228 | 0.460560–0.595268 | 15.313578284 | 26.98× |
| 100 | 64/8192 | 3 | 0.760264624 | 0.609305–0.901433 | 15.313578284 | 20.14× |
| 100 | 256/16384 | 3 | 0.428177892 | 0.381122–0.572852 | 15.313578284 | 35.76× |
| 100 | 128/32768 | 3 | 0.402218465 | 0.325692–0.446615 | 15.313578284 | 38.07× |
| 500 | 128/16384 | 3 | 2.457243918 | 2.230827–2.500794 | 57.268936480 | 23.31× |
| 500 | 64/8192 | 3 | 3.950337323 | 3.561551–4.282413 | 57.268936480 | 14.50× |
| 500 | 256/16384 | 3 | 2.026427487 | 1.894027–2.241242 | 57.268936480 | 28.26× |
| 500 | 128/32768 | 3 | 1.931272939 | 1.790981–2.305904 | 57.268936480 | 29.65× |
| 1000 | 128/32768 | 3 | 3.806764916 | 3.768060–3.929992 | 113.482340964 | 29.81× |
| 1000 | 256/16384 | 3 | 3.914729799 | 3.837810–4.224450 | 113.482340964 | 28.99× |

At 1000, 256/16384 is nearly as fast (median 3.914729799 s); small n does not establish statistical optimality. Selection/merge, not merely matrix multiplication, dominates the chosen path.

## 4. Timing decomposition and one-time overhead
The row below uses the actual repeat whose core total is the median, so component totals are additive within that repeat (not medians of disjoint runs). Full call includes validation/instrumentation. Other core covers finite checks, accounting and uninstrumented loop overhead.

| Users | Batch | Core total | Matmul | Selection/merge | Final sort/output | Other core | Full call |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | 128/16384 | 0.032609537 | 0.023086247 | 0.009049066 | 0.000055175 | 0.000419049 | 0.039240829 |
| 100 | 128/32768 | 0.402218465 | 0.045275090 | 0.352704487 | 0.000455651 | 0.003783237 | 0.429633339 |
| 500 | 128/32768 | 1.931272939 | 0.218318822 | 1.636358979 | 0.002039902 | 0.074555236 | 1.942500092 |
| 1000 | 128/32768 | 3.806764916 | 0.652449985 | 3.104152324 | 0.003954513 | 0.046208094 | 3.816588327 |

One-time factor collect 4.760173170 s; matrix construction 1.268399151 s; initialization sum 6.028572321 s; tiny BLAS warmup 0.000260597 s. Full notebook wall 339.376776272 s includes all baselines/configurations, validations, output and preparation and is NOT single-deployment runtime. Fit 25.970455019 s is wall time, not solver CPU time. `final_verification/timeline.csv` preserves all measured notebook phase spans; `benchmark_replicates.csv` preserves every repeat/component/RSS, and `benchmark_summary.csv` contains all median/range/speedup rows. Artifact JSON export/write time and eventual distributed output writing are not isolated deployment benchmarks.

## 5. Independently compared saved rankings and numerical limits
For every saved NumPy output, independently checked matching user keys, 20 unique item IDs, finite scores, score-descending/product-ID-ascending order and exact Spark item IDs at every rank. All 11 first-repeat outputs matched, maximum saved same-pair absolute error 1.1920928955078125e-07, within rtol=1e-5 / atol=1e-6. All 31 executed repeats report exact ordered-ID matches and no tolerance violations; only repeat zero was separately persisted per configuration, so later repeats were verified from structured executed gates, not independent arrays. Top20 union and 85 sampled non-top pairs were checked remotely, NOT numerical error for every candidate. Exhaustive full-catalog Spark ranking and complete finite-candidate counts were the benchmark reference; no full all-candidate prediction matrix was exported. Original Spark tie fixture passed. Tested equality does not guarantee equality for every future model, BLAS backend or boundary gap; repeat the strict same-model gate for future deployments.

## 6. Memory — bounded arrays, sampled driver RSS only
Raw factor arrays 8,612,040 bytes plus ID arrays 1,722,408 bytes are lower bounds, not total runtime memory. Chosen 128/32768 score tile is 16 MiB; initial 128/16384 tile is 8 MiB. Rowwise float32 partition and INT64/intp tie/index arrays, live best-K buffers, output arrays and finite-check masks also exist. No full user-by-item score matrix or full int64 tile index matrix is held. Chosen conservative explicit scratch estimate 22,405,120 bytes excludes Python, BLAS, Arrow and JVM copies; instrumentation arrays are not total memory.

Maximum sampled scoring-call Python-driver RSS 424.36718750 MiB; factor-extraction sampled RSS 568.10156250 MiB (larger temporary collection overhead). Requested interval 20ms, largest observed scoring gap 0.095823149 s; extraction gap 1.301612617 s. These are sampled peaks, NOT instantaneous peaks or whole-cluster RAM. No memory saving percentage against Spark was measured.

## 7. Corrected full-population estimate — configurations never mixed
Preserved raw `result.json` contains an invalid NumPy extrapolation: it mixes configurations, creates a negative adjacent slope, then clips the prediction to zero, yielding 0–295.5465 s. That is NOT a defensible runtime interval. It is explicitly superseded by `final_verification/corrected_projection.json`; no historical raw receipt or deployed benchmark source was rewritten.

Fit affine overhead+slope to medians separately for each configuration; retain even negative fitted intercepts as noisy diagnostics, never clip to zero. Configurations without a 1000-user stage use only their 100/500 observations:

| Batch | Largest measured sample | Affine median fit prediction s | Largest-sample replicate throughput predictions s |
|---|---:|---:|---|
| 64/8192 | 500 | 238.780 | 213.301, 256.474, 236.586 |
| 128/16384 | 500 | 141.554 | 147.164, 133.604, 149.773 |
| 128/32768 | 1000 | 113.268 | 117.684, 112.835, 113.994 |
| 256/16384 | 1000 | 115.945 | 117.227, 114.923, 126.501 |

For 128/32768, median affine fit: intercept 0.029939174 s + 0.003781524249 s/user → 113.268 s. Adjacent median fits predict 114.489, 112.379 s. Throughput projection from the three actual 1000-user repeats: 112.835–117.684 s, descriptive sensitivity not a statistical confidence interval. Conservative planning allowance: 120–180 s scoring; with factor initialization 126.029–186.029 s; with one similar fit additionally 151.999–211.999 s. Excludes preparation, scheduler, evaluator/popularity baseline, cold-start handling and output-system writes.

Comparable larger-sample Spark adjacent affine projection: 52.43–56.13 minutes, still not a measured population run. Naively multiplying this run's five-user Spark time gives 7.45 hours: the large disagreement illustrates fixed/distributed overhead and why a five-user estimate is unreliable. All projections are conditional on current rank, catalog, arrays and runtime. O(users×items×rank) arithmetic remains; 5,252,442,835 full-population dot products and at most 598,900 output rows were NOT executed/generated.

## 8. Acceptance, provenance, recommendation and remaining work
Fresh deployed source equals the locally tested generated notebook; embedded numeric module SHA-256 `1aa393b9f353f96f8f235048f4b63a4bf96daac54089bbdfb22d093d4653a736`; generated notebook SHA-256 `519fc3a07c737ec2e621d275e5f26e265703fdd185d53e719945baf753817608`; canonical frozen configuration SHA-256 `5aaf768897967cac5fe4bd0a390ff67cf2523819c34f5f87ba5ab806f10f08b1`; untouched raw result SHA-256 `cdb50a158ce5e5dda60c8f7d53b572e362de879540ab4b05772ecc5e5c42ec42`. See acceptance_checks.json for actual individual assertions, ranking_comparisons.json, both CSVs, corrected_projection.json, all 18 artifact download hashes, and fresh run/output/source reads. Full source-history metadata before/after is exactly equal (versions 1,0); final query `DESCRIBE HISTORY customer_behavior_data.gold.events_jan_mar_recurring_buyers`, statement `01f1ed50-7db7-178b-a013-bcb1195182f0`. No table/data writes or production notebook changes were performed during finalization. A before/after local hash inventory protects the explicitly listed production/code/result files during this finalization, not an invented baseline for every project file or a continuous remote guarantee.

Downloader defect was isolated to workspace FILE export `format=RAW`; successful read-only `format=AUTO` probe established the fix before batch download. Minimal two-occurrence RAW→AUTO patch only, backup under `backups/models/runs/als_batched_topk_001/run_remote.py.bak-before-artifact-auto`; RED failure and GREEN regressions retained. Shared helper's RUN is explicitly bound to this run (regression checked), so future API errors stay here; the historical error receipt copied from the older run remains historical, not evidence of benchmark failure. No permissions, DBFS/private scope, model store or deployment changed.

Recommendation: use this exact module as a promising scoring candidate for repeated ALS tuning, provisionally 128/32768, collecting each new model's factors once and keeping strict rank/tolerance gates. Do not silently modify the original blocked notebook or replace production. Next separately approved step is full-population validation/evaluation (including a training-only popularity baseline and the agreed Recall/NDCG/Precision/Hit-rate denominators), measured full-pipeline time and output integration. Model quality, full-population parity, runtime upper bound, DBU/dollar cost and a best recipe remain UNKNOWN. Quality metrics stay NULL. Original registry active ID and all historical experiment entries remain unchanged; new entry is benchmark-only, independently accepted, not quality-validated.
