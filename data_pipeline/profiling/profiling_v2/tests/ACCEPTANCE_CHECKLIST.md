# Profiling V2 — independent acceptance and review checklist

## Status and boundaries

This directory contains **SYNTHETIC TEST DATA ONLY**, not findings about Bronze.
The stdlib oracle is independent of the builder and is intentionally small/in-memory.
Its passing tests establish reference expectations, **not** that `profiling_v2.py` passes.
The parent must compare production-helper fixture outputs with these expectations before
approving any full profiling run. No cloud/API requests are required by these files.

Owned artifacts:
- `test_oracle.py`: synthetic fixtures and executable assertions.
- `oracle_reference.py`: independent, raw-string reference calculations.
- `ACCEPTANCE_CHECKLIST.md`: this review specification.

Run from this directory:

```bash
python -m unittest discover -s . -p test_oracle.py -v
```

## 1. Scope / read-only guarantees

- [ ] Input manifest contains exactly seven distinct monthly Bronze tables: 2019-10,
      2019-11, 2019-12, 2020-01, 2020-02, 2020-03, 2020-04. Resolve actual names
      explicitly; do not invent missing names or silently skip inaccessible tables.
- [ ] Reconcile exact per-table row counts with union total **411709736**, supplied
      as the expected dataset baseline, not represented as independently verified here.
      A mismatch must be visible, not normalized away.
- [ ] No source mutation, DELETE, UPDATE, MERGE, deduplication, filtering-out anomalies,
      Bronze reload, Silver creation, or behavioral/conversion/session-funnel analysis.
      Any output writes have a separate explicitly identified report target.
- [ ] Invalid and zero-valued rows remain in all relevant input totals.
- [ ] Full-data metrics are exact, not sampled or approximate distinct estimates.
      Samples may illustrate anomalies only and must be labeled/bounded/deterministic.
- [ ] Missing input/read failure produces explicit failure/incomplete status, never a zero.

## 2. Exact duplicates, per month AND union

- [ ] Identity uses exactly these nine raw string fields, in fixed order:
      `event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session`.
      Exclude source-month/report metadata from identity; retain month separately for provenance.
- [ ] NULL groups equal to NULL. NULL, empty string, whitespace, lettercase,
      `1` versus `1.00`, and distinct timestamp strings are NOT silently equated.
      Spark grouping over actual columns is suitable; naive delimiter concatenation,
      NULL-dropping concatenation, and unverified hash-only equality are not exact proofs.
- [ ] For group sizes n, report separately:
      `group_count = count(n > 1)`;
      `involved_rows = sum(n where n > 1)`;
      `surplus_rows = sum(n - 1 where n > 1)`;
      `unique_rows = count(all distinct full-row groups)`.
      Here unique_rows means distinct rows after hypothetical deduplication, NOT singleton rows.
      If builder uses another name, map it explicitly; never conflate those quantities.
- [ ] Reconcile `total_rows = unique_rows + surplus_rows` and
      `involved_rows = surplus_rows + group_count`;
      `singleton_rows = total_rows - involved_rows = unique_rows - group_count`.
- [ ] Canonical synthetic fixture: one group of 3, another of 2, one singleton;
      totals `(group_count,involved_rows,surplus_rows,unique_rows,singleton_rows,total_rows)`
      MUST be `(2,5,3,3,1,6)`. Its duplicate rows contain identical NULL category codes.
- [ ] A difference in ANY one of nine fields prevents exact duplication.
- [ ] Distinguish union duplicate metrics from cross-month duplicate groups.
      A group occurring twice in each of two months is ONE union duplicate group,
      not two; union surplus is three, not the sum of local surpluses (two).
- [ ] Cross-month shortcut is permitted ONLY after an exhaustive gate proves EVERY
      event_time is nonmissing, parseable, and in its own source month, and source
      months are distinct/disjoint. Never infer this from filename, sampled min/max,
      or an assumption that monthly data cannot overlap.
- [ ] Under the proven gate, each full-row group belongs to only one month because
      event_time is part of row identity. Summing local duplicate metrics is then valid;
      cross-month exact duplicate count is provably zero. Record the gate evidence/method.
- [ ] ANY failed/missing gate => actual full-nine-field UNION ALL group-by (NULL-safe)
      with source-month membership. Never use UNION DISTINCT or sum local metrics.
      Fixture: the SAME October row twice in October and once in November must return
      union `(group_count,involved_rows,surplus_rows,unique_rows) = (1,3,2,1)`
      and cross-month group count 1. Also exercise duplicated NULL/malformed timestamps.

## 3. Functional relationships, per month AND all months combined

- [ ] Independently test `product_id -> brand`, `product_id -> category_id`,
      `product_id -> category_code`, and `user_session -> user_id`.
- [ ] Report keys having MORE THAN ONE distinct KNOWN raw target, plus evidence values,
      conflicting-key counts and clearly defined involved-row counts.
- [ ] NULL/empty/whitespace-only keys are excluded and counted. Missing targets are
      excluded from the known-target set and counted, NOT converted to a competing sentinel.
      `A,NULL,'',' '` under one key is NOT a known-value conflict.
- [ ] Missingness can use trim ONLY for eligibility. Known values `A`, `a`, ` A `
      remain distinct raw targets; optional normalized outputs are separately labeled.
- [ ] Reference denominator convention is disjoint: missing_key_rows includes all rows
      with missing keys; missing_target_rows includes only present-key/missing-target rows;
      eligible_rows includes both-present rows. Their sum is total rows. If reporting
      column-wise missing counts too, label overlapping totals separately.
- [ ] Reference conflict_involved_rows counts eligible rows for conflicting keys (including
      repeated known values); missing-target rows are not included. Label any alternate metric.
- [ ] Globally aggregate raw known key-target pairs, not only locally conflicting keys.
      Synthetic product brand A in October, B in November: BOTH monthly conflict counts 0,
      global conflict count 1. Same requirement for session s1 -> u1 / u2 across months.
- [ ] Cross-month differences may be legitimate catalog evolution/session reuse; describe
      observed inconsistency/drift, not an automatic business-rule violation or deletion rule.

## 4. Price parsing and anomaly categories

- [ ] Inspect raw strings without replacing the stored values. Separately count missing,
      invalid numeric syntax, explicit NaN, explicit positive/negative infinity,
      finite negative, finite zero (including negative zero), finite positive.
- [ ] Double parsing must check NaN and infinity AFTER conversion, not only parse success.
      Finite decimal `1e9999` overflows double: report double_overflow, not a positive finite double.
- [ ] Explicitly document numeric grammar and whitespace/scientific-notation policies.
      Oracle accepts decimal/scientific notation after trim; rejects `1,200`, `1_000`, `abc`.
      `NaN` is not just another parse-failure NULL; `inf` is not a valid finite price.
- [ ] Decimal implementation states precision/scale and exposes cast overflow/rounding.
      Spark bounded DECIMAL is not Python arbitrary-precision Decimal. Report representability
      separately from invalid lexical syntax; never round a tiny negative to zero unnoticed.
      `1e-9999` can underflow double to zero but is decimal-positive: preserve raw/exact
      classification and label floating underflow if using double. The oracle uses Decimal
      for sign, double solely for finiteness/overflow; it is NOT a Spark DECIMAL emulator.
- [ ] Zero price is an observation, NOT automatically invalid; no price-based deletion.
      Publish denominators and category precedence; supplementary flags may overlap only if labeled.

## 5. Timestamp parsing and source-month validity

- [ ] Separate missing, malformed/impossible dates, recognizable noncanonical formats,
      valid in-month, valid outside-source-month; report exact counts for every table.
- [ ] Explicit timezone and parser policy (including Spark ANSI/cast behavior) avoids
      environment-dependent failures. Canonical fixture format: `yyyy-MM-dd HH:mm:ss UTC`.
- [ ] Exercise last second of October and first second of November, invalid February 30,
      NULL, empty, whitespace, garbage, and ISO `2019-10-01T00:00:00Z`.
      Oracle marks ISO as format_drift; builder may parse it, but must still expose format drift.
- [ ] Month bounds are start-inclusive, next-month-exclusive in the declared timezone;
      February 2020/leap day and December-to-January transition are correct.
- [ ] Do not silently use permissive parsing to conceal semantic/format drift.
      Recognizable alternative-format rows need a separately documented month-membership check.
      Oracle conservatively rejects them for its optimization gate.

## 6. Physical schema, raw header, and semantic drift are independent

- [ ] Compare exact column names/order/count and all-string physical types for each table.
      Detect missing/extra/duplicate columns, changed case and changed types.
- [ ] Verify original raw CSV headers for all seven source files, using CSV-aware parsing.
      Physical all-string tables cannot prove original header order or ingestion alignment.
      Record file/header evidence. If raw access is unavailable, report NOT VERIFIED, not PASS.
- [ ] Bronze loading already maps empty CSV fields to NULL: no source-load changes.
      Raw blank-string oracle fixtures intentionally guard edge behavior; they are not claims
      that original empty fields survive as empty strings in Bronze.
- [ ] Compare per-month semantic signatures even when physical schemas match: event_type
      vocabulary and new/missing values; timestamp formats/parse rates; ID lexical formats
      (without integer overflow or casting away leading zeros); price parse/finiteness patterns;
      category-code/brand missingness and known-value vocabularies/relationship stability.
- [ ] Distinguish vocabulary novelty/disappearance and format shifts from proof of corruption.
      New products/categories alone are not schema violations. Show raw evidence and denominators.
- [ ] Synthetic all-string schema with `view -> VIEW`, digits `123 -> sku-A`, and canonical
      UTC -> ISO timestamp must show semantic drift rather than declare everything identical.

## 7. Parent integration / approval gate

- [ ] Review actual builder code, not this oracle, for the above properties.
- [ ] Builder fixture mode calls the SAME production SQL/helper functions used for real tables;
      a parallel toy implementation returning canned expectations is not acceptance evidence.
- [ ] Parent executes builder fixture in Databricks after review, compares actual metric values
      and source/month provenance with these synthetic expectations, and retains output evidence.
      These local stdlib tests neither import Spark nor certify cloud SQL semantics.
- [ ] Extend builder fixture for null/malformed cross-month duplicates, multiple source months,
      leap/month boundaries, bounded decimal cast failures and raw-header verification failures.
- [ ] Verify output completeness includes all seven months and global scope, explicit statuses,
      report version/method, null/missing denominators and bounded evidence; do not collect
      hundreds of millions of rows or unbounded key/value lists onto the driver.
- [ ] Only parent approves/runs full profiling AFTER fixture acceptance. No full run or cloud
      acceptance is implied by saving these files or passing the local oracle suite.

## Local verification record

- RED: `python -m unittest test_oracle.SyntheticOracleTests.test_disjoint_duplicate_counts_nulls_equal -v`
  returned exit 1, with the intended assertion failure against the empty duplicate stub.
- GREEN: `python -m unittest discover -s . -p test_oracle.py -v`
  returned exit 0: **Ran 15 tests ... OK**.
- No builder code inspected/modified; no cloud/API calls, dependencies or global installs.
