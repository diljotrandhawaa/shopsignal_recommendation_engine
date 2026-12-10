# Databricks notebook source
"""Profiling V2: exact, read-only Bronze quality audit (not cleaning).
Only new, unique run artifacts are written. No behavioral/conversion analysis.
NULL/Unicode-blank is missing; raw known values are NEVER normalized for equality.
All counts exact except explicitly labeled price percentile estimates.
"""
import csv
import json
import uuid
from datetime import datetime, timezone
from functools import reduce
from pyspark.sql import functions as F
from pyspark.sql.window import Window

COLUMNS = ['event_time', 'event_type', 'product_id', 'category_id', 'category_code', 'brand', 'price', 'user_id', 'user_session']
MONTHS = ['2019_oct', '2019_nov', '2019_dec', '2020_jan', '2020_feb', '2020_mar', '2020_apr']
BOUNDS = ['2019-10-01', '2019-11-01', '2019-12-01', '2020-01-01', '2020-02-01', '2020-03-01', '2020-04-01', '2020-05-01']
SOURCE_NAMES = ['2019-Oct', '2019-Nov', '2019-Dec', '2020-Jan', '2020-Feb', '2020-Mar', '2020-Apr']
# Copied verbatim from local bronze_load_receipt.json; actual snapshot counts are mandatory.
EXPECTED_ROWS = [42448764, 67501979, 67542878, 55967041, 55318565, 56341241, 66589268]
EXPECTED_TOTAL = 411709736
RELATIONS = [('product_id', 'brand'), ('product_id', 'category_id'), ('product_id', 'category_code'), ('user_session', 'user_id')]
SAMPLE_LIMIT = 20
BASE = '/Volumes/customer_behavior_data/default/customer_behavior_data/profiling_v2'
RAW_SCHEMA = ', '.join(c + ' STRING' for c in COLUMNS)


def missing(c):
    return c.isNull() | (F.regexp_replace(c, r'[\s\p{Z}]+', '') == '')


def count_if(condition, name):
    return F.coalesce(F.sum(F.when(condition, 1).otherwise(0)), F.lit(0)).cast('long').alias(name)


def rate(n, total):
    return None if total == 0 else 100.0 * n / total


def bounded(df, limit=SAMPLE_LIMIT):
    return [r.asDict(recursive=True) for r in df.limit(limit).collect()]


def duplicate_groups(df):
    # Spark GROUP BY groups NULLs together, unlike a normal equality join.
    return df.groupBy(*COLUMNS).agg(F.count(F.lit(1)).alias('copies')).where(F.col('copies') > 1)


def duplicate_metrics(n, groups, repeated_rows, surplus):
    assert 0 <= surplus <= repeated_rows <= n
    assert repeated_rows - groups == surplus
    return {'row_count': n, 'duplicate_groups': groups, 'rows_in_repeated_groups': repeated_rows,
            'surplus_copies': surplus, 'distinct_rows': n - surplus,
            'rows_in_repeated_groups_rate_pct': rate(repeated_rows, n),
            'surplus_rate_pct': rate(surplus, n), 'duplicate_group_rate_pct_of_distinct': rate(groups, n - surplus)}


def summarize_duplicates(groups, n):
    r = groups.agg(F.count('*').alias('groups'),
                   F.coalesce(F.sum('copies'), F.lit(0)).alias('rows'),
                   F.coalesce(F.sum(F.col('copies') - 1), F.lit(0)).alias('surplus')).first()
    return {**duplicate_metrics(n, r['groups'], r['rows'], r['surplus']),
            'examples': bounded(groups.orderBy(F.desc('copies'), *[F.col(c).asc_nulls_first() for c in COLUMNS]))}


def cross_month_groups(union):
    monthly = union.groupBy(*COLUMNS, 'source_month').agg(F.count('*').alias('monthly_copies'))
    return monthly.groupBy(*COLUMNS).agg(
        F.sum('monthly_copies').alias('copies'), F.count('*').alias('source_month_count'),
        F.sum(F.when(F.col('monthly_copies') > 1, 1).otherwise(0)).alias('local_repeated_groups'),
        F.sum(F.when(F.col('monthly_copies') > 1, F.col('monthly_copies')).otherwise(0)).alias('local_repeated_rows')
    ).where(F.col('source_month_count') > 1)


def summarize_cross_month(grouped):
    r = grouped.agg(F.count('*').alias('groups'), F.coalesce(F.sum('copies'), F.lit(0)).alias('rows'),
        F.coalesce(F.sum(F.col('source_month_count') - 1), F.lit(0)).alias('additional'),
        F.coalesce(F.sum('local_repeated_groups'), F.lit(0)).alias('local_groups'),
        F.coalesce(F.sum('local_repeated_rows'), F.lit(0)).alias('local_rows'),
        F.coalesce(F.sum(F.col('copies') - 1), F.lit(0)).alias('full_surplus')).first()
    return {'method': 'exact_union_all_nine_raw_columns_grouping', 'cross_month_duplicate_groups': r['groups'],
            'rows_in_cross_month_groups': r['rows'], 'additional_cross_month_surplus': r['additional'],
            'within_month_repeated_groups_in_cross_month_groups': r['local_groups'],
            'within_month_repeated_rows_in_cross_month_groups': r['local_rows'],
            'full_surplus_in_cross_month_groups': r['full_surplus'],
            'additional_surplus_definition': 'Sum(source_month_count - 1); within-month surplus already counted separately. Full surplus in these groups is sum(copies - 1), not additive to within-month surplus.',
            'examples': bounded(grouped.orderBy(F.desc('copies'), *[F.col(c).asc_nulls_first() for c in COLUMNS]))}


def global_duplicate_metrics(monthly_metrics, cross):
    n = sum(r['row_count'] for r in monthly_metrics)
    surplus = sum(r['surplus_copies'] for r in monthly_metrics) + cross['additional_cross_month_surplus']
    groups = (sum(r['duplicate_groups'] for r in monthly_metrics)
              - cross.get('within_month_repeated_groups_in_cross_month_groups', 0)
              + cross['cross_month_duplicate_groups'])
    involved = (sum(r['rows_in_repeated_groups'] for r in monthly_metrics)
                - cross.get('within_month_repeated_rows_in_cross_month_groups', 0)
                + cross['rows_in_cross_month_groups'])
    return duplicate_metrics(n, groups, involved, surplus)


def mapping_pairs(df, key, target):
    # Compact exact observed raw pairs plus frequency, including missing-target evidence.
    return df.select(F.col(key).alias('key'), F.col(target).alias('target')).groupBy('key', 'target').agg(F.count('*').alias('events'))


def compact_pairs(pairs):
    return pairs.groupBy('key', 'target').agg(F.sum('events').alias('events'))


def relationship_frames(pairs):
    valid = pairs.where(~missing(F.col('key')))
    stats = valid.groupBy('key').agg(
        F.countDistinct(F.when(~missing(F.col('target')), F.col('target'))).alias('known_target_count'),
        F.sum(F.when(missing(F.col('target')), F.col('events')).otherwise(0)).alias('missing_target_rows'),
        F.sum('events').alias('event_rows'))
    return stats, stats.where(F.col('known_target_count') > 1), stats.where((F.col('known_target_count') >= 1) & (F.col('missing_target_rows') > 0))


def relationship_summary(pairs, conflicts=None, mixed=None):
    stats, calculated_conflicts, calculated_mixed = relationship_frames(pairs)
    conflicts = calculated_conflicts if conflicts is None else conflicts
    mixed = calculated_mixed if mixed is None else mixed
    counts = pairs.agg(F.coalesce(F.sum('events'), F.lit(0)).alias('rows'),
        F.coalesce(F.sum(F.when(missing(F.col('key')), F.col('events')).otherwise(0)), F.lit(0)).alias('missing_key_rows'),
        F.coalesce(F.sum(F.when(missing(F.col('target')), F.col('events')).otherwise(0)), F.lit(0)).alias('missing_target_rows'),
        F.coalesce(F.sum(F.when(~missing(F.col('key')) & missing(F.col('target')), F.col('events')).otherwise(0)), F.lit(0)).alias('missing_target_rows_valid_key')).first().asDict()
    for label, frame in [('conflicting', conflicts), ('missing_to_known', mixed)]:
        r = frame.agg(F.count('*').alias('keys'), F.coalesce(F.sum('event_rows'), F.lit(0)).alias('affected_event_rows'),
                      F.coalesce(F.sum(F.col('event_rows') - F.col('missing_target_rows')), F.lit(0)).alias('known_target_event_rows')).first().asDict()
        counts[label] = {**r, 'examples': bounded(frame.orderBy(F.desc('event_rows'), 'key'))}
    counts['eligible_rows'] = counts['rows'] - counts['missing_key_rows'] - counts['missing_target_rows_valid_key']
    counts['denominator_definitions'] = 'missing_key_rows + missing_target_rows_valid_key + eligible_rows = rows. missing_target_rows is column-wide and can overlap missing_key_rows. affected_event_rows includes all events for the flagged keys, including missing targets; known_target_event_rows excludes missing targets.'
    counts['observed_keys_nonmissing'] = stats.count()
    # At most 20 keys x 5 targets, never collect_set (which could be enormous).
    sample_keys = conflicts.orderBy(F.desc('event_rows'), 'key').limit(SAMPLE_LIMIT).select('key')
    sample = pairs.join(sample_keys, 'key', 'inner').where(~missing(F.col('target')))
    w = Window.partitionBy('key').orderBy(F.desc('events'), F.col('target'))
    sample = sample.withColumn('sample_rank', F.row_number().over(w)).where(F.col('sample_rank') <= 5)
    counts['conflict_target_samples'] = bounded(sample.orderBy('key', 'sample_rank'), SAMPLE_LIMIT * 5)
    counts['interpretation'] = 'Observed mappings only; conflicts can be historical changes, not proof of incorrect data. Missing targets are not competing known values.'
    return counts


def derive(df):
    # UTC suffix and ISO forms accepted in derived timestamp only. Format anomalies reported separately.
    ts = F.coalesce(
        F.try_to_timestamp(F.regexp_replace(F.col('event_time'), ' UTC$', ''), F.lit('yyyy-MM-dd HH:mm:ss')),
        F.expr('try_cast(event_time AS TIMESTAMP)'))
    return df.withColumn('_price', F.expr('try_cast(price AS DOUBLE)')).withColumn('_ts', ts)


def finite_price():
    return F.col('_price').isNotNull() & ~F.isnan('_price') & (F.abs(F.col('_price')) != F.lit(float('inf')))


def quality_summary(df, start, end, captured_utc):
    d = derive(df)
    p, t = F.col('_price'), F.col('_ts')
    finite = finite_price()
    canonical = F.col('event_time').rlike(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC$')
    metrics = [F.count('*').alias('row_count')]
    for c in COLUMNS:
        v = F.col(c)
        metrics += [count_if(v.isNull(), c + '_null'), count_if(v == '', c + '_empty'),
                    count_if(v.isNotNull() & (v != '') & missing(v), c + '_whitespace'),
                    count_if(missing(v), c + '_missing')]
    metrics += [count_if(~missing(F.col('price')) & p.isNull(), 'price_invalid_nonmissing'),
        count_if(p.isNotNull() & ~finite, 'price_nonfinite'), count_if(finite, 'price_parse_finite_rows'),
        count_if(F.col('price').rlike(r'[eE]'), 'price_scientific_notation_lexical_rows'),
        count_if(finite & (p == 0) & F.split(F.col('price'), '[eE]').getItem(0).rlike('[1-9]'), 'price_zero_with_nonzero_mantissa_possible_underflow'),
        count_if(finite & (p == 0), 'price_zero'), count_if(finite & (p < 0), 'price_negative'),
        F.min(F.when(finite, p)).alias('price_min'), F.max(F.when(finite, p)).alias('price_max'),
        F.percentile_approx(F.when(finite, p), [0.01, 0.25, 0.5, 0.75, 0.99], 10000).alias('price_percentiles_approx'),
        count_if(t.isNotNull(), 'timestamp_parse_rows'),
        count_if(~missing(F.col('event_time')) & t.isNull(), 'timestamp_invalid_nonmissing'),
        count_if(~missing(F.col('event_time')) & ~canonical, 'timestamp_format_anomaly_nonmissing'),
        count_if(t.isNotNull() & ~canonical, 'timestamp_parseable_noncanonical'),
        count_if(t.isNotNull() & ((t < F.lit(start).cast('timestamp')) | (t >= F.lit(end).cast('timestamp'))), 'timestamp_outside_own_month'),
        count_if(t.isNotNull() & ((t < F.lit(BOUNDS[0]).cast('timestamp')) | (t >= F.lit(BOUNDS[-1]).cast('timestamp'))), 'timestamp_outside_overall_period'),
        count_if(t > F.lit(captured_utc).cast('timestamp'), 'timestamp_future_captured_utc'),
        F.min(t).alias('timestamp_min'), F.max(t).alias('timestamp_max')]
    for c in ['product_id', 'category_id', 'user_id']:
        v = F.expr('try_cast(' + c + ' AS BIGINT)')
        metrics += [count_if(~missing(F.col(c)) & v.isNull(), c + '_invalid_nonmissing'),
                    count_if(v.isNotNull(), c + '_parse_rows'), count_if(v <= 0, c + '_nonpositive'),
                    F.min(v).alias(c + '_numeric_min'), F.max(v).alias(c + '_numeric_max')]
    result = d.agg(*metrics).first().asDict(recursive=True)
    n = result['row_count']
    for c in COLUMNS:
        assert result[c + '_missing'] == sum(result[c + suffix] for suffix in ['_null', '_empty', '_whitespace'])
        result[c + '_missing_rate_pct'] = rate(result[c + '_missing'], n)
    for c in ['product_id', 'category_id', 'user_id']:
        result[c + '_parse_rate_pct_all_rows'] = rate(result[c + '_parse_rows'], n)
        result[c + '_parse_rate_pct_nonmissing'] = rate(result[c + '_parse_rows'], n - result[c + '_missing'])
    result['price_finite_parse_rate_pct_all_rows'] = rate(result['price_parse_finite_rows'], n)
    result['price_finite_parse_rate_pct_nonmissing'] = rate(result['price_parse_finite_rows'], n - result['price_missing'])
    result['timestamp_parse_rate_pct_all_rows'] = rate(result['timestamp_parse_rows'], n)
    result['timestamp_parse_rate_pct_nonmissing'] = rate(result['timestamp_parse_rows'], n - result['event_time_missing'])
    result['price_cast_limits'] = 'Numeric classification uses Spark try_cast DOUBLE, not arbitrary-precision decimal validation. Overflow is nonfinite; underflow may cast a nonzero price to zero (flagged by nonzero mantissa). Scientific notation lexical flag is observational, not invalidity. IDs use BIGINT range; alternate lexemes follow Spark cast semantics. Raw strings remain unchanged.'
    result['percentiles_note'] = 'Approximate finite-double percentiles at [1,25,50,75,99]%; accuracy=10000. No business threshold assumed.'
    result['timestamp_partition_proof_eligible'] = (result['timestamp_parse_rows'] == n and result['timestamp_outside_own_month'] == 0)
    result['zero_price_distinct_products_nonmissing'] = d.where(finite & (p == 0) & ~missing(F.col('product_id'))).select('product_id').distinct().count()
    result['zero_price_samples'] = bounded(d.where(finite & (p == 0)).select(*COLUMNS).orderBy(*[F.col(c).asc_nulls_first() for c in COLUMNS]))
    result['unusual_samples'] = bounded(d.where((~missing(F.col('price')) & ~finite) | (finite & (p < 0)) | (~missing(F.col('event_time')) & (t.isNull() | ~canonical))).select(*COLUMNS))
    return result


# COMMAND ----------
def run_fixtures(spark):
    """No source table or production output references/actions in this execution branch."""
    def row(**values):
        base = dict(zip(COLUMNS, ['2019-10-01 00:00:00 UTC', 'view', '1', '2', 'a', 'A', '1', '10', 's']))
        base.update(values)
        return tuple(base[c] for c in COLUMNS)
    a = row(brand=None)
    b = row(product_id='2')
    frame = spark.createDataFrame([a, a, a, b, b, row(product_id='3')], RAW_SCHEMA)
    dup = summarize_duplicates(duplicate_groups(frame), 6)
    assert (dup['duplicate_groups'], dup['rows_in_repeated_groups'], dup['surplus_copies'], dup['distinct_rows']) == (2, 5, 3, 3), dup
    cross_fixture = spark.createDataFrame([a, a], RAW_SCHEMA).withColumn('source_month', F.lit('oct')).unionByName(
        spark.createDataFrame([a], RAW_SCHEMA).withColumn('source_month', F.lit('nov')))
    cross_result = summarize_cross_month(cross_month_groups(cross_fixture))
    assert (cross_result['cross_month_duplicate_groups'], cross_result['rows_in_cross_month_groups'],
            cross_result['full_surplus_in_cross_month_groups'], cross_result['additional_cross_month_surplus']) == (1, 3, 2, 1), cross_result
    union_metrics = global_duplicate_metrics([duplicate_metrics(2, 1, 2, 1), duplicate_metrics(1, 0, 0, 0)], cross_result)
    assert (union_metrics['duplicate_groups'], union_metrics['rows_in_repeated_groups'], union_metrics['surplus_copies'], union_metrics['distinct_rows']) == (1, 3, 2, 1), union_metrics
    # Both months repeating the same record: sum(local groups) is NOT the global group count.
    both_repeated = cross_fixture.unionByName(spark.createDataFrame([a], RAW_SCHEMA).withColumn('source_month', F.lit('nov')))
    both_cross = summarize_cross_month(cross_month_groups(both_repeated))
    both_metrics = global_duplicate_metrics([duplicate_metrics(2, 1, 2, 1), duplicate_metrics(2, 1, 2, 1)], both_cross)
    assert (both_metrics['duplicate_groups'], both_metrics['rows_in_repeated_groups'], both_metrics['surplus_copies']) == (1, 4, 3), both_metrics
    for bad_time in [None, 'not a timestamp']:
        repeated_bad = spark.createDataFrame([row(event_time=bad_time)], RAW_SCHEMA).withColumn('source_month', F.lit('oct')).unionByName(
            spark.createDataFrame([row(event_time=bad_time)], RAW_SCHEMA).withColumn('source_month', F.lit('nov')))
        assert summarize_cross_month(cross_month_groups(repeated_bad))['cross_month_duplicate_groups'] == 1
    mutations = [row()] + [row(**{c: 'different_' + c}) for c in COLUMNS]
    mutation_frame = spark.createDataFrame(mutations, RAW_SCHEMA)
    assert summarize_duplicates(duplicate_groups(mutation_frame), len(mutations))['surplus_copies'] == 0
    first = spark.createDataFrame([row(brand=None), row(brand='\t\u00a0'), row(), row(user_session=None)], RAW_SCHEMA)
    second = spark.createDataFrame([row(brand='B', user_id='11')], RAW_SCHEMA)
    pp = mapping_pairs(first, 'product_id', 'brand')
    p1 = relationship_summary(pp)
    assert p1['conflicting']['keys'] == 0 and p1['missing_to_known']['keys'] == 1, p1
    p2 = relationship_summary(compact_pairs(pp.unionByName(mapping_pairs(second, 'product_id', 'brand'))))
    assert p2['conflicting']['keys'] == 1 and p2['conflicting']['affected_event_rows'] == 5, p2
    assert p2['conflicting']['known_target_event_rows'] == 3 and p2['eligible_rows'] == 3, p2
    sessions = relationship_summary(mapping_pairs(first.unionByName(second), 'user_session', 'user_id'))
    assert sessions['missing_key_rows'] == 1 and sessions['conflicting']['keys'] == 1, sessions
    invalid = spark.createDataFrame([row(price='0'), row(price='-1'), row(price='bad', event_time='bad'),
        row(price='NaN', event_time=None), row(price='Infinity', event_time='2020-05-01 00:00:00 UTC'),
        row(price='-Infinity', event_time='2019-10-01T00:00:00Z'), row(price=None, product_id='0', category_id='x', user_id='-2')], RAW_SCHEMA)
    q = quality_summary(invalid, BOUNDS[0], BOUNDS[1], '2020-01-01T00:00:00+00:00')
    expected = {'price_zero': 1, 'price_negative': 1, 'price_invalid_nonmissing': 1, 'price_nonfinite': 3,
                'event_time_missing': 1, 'timestamp_invalid_nonmissing': 1, 'timestamp_outside_own_month': 1,
                'timestamp_parseable_noncanonical': 1, 'product_id_nonpositive': 1, 'category_id_invalid_nonmissing': 1, 'user_id_nonpositive': 1}
    for key, value in expected.items():
        assert q[key] == value, (key, q[key], value)
    # NULL targets are excluded from conflicts; placeholders are NOT normalized/missing.
    raw = spark.createDataFrame([row(brand='A'), row(brand=' A'), row(brand='unknown')], RAW_SCHEMA)
    assert relationship_summary(mapping_pairs(raw, 'product_id', 'brand'))['conflicting']['keys'] == 1
    empty = spark.createDataFrame([], RAW_SCHEMA)
    assert summarize_duplicates(duplicate_groups(empty), 0)['distinct_rows'] == 0
    print('PASS: exact NULL duplicate groups/surplus; missing vs known; cross-month product drift; session conflicts; raw equality; invalid/nonfinite prices; timestamps; IDs; empty frame.')
    return {'status': 'FIXTURES_PASSED', 'production_io': False}


# COMMAND ----------
def run_full(spark, dbutils):
    captured = datetime.now(timezone.utc)
    tag = captured.strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:12]
    output = BASE + '/' + tag
    completed = []
    artifacts = []

    def put(name, obj, overwrite=False):
        path = output + '/' + name
        dbutils.fs.put(path, json.dumps(obj, indent=2, default=str, allow_nan=False), overwrite)
        if path not in artifacts:
            artifacts.append(path)
        return path

    def progress(stage, **extra):
        put('progress.json', {'stage': stage, 'completed_months': completed, 'captured_utc': captured.isoformat(), 'run_path': output, **extra}, overwrite=True)
        print(json.dumps({'stage': stage, **extra}, default=str))

    def parquet(df, relative):
        path = output + '/' + relative
        df.write.mode("error").parquet(path)
        artifacts.append(path)
        return spark.read.parquet(path)

    # Freeze ALL versions before any table scans; no per-month late binding.
    frozen = []
    for i, month in enumerate(MONTHS):
        table = 'customer_behavior_data.bronze.events_' + month
        history = spark.sql('DESCRIBE HISTORY ' + table + ' LIMIT 1').first()
        frozen.append({'month': month, 'table': table, 'delta_version': int(history['version']),
                       'source': 's3://rees-46-ecommerce-activity/raw/' + SOURCE_NAMES[i] + '.csv.gz',
                       'expected_rows': EXPECTED_ROWS[i]})
    dbutils.fs.mkdirs(output)
    progress('versions_frozen')
    put('snapshots.json', frozen)
    frames = {}
    schema_reports = []
    for spec in frozen:
        month, source = spec['month'], spec['source']
        df = spark.read.option('versionAsOf', spec['delta_version']).table(spec['table'])
        frames[month] = df
        actual_schema = [{'name': f.name, 'type': f.dataType.simpleString(), 'nullable': f.nullable} for f in df.schema.fields]
        first = spark.read.text(source).first()  # gzip automatic; verify source header, not inferred Bronze schema.
        header_text = None if first is None else first['value']
        header = [] if header_text is None else next(csv.reader([header_text]))
        expected_order_types = [f.name for f in df.schema.fields] == COLUMNS and all(f.dataType.simpleString() == 'string' for f in df.schema.fields)
        schema_reports.append({'month': month, 'schema': actual_schema, 'source': source, 'raw_header': header_text,
                               'source_header_fields': header, 'source_header_matches': header == COLUMNS,
                               'expected_order_types_match': expected_order_types})
    baseline_schema = schema_reports[0]['schema']
    for report in schema_reports:
        report['exact_schema_matches_october_order_types_nullability'] = report['schema'] == baseline_schema
    schema_ok = all(r['source_header_matches'] and r['expected_order_types_match'] and r['exact_schema_matches_october_order_types_nullability'] for r in schema_reports)
    put('schema.json', {'months': schema_reports, 'passed': schema_ok,
        'semantic_limit': 'All-string schemas alone cannot prove consistent meaning. Raw vocabulary, derived parse rates, ranges and mapping drift are observational checks.'})
    if not schema_ok:
        progress('FAILED_SCHEMA')
        raise RuntimeError('Schema/header discrepancy: see schema.json. No source changes made.')
    reports = []
    pair_paths = {key + '__' + target: [] for key, target in RELATIONS}
    vocab_paths = []
    try:
        for i, spec in enumerate(frozen):
            month, df = spec['month'], frames[spec['month']]
            prefix = 'months/' + month
            progress('month_quality', active_month=month)
            quality = quality_summary(df, BOUNDS[i], BOUNDS[i + 1], captured.isoformat())
            put(prefix + '/quality.json', quality)
            n = quality['row_count']
            reconciliation = {'expected_rows': spec['expected_rows'], 'actual_snapshot_rows': n,
                              'matches_load_receipt': n == spec['expected_rows']}
            progress('month_duplicates', active_month=month)
            dg = parquet(duplicate_groups(df), prefix + '/duplicate_groups')
            duplicates = summarize_duplicates(dg, n)
            put(prefix + '/duplicates.json', duplicates)
            relationships = {}
            for key, target in RELATIONS:
                label = key + '__' + target
                progress('month_relationship', active_month=month, relationship=label)
                pair_path = prefix + '/pairs/' + label
                pairs = parquet(mapping_pairs(df, key, target), pair_path)
                pair_paths[label].append(output + '/' + pair_path)
                _, conflicts, mixed = relationship_frames(pairs)
                conflicts = parquet(conflicts, prefix + '/conflicts/' + label)
                mixed = parquet(mixed, prefix + '/missing_to_known/' + label)
                relationships[label] = relationship_summary(pairs, conflicts, mixed)
            # Complete vocabulary artifact, bounded display only. NULL is retained.
            vocab = parquet(df.groupBy('event_type').count(), prefix + '/event_type_vocabulary')
            vocab_paths.append(output + '/' + prefix + '/event_type_vocabulary')
            zeros = derive(df).where(finite_price() & (F.col('_price') == 0))
            zero_by_type = zeros.groupBy('event_type').agg(F.count('*').alias('rows'),
                F.countDistinct(F.when(~missing(F.col('product_id')), F.col('product_id'))).alias('distinct_products_nonmissing'))
            zero_by_type = parquet(zero_by_type, prefix + '/zero_price_by_event_type')
            quality['zero_price_by_event_type_preview'] = bounded(zero_by_type.orderBy(F.desc('rows')))
            quality['zero_price_by_event_type_artifact'] = output + '/' + prefix + '/zero_price_by_event_type'
            report = {**spec, 'quality': quality, 'duplicates': duplicates, 'relationships': relationships,
                      'row_reconciliation': reconciliation, 'event_type_preview': bounded(vocab.orderBy(F.desc('count'))),
                      'event_type_distinct_count_including_null': vocab.count()}
            put(prefix + '/summary.json', report)
            reports.append(report)
            completed.append(month)
            progress('month_complete', active_month=month, actual_rows=n)
            print(json.dumps(report, default=str, allow_nan=False))
        progress('global_relationships')
        global_relationships = {}
        for key, target in RELATIONS:
            label = key + '__' + target
            # Exact compact pair union, includes cross-month drift even if monthly maps are consistent.
            pairs = parquet(compact_pairs(spark.read.parquet(*pair_paths[label])), 'global/pairs/' + label)
            _, conflicts, mixed = relationship_frames(pairs)
            conflicts = parquet(conflicts, 'global/conflicts/' + label)
            mixed = parquet(mixed, 'global/missing_to_known/' + label)
            global_relationships[label] = relationship_summary(pairs, conflicts, mixed)
            put('global/relationship_' + label + '.json', global_relationships[label])
        progress('cross_month_duplicates')
        own_surplus = sum(r['duplicates']['surplus_copies'] for r in reports)
        total = sum(r['quality']['row_count'] for r in reports)
        eligible = all(r['quality']['timestamp_partition_proof_eligible'] for r in reports)
        if eligible:
            cross = {'method': 'disjoint_timestamp_partition_proof', 'cross_month_duplicate_groups': 0,
                     'rows_in_cross_month_groups': 0, 'additional_cross_month_surplus': 0,
                     'proof': 'Every row parses deterministically in UTC and lies within its own [start,end) month. These seven intervals are disjoint. Equal complete raw rows imply equal raw event_time and equal parsed timestamp, so cannot occur in different months.',
                     'evidence': [{'month': r['month'], 'rows': r['quality']['row_count'],
                          'parsed_rows': r['quality']['timestamp_parse_rows'], 'missing_time': r['quality']['event_time_missing'],
                          'invalid_nonmissing_time': r['quality']['timestamp_invalid_nonmissing'],
                          'outside_own_month': r['quality']['timestamp_outside_own_month'],
                          'start_inclusive': BOUNDS[i], 'end_exclusive': BOUNDS[i + 1]} for i, r in enumerate(reports)]}
        else:
            union = reduce(lambda a, b: a.unionByName(b), [frames[m].select(*COLUMNS).withColumn('source_month', F.lit(m)) for m in MONTHS])
            grouped = parquet(cross_month_groups(union), 'global/cross_month_duplicate_groups')
            cross = summarize_cross_month(grouped)
        cross['within_month_surplus_sum'] = own_surplus
        cross['global_metrics'] = global_duplicate_metrics([r['duplicates'] for r in reports], cross)
        cross['global_duplicate_groups'] = cross['global_metrics']['duplicate_groups']
        cross['global_rows_in_repeated_groups'] = cross['global_metrics']['rows_in_repeated_groups']
        cross['global_surplus_copies'] = own_surplus + cross['additional_cross_month_surplus']
        cross['global_distinct_rows'] = total - cross['global_surplus_copies']
        cross['global_surplus_rate_pct'] = rate(cross['global_surplus_copies'], total)
        put('global/duplicates.json', cross)
        progress('semantic_drift')
        vocab_base = spark.read.parquet(vocab_paths[0]).select('event_type')
        drift = []
        for i, month in enumerate(MONTHS):
            vocabulary = spark.read.parquet(vocab_paths[i]).select('event_type')
            added = vocabulary.alias('a').join(vocab_base.alias('b'), F.col('a.event_type').eqNullSafe(F.col('b.event_type')), 'left_anti')
            removed = vocab_base.alias('a').join(vocabulary.alias('b'), F.col('a.event_type').eqNullSafe(F.col('b.event_type')), 'left_anti')
            added = parquet(added, 'semantic/' + month + '/event_types_added_vs_october')
            removed = parquet(removed, 'semantic/' + month + '/event_types_removed_vs_october')
            drift.append({'month': month, 'added_count': added.count(), 'removed_count': removed.count(),
                          'added_preview': bounded(added), 'removed_preview': bounded(removed),
                          'quality_parse_ranges_missingness': reports[i]['quality']})
        semantic = {'baseline': MONTHS[0], 'months': drift,
                    'notes': 'Added vocabulary is not inherently invalid. All-string storage cannot prove semantic meaning consistency. Compare exact observed raw mappings and derived numeric/time/missingness summaries. No cleaning or behavior-rate analysis.'}
        put('semantic.json', semantic)
        global_report = {'row_count': total, 'expected_total': EXPECTED_TOTAL,
                         'all_month_counts_match_receipt': all(r['row_reconciliation']['matches_load_receipt'] for r in reports),
                         'total_matches_receipt': total == EXPECTED_TOTAL, 'relationships': global_relationships,
                         'duplicates': cross}
        put('global.json', global_report)
        passed = global_report['all_month_counts_match_receipt'] and global_report['total_matches_receipt']
        final = {'status': 'COMPLETE' if passed else 'FAILED_RECONCILIATION', 'run_path': output,
                 'captured_utc': captured.isoformat(), 'snapshots': frozen, 'months': reports, 'global': global_report,
                 'scope': 'Read-only data quality; no source/Silver/table mutations, no cleaning, no behavioral analysis.'}
        put('final.json', final)
        if not passed:
            progress('FAILED_RECONCILIATION')
            raise RuntimeError('Actual snapshot counts do not reconcile; final.json saved. COMPLETE marker withheld.')
        progress('complete')
        manifest = {'status': 'COMPLETE', 'run_path': output, 'captured_utc': captured.isoformat(),
                    'completed_utc': datetime.now(timezone.utc).isoformat(), 'months': MONTHS,
                    'total_rows': total, 'snapshots': frozen, 'artifacts': list(artifacts),
                    'expected_summary_count': 7}
        put('COMPLETE.json', manifest)
        print(json.dumps(global_report, default=str, indent=2, allow_nan=False))
        return {'status': 'COMPLETE', 'report_path': output, 'total_rows': total}
    except Exception as exc:
        progress('FAILED', error_type=type(exc).__name__, error=str(exc)[:2000])
        raise


# COMMAND ----------
if __name__ == '__main__':
    dbutils.widgets.text("mode", "full")
    mode = dbutils.widgets.get('mode').strip().lower()
    if mode not in {'fixtures', 'fixture', 'full'}:
        raise ValueError('mode must be fixtures or full')
    spark.conf.set('spark.sql.session.timeZone', 'UTC')
    if mode in {'fixture', 'fixtures'}:
        result = run_fixtures(spark)
    else:
        result = run_full(spark, dbutils)
    dbutils.notebook.exit(json.dumps(result, default=str, allow_nan=False))
