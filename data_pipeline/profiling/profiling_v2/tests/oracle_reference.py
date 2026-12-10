"""Independent local reference for SYNTHETIC TEST DATA, never a production profiler."""
COLUMNS = ('event_time', 'event_type', 'product_id', 'category_id', 'category_code',
           'brand', 'price', 'user_id', 'user_session')


from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
import math
import re


def missing(value):
    # Only eligibility/missingness uses trim. Stored known values remain raw.
    return value is None or (isinstance(value, str) and not value.strip())


def identity(row):
    return tuple(row[column] for column in COLUMNS)


def duplicates(rows):
    counts = Counter(identity(row) for row in rows)
    repeated = [n for n in counts.values() if n > 1]
    return dict(group_count=len(repeated), involved_rows=sum(repeated),
                surplus_rows=sum(n - 1 for n in repeated), unique_rows=len(counts),
                singleton_rows=sum(n == 1 for n in counts.values()),
                total_rows=sum(counts.values()))


def relationship(rows, key, target):
    known = defaultdict(set)
    eligible = Counter()
    missing_keys = missing_targets = 0
    for row in rows:
        if missing(row[key]):
            missing_keys += 1
        elif missing(row[target]):
            missing_targets += 1
        else:
            known[row[key]].add(row[target])
            eligible[row[key]] += 1
    conflicts = {k: sorted(values) for k, values in sorted(known.items()) if len(values) > 1}
    return dict(conflict_keys=conflicts, conflict_key_count=len(conflicts),
                conflict_involved_rows=sum(eligible[k] for k in conflicts),
                missing_key_rows=missing_keys, missing_target_rows=missing_targets,
                eligible_rows=sum(eligible.values()))


def parse_timestamp(value):
    if missing(value):
        return None
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC', value):
        return None
    try:
        return datetime.strptime(value, '%Y-%m-%d %H:%M:%S UTC').replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def timestamp_class(value, month):
    if missing(value):
        return 'missing'
    parsed = parse_timestamp(value)
    if parsed is None:
        # ISO is a deliberately recognized alternative format, not canonical.
        try:
            datetime.fromisoformat(value.replace('Z', '+00:00'))
            return 'format_drift'
        except (ValueError, TypeError):
            return 'invalid'
    return 'in_month' if parsed.strftime('%Y-%m') == month else 'outside_month'


def month_gate(months):
    return all(re.fullmatch(r'\d{4}-\d{2}', month)
               and all(timestamp_class(row['event_time'], month) == 'in_month' for row in rows)
               for month, rows in months.items())


def global_duplicates(months):
    if month_gate(months):
        parts = [duplicates(rows) for rows in months.values()]
        metrics = {key: sum(part[key] for part in parts) for key in duplicates([])}
        return dict(method='disjoint_months', metrics=metrics, cross_month_group_count=0)
    all_rows = [row for rows in months.values() for row in rows]
    sources = defaultdict(set)
    for month, rows in months.items():
        for row in rows:
            sources[identity(row)].add(month)
    return dict(method='actual_union', metrics=duplicates(all_rows),
                cross_month_group_count=sum(len(labels) > 1 for labels in sources.values()))


def price_class(value):
    if missing(value):
        return 'missing'
    token = value.strip()
    if token.lower() in ('nan', '+nan', '-nan'):
        return 'nan'
    if token.lower() in ('inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity'):
        return 'infinite'
    if not re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', token):
        return 'invalid'
    decimal_value = Decimal(token)
    if not math.isfinite(float(token)):
        return 'double_overflow'
    return 'zero' if decimal_value == 0 else ('negative' if decimal_value < 0 else 'positive')


def schema_check(schema, raw_header):
    failures = []
    if list(schema) != [(column, 'string') for column in COLUMNS]:
        failures.append('physical_schema')
    if raw_header is None or list(raw_header) != list(COLUMNS):
        failures.append('raw_header_order')
    return failures


def semantic_profile(rows, month):
    return dict(event_vocab=sorted({row['event_type'] for row in rows if not missing(row['event_type'])}),
                product_id_formats=dict(Counter('missing' if missing(row['product_id']) else
                    ('digits' if re.fullmatch(r'[0-9]+', row['product_id']) else 'other') for row in rows)),
                timestamp_formats=dict(Counter(timestamp_class(row['event_time'], month) for row in rows)))
