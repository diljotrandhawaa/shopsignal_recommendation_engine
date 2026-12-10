"""Independent acceptance oracle; ALL rows below are SYNTHETIC TEST DATA.
Run: python -m unittest discover -s <this directory> -p test_oracle.py -v
These tests validate the reference oracle, NOT the Databricks implementation.
"""
import unittest
from oracle_reference import (COLUMNS, duplicates, relationship, month_gate,
                              global_duplicates, price_class, timestamp_class,
                              schema_check, semantic_profile)


def row(**overrides):
    value = dict(zip(COLUMNS, ('2019-10-01 00:00:00 UTC', 'view', 'p1',
                              'c1', None, 'brandA', '1.00', 'u1', 's1')))
    value.update(overrides)
    return value


class SyntheticOracleTests(unittest.TestCase):
    def test_disjoint_duplicate_counts_nulls_equal(self):
        a, b, c = row(), row(product_id='p2'), row(product_id='p3')
        self.assertEqual(duplicates([a, a.copy(), a.copy(), b, b.copy(), c]),
                         dict(group_count=2, involved_rows=5, surplus_rows=3,
                              unique_rows=3, singleton_rows=1, total_rows=6))

    def test_empty_duplicates(self):
        self.assertEqual(duplicates([]), dict(group_count=0, involved_rows=0,
                         surplus_rows=0, unique_rows=0, singleton_rows=0, total_rows=0))

    def test_all_nine_fields_participate_in_exact_identity(self):
        original = row()
        variants = [dict(original, **{c: 'different'}) for c in COLUMNS]
        self.assertEqual(duplicates([original] + variants)['group_count'], 0)
        self.assertEqual(duplicates([row(brand=None), row(brand=''), row(brand=' '),
                                     row(brand='BrandA'), row(brand='brandA')])['unique_rows'], 5)

    def test_relationship_missing_targets_not_competing_known_values(self):
        result = relationship([row(brand='A'), row(brand=None), row(brand=''),
                               row(brand=' '), row(product_id=None),
                               row(product_id=''), row(product_id=' ')], 'product_id', 'brand')
        self.assertEqual(result, dict(conflict_keys={}, conflict_key_count=0,
                         conflict_involved_rows=0, missing_key_rows=3,
                         missing_target_rows=3, eligible_rows=1))

    def test_product_targets_independently_conflict(self):
        rows = [row(), row(brand='B', category_id='c2', category_code='code2'),
                row(category_code='code1')]
        for target in ('brand', 'category_id', 'category_code'):
            with self.subTest(target=target):
                result = relationship(rows, 'product_id', target)
                self.assertEqual(result['conflict_key_count'], 1)
                self.assertEqual(result['conflict_involved_rows'], 2 if target == 'category_code' else 3)

    def test_cross_month_product_drift_with_clean_months(self):
        months = {'2019-10': [row(brand='A')],
                  '2019-11': [row(event_time='2019-11-01 00:00:00 UTC', brand='B')]}
        for rows in months.values():
            self.assertEqual(relationship(rows, 'product_id', 'brand')['conflict_key_count'], 0)
        self.assertEqual(relationship(sum(months.values(), []), 'product_id', 'brand')['conflict_key_count'], 1)

    def test_cross_month_session_user_conflict(self):
        months = [[row(user_id='u1')], [row(user_id='u2'), row(user_id=None)]]
        for rows in months:
            self.assertEqual(relationship(rows, 'user_session', 'user_id')['conflict_key_count'], 0)
        result = relationship(sum(months, []), 'user_session', 'user_id')
        self.assertEqual(result['conflict_keys'], {'s1': ['u1', 'u2']})
        self.assertEqual(result['missing_target_rows'], 1)

    def test_raw_relationship_values_are_not_normalized(self):
        self.assertEqual(relationship([row(brand='A'), row(brand='a'), row(brand=' A ')],
                                     'product_id', 'brand')['conflict_keys'],
                         {'p1': [' A ', 'A', 'a']})

    def test_month_gate_boundaries_and_bad_timestamps(self):
        self.assertTrue(month_gate({'2019-10': [row(), row(event_time='2019-10-31 23:59:59 UTC')],
                                    '2019-11': [row(event_time='2019-11-01 00:00:00 UTC')]}))
        for bad in (None, '', ' ', 'garbage', '2019-02-30 00:00:00 UTC',
                    '2019-11-01 00:00:00 UTC'):
            with self.subTest(bad=bad):
                self.assertFalse(month_gate({'2019-10': [row(event_time=bad)]}))

    def test_global_duplicate_fallback_when_month_gate_fails(self):
        a = row()
        result = global_duplicates({'2019-10': [a, a.copy()], '2019-11': [a.copy()]})
        self.assertEqual(result['method'], 'actual_union')
        self.assertEqual(result['metrics']['group_count'], 1)
        self.assertEqual(result['metrics']['involved_rows'], 3)
        self.assertEqual(result['metrics']['surplus_rows'], 2)
        self.assertEqual(result['cross_month_group_count'], 1)

    def test_safe_month_optimization_matches_actual_union(self):
        a, b = row(), row(event_time='2019-11-01 00:00:00 UTC')
        months = {'2019-10': [a, a.copy()], '2019-11': [b, b.copy(), b.copy()]}
        result = global_duplicates(months)
        self.assertEqual(result['method'], 'disjoint_months')
        self.assertEqual(result['metrics'], duplicates(sum(months.values(), [])))
        self.assertEqual(result['cross_month_group_count'], 0)

    def test_price_partition_decimal_double_nonfinite_and_overflow(self):
        cases = {'0': 'zero', '-0.00': 'zero', '-1.25': 'negative', '2.50': 'positive',
                 '1e3': 'positive', 'NaN': 'nan', 'nan': 'nan', 'Infinity': 'infinite',
                 '-inf': 'infinite', '1e9999': 'double_overflow', 'abc': 'invalid',
                 '1,200': 'invalid', '1_000': 'invalid', '': 'missing', ' ': 'missing', None: 'missing'}
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(price_class(value), expected)

    def test_timestamp_partition_strict_format(self):
        cases = {None: 'missing', ' ': 'missing', 'not a date': 'invalid',
                 '2019-02-30 00:00:00 UTC': 'invalid',
                 '2019-10-31 23:59:59 UTC': 'in_month',
                 '2019-11-01 00:00:00 UTC': 'outside_month',
                 '2019-10-01T00:00:00Z': 'format_drift'}
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(timestamp_class(value, '2019-10'), expected)

    def test_schema_types_and_raw_header_order_are_separate_checks(self):
        schema = [(c, 'string') for c in COLUMNS]
        self.assertEqual(schema_check(schema, list(COLUMNS)), [])
        self.assertEqual(schema_check(schema, list(reversed(COLUMNS))), ['raw_header_order'])
        self.assertIn('physical_schema', schema_check(schema[:-1], list(COLUMNS)))
        self.assertIn('physical_schema', schema_check(schema[:-1] + [('user_session', 'bigint')], list(COLUMNS)))
        self.assertIn('raw_header_order', schema_check(schema, list(COLUMNS) + ['extra']))

    def test_equal_string_schemas_do_not_hide_semantic_drift(self):
        before = semantic_profile([row(event_type='view', product_id='123')], '2019-10')
        after = semantic_profile([row(event_time='2019-11-01T00:00:00Z',
                                      event_type='VIEW', product_id='sku-A')], '2019-11')
        self.assertNotEqual(before['event_vocab'], after['event_vocab'])
        self.assertNotEqual(before['product_id_formats'], after['product_id_formats'])
        self.assertNotEqual(before['timestamp_formats'], after['timestamp_formats'])


if __name__ == '__main__':
    unittest.main()
