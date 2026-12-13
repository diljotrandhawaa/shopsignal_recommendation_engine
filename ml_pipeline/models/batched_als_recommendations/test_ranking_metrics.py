"""Production metrics regression; no Spark, fits or remote operations."""
import unittest, math
from ranking_metrics import user_metrics, summarize_rankings

class MetricsTests(unittest.TestCase):
    def test_duplicate_predictions_rejected(self):
        with self.assertRaises(ValueError): user_metrics([2,2,3],[2],3)
    def test_hand_computed_rank_two_and_multiple_targets(self):
        got=user_metrics([1,2,3,4,5],[2,4,99],5)
        self.assertEqual(got['precision'],2/5)
        self.assertEqual(got['recall'],2/3)
        self.assertEqual(got['map'],(1/2+2/4)/3)
        self.assertEqual(got['mrr'],1/2)
        self.assertEqual(got['hit_rate'],1)
        self.assertAlmostEqual(got['ndcg'],(1/math.log2(3)+1/math.log2(5))/(1+1/math.log2(3)+1/math.log2(4)))
    def test_target_dedup_and_k_cutoff(self):
        self.assertEqual(user_metrics([1,2,3],[2,2,3],2)['recall'],.5)
    def test_complete_prediction_keys_and_lengths_required(self):
        with self.assertRaises(ValueError):summarize_rankings({}, {7:{1}}, [5])
        with self.assertRaises(ValueError):summarize_rankings({7:[1]}, {7:{1}}, [5])
    def test_full_target_unknown_products_remain_in_denominator(self):
        recs={7:list(range(1,21)),8:list(range(1,21))}
        full={7:{2,99},8:{100}}
        known={u:t & set(range(1,21)) for u,t in full.items() if t & set(range(1,21))}
        a=summarize_rankings(recs,full,[5]);b=summarize_rankings(recs,known,[5])
        self.assertEqual(a['5']['evaluated_users'],2)
        self.assertEqual(b['5']['evaluated_users'],1)
        self.assertEqual(a['5']['recall'],.25)
        self.assertEqual(b['5']['recall'],1)
        self.assertEqual(a['5']['map'],.125)
        self.assertEqual(b['5']['map'],.5)
        self.assertLess(a['5']['ndcg'],b['5']['ndcg'])
    def test_empty_target_is_undefined(self):
        with self.assertRaises(ValueError):user_metrics([1],[],1)

if __name__=='__main__': unittest.main()
