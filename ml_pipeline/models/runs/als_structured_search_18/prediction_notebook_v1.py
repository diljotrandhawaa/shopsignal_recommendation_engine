# Databricks notebook source
import copy,contextlib,io,json,math,platform,threading,time,traceback,hashlib
from datetime import datetime,timezone,timedelta
RUN_EXPERIMENT=False
RUN_POPULARITY_BASELINE=False

BASE_CONFIG={'experiment_id': 'als_003_v2_engagement_evaluation', 'status': 'approved_for_execution', 'selection': 'same-recipe refit; evaluation expanded, not training selection or tuning', 'data': {'source_table': 'customer_behavior_data.gold.events_jan_mar_recurring_buyers', 'source_delta_version': 1, 'observation_start_utc': '2020-01-01T00:00:00Z', 'observation_end_exclusive_utc': '2020-04-01T00:00:00Z'}, 'preprocessing': {'event_type_weights': {'view': 1.0, 'cart': 7.0, 'purchase': 10.0}, 'recency': {'recipe': 'fast', 'method': 'exponential_per_event', 'age_unit': 'elapsed_days', 'half_life_days': {'view': 1.0, 'cart': 1.0, 'purchase': 7.0}, 'daily_retention_factor': {'view': 0.5, 'cart': 0.5, 'purchase': 0.9057236642639067}, 'reference_time_utc': '2020-03-08T09:02:43Z', 'formula': 'event_weight * daily_retention_factor ** event_age_days'}, 'compression': {'method': 'sqrt', 'applied_to': 'sum_of_weighted_decayed_events_per_customer_product_pair'}, 'operation_order': ['split_events_under_agreed_protocol', 'apply_per_event_weight_and_decay', 'sum_per_customer_product_pair', 'square_root']}, 'als': {'default_reference': 'https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.recommendation.ALS.html', 'runtime_defaults_verified': True, 'parameters': {'rank': 10, 'maxIter': 10, 'regParam': 0.1, 'alpha': 1.0, 'numUserBlocks': 10, 'numItemBlocks': 10, 'nonnegative': False, 'checkpointInterval': 10, 'seed': -7777456287253977377, 'coldStartStrategy': 'nan', 'implicitPrefs': True}, 'explicit_nondefault_overrides': {'implicitPrefs': {'value': True, 'reason': 'Implicit event feedback, rather than explicit ratings.'}, 'seed': {'value': -7777456287253977377, 'reason': 'Replay captured runtime seed, not selection tuning'}}, 'note': 'Explicit replay of captured original runtime seed for comparability, not tuning; original als_001 seed remains requested unset.'}, 'split': {'status': 'approved', 'proposed_train_fraction': 0.8, 'proposed_holdout_fraction': 0.2, 'method': 'chronological_events', 'validation_strategy': 'exploratory_development_holdout_not_untouched_final_test', 'train_end_utc': '2020-03-08T09:02:43Z', 'validation_end_utc': '2020-04-01T00:00:00Z', 'test_end_utc': None, 'expected_training_events': 6187944, 'expected_holdout_events': 1546984, 'expected_total_events': 7734928}, 'evaluation': {'protocol_status': 'approved', 'k': [5, 10, 20], 'relevance': 'distinct_holdout_purchased_products', 'seen_item_policy': 'allow_seen', 'candidate_universe': 'all_fitted_training_items', 'validation_metrics': None, 'test_metrics': {'recall_at_k': None, 'ndcg_at_k': None, 'precision_at_k': None, 'hit_rate_at_k': None}, 'negative_sampling': False, 'target_scopes': ['full_targets', 'known_targets'], 'metric_names': ['precision', 'recall', 'ndcg', 'map', 'hit_rate', 'mrr'], 'baseline': 'deferred_by_user_not_computed', 'denominator': 'all_holdout_purchase_positive_users_for_full_targets; positive_users_with_known_user_and_item_for_known_targets', 'status': 'approved_full_development_holdout', 'metrics': None, 'relevance_label': 'distinct per-user view, cart, purchase and union targets', 'population': 'all 34848 holdout-active known users; per-event positives and conditional known-item panels', 'graded_any': {'gains': {'view': 1, 'cart': 7, 'purchase': 10}, 'gain_rule': 'max action per pair, linear DCG; ideal includes all targets'}, 'fixed_purchase': 'zero-fill precision, hit rate and MRR for active users without purchase; no zero-filled recall/NDCG/MAP'}, 'notebook_configuration_synchronized': True, 'notes': ['Implementation substitution, same recipe; no weight/split tuning.', 'One full ALS fit, all 29945 known holdout purchasers, all 175403 fitted items, seen items included.', '230 users with only unknown item targets remain in full-target denominator; known-target metrics conditional on 29715 positive users.', 'Popularity baseline explicitly deferred by user: not computed.', 'Exploratory development holdout in future-selected recurring buyer cohort, not untouched final test.', 'Complete Top20, targets and per-user metrics saved as hashed workspace shards; no Gold or event-table writes.'], 'parent_experiment_id': 'als_001', 'recommendation_implementation': {'method': 'exhaustive_numpy_batched_exact_topk', 'user_batch': 128, 'item_batch': 32768, 'top_k': 20, 'tie_break': 'score descending then original product_id ascending', 'numeric_module_sha256': '1aa393b9f353f96f8f235048f4b63a4bf96daac54089bbdfb22d093d4653a736'}}
PROPOSAL={'status': 'candidates_only_not_executed', 'design': 'Seeded constrained randomized subset of saved 162-candidate space; balanced marginal counts and optimized pairwise level coverage; not independent uniform random draws', 'seed': 2262026, 'trial_count': 18, 'source_catalog': 'C:\\Users\\<your-user>\\OneDrive\\Desktop\\data 226 final project\\models\\search_candidates_162.json', 'search_attempts': 92, 'pairwise_coverage': {'0-1': 9, '0-2': 9, '0-3': 9, '0-4': 6, '1-2': 9, '1-3': 9, '1-4': 6, '2-3': 9, '2-4': 6, '3-4': 6}, 'marginal_counts': {'event_weights': {'0': 6, '1': 6, '2': 6}, 'recency': {'0': 6, '1': 6, '2': 6}, 'compression': {'0': 6, '1': 6, '2': 6}, 'alpha': {'0': 6, '1': 6, '2': 6}, 'rank': {'0': 9, '1': 9}}, 'fixed_als': {'regParam': 0.1, 'maxIter': 10, 'nonnegative': False, 'implicitPrefs': True, 'seed': -7777456287253977377}, 'scope_note': 'Only rank and alpha vary among ALS parameters; regParam/maxIter/nonnegative fixed. No new continuous ranges or normalization introduced. Preserved existing recipe first. This screens interactions but cannot estimate all effects or guarantee optimum.', 'trials': [{'candidate_id': 'candidate_043', 'event_weights': {'view': 1, 'cart': 7, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 7.0}, 'purchase_half_life_exact': {'numerator': 7, 'denominator': 1, 'basis': 'existing'}, 'compression': 'sqrt', 'alpha': 1, 'rank': 10, 'trial_id': 'initial_01', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_082', 'event_weights': {'view': 1, 'cart': 5, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 5.830477999706353}, 'purchase_half_life_exact': {'numerator': 43110031919, 'denominator': 7393910400, 'basis': 'mean'}, 'compression': 'sqrt', 'alpha': 5, 'rank': 20, 'trial_id': 'initial_02', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_039', 'event_weights': {'view': 1, 'cart': 7, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 7.0}, 'purchase_half_life_exact': {'numerator': 7, 'denominator': 1, 'basis': 'existing'}, 'compression': 'none', 'alpha': 5, 'rank': 10, 'trial_id': 'initial_03', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_110', 'event_weights': {'view': 1, 'cart': 3, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 1.2859606481481483}, 'purchase_half_life_exact': {'numerator': 111107, 'denominator': 86400, 'basis': 'median'}, 'compression': 'none', 'alpha': 1, 'rank': 20, 'trial_id': 'initial_04', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_087', 'event_weights': {'view': 1, 'cart': 5, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 5.830477999706353}, 'purchase_half_life_exact': {'numerator': 43110031919, 'denominator': 7393910400, 'basis': 'mean'}, 'compression': 'log1p', 'alpha': 5, 'rank': 10, 'trial_id': 'initial_05', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_140', 'event_weights': {'view': 1, 'cart': 3, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 5.830477999706353}, 'purchase_half_life_exact': {'numerator': 43110031919, 'denominator': 7393910400, 'basis': 'mean'}, 'compression': 'log1p', 'alpha': 1, 'rank': 20, 'trial_id': 'initial_06', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_006', 'event_weights': {'view': 1, 'cart': 7, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 1.2859606481481483}, 'purchase_half_life_exact': {'numerator': 111107, 'denominator': 86400, 'basis': 'median'}, 'compression': 'none', 'alpha': 10, 'rank': 20, 'trial_id': 'initial_07', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_065', 'event_weights': {'view': 1, 'cart': 5, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 1.2859606481481483}, 'purchase_half_life_exact': {'numerator': 111107, 'denominator': 86400, 'basis': 'median'}, 'compression': 'sqrt', 'alpha': 10, 'rank': 10, 'trial_id': 'initial_08', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_054', 'event_weights': {'view': 1, 'cart': 7, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 7.0}, 'purchase_half_life_exact': {'numerator': 7, 'denominator': 1, 'basis': 'existing'}, 'compression': 'log1p', 'alpha': 10, 'rank': 20, 'trial_id': 'initial_09', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_138', 'event_weights': {'view': 1, 'cart': 3, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 5.830477999706353}, 'purchase_half_life_exact': {'numerator': 43110031919, 'denominator': 7393910400, 'basis': 'mean'}, 'compression': 'sqrt', 'alpha': 10, 'rank': 20, 'trial_id': 'initial_10', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_073', 'event_weights': {'view': 1, 'cart': 5, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 5.830477999706353}, 'purchase_half_life_exact': {'numerator': 43110031919, 'denominator': 7393910400, 'basis': 'mean'}, 'compression': 'none', 'alpha': 1, 'rank': 10, 'trial_id': 'initial_11', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_064', 'event_weights': {'view': 1, 'cart': 5, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 1.2859606481481483}, 'purchase_half_life_exact': {'numerator': 111107, 'denominator': 86400, 'basis': 'median'}, 'compression': 'sqrt', 'alpha': 5, 'rank': 20, 'trial_id': 'initial_12', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_031', 'event_weights': {'view': 1, 'cart': 7, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 5.830477999706353}, 'purchase_half_life_exact': {'numerator': 43110031919, 'denominator': 7393910400, 'basis': 'mean'}, 'compression': 'log1p', 'alpha': 1, 'rank': 10, 'trial_id': 'initial_13', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_125', 'event_weights': {'view': 1, 'cart': 3, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 1.2859606481481483}, 'purchase_half_life_exact': {'numerator': 111107, 'denominator': 86400, 'basis': 'median'}, 'compression': 'log1p', 'alpha': 10, 'rank': 10, 'trial_id': 'initial_14', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_113', 'event_weights': {'view': 1, 'cart': 3, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 1.2859606481481483}, 'purchase_half_life_exact': {'numerator': 111107, 'denominator': 86400, 'basis': 'median'}, 'compression': 'none', 'alpha': 10, 'rank': 10, 'trial_id': 'initial_15', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_091', 'event_weights': {'view': 1, 'cart': 5, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 7.0}, 'purchase_half_life_exact': {'numerator': 7, 'denominator': 1, 'basis': 'existing'}, 'compression': 'none', 'alpha': 1, 'rank': 10, 'trial_id': 'initial_16', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_052', 'event_weights': {'view': 1, 'cart': 7, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 7.0}, 'purchase_half_life_exact': {'numerator': 7, 'denominator': 1, 'basis': 'existing'}, 'compression': 'log1p', 'alpha': 5, 'rank': 20, 'trial_id': 'initial_17', 'status': 'proposed_not_executed'}, {'candidate_id': 'candidate_154', 'event_weights': {'view': 1, 'cart': 3, 'purchase': 10}, 'half_life_days': {'view': 1, 'cart': 1, 'purchase': 7.0}, 'purchase_half_life_exact': {'numerator': 7, 'denominator': 1, 'basis': 'existing'}, 'compression': 'sqrt', 'alpha': 5, 'rank': 20, 'trial_id': 'initial_18', 'status': 'proposed_not_executed'}]}

def trial_config(trial):
    c=copy.deepcopy(BASE_CONFIG)
    c['experiment_id']=trial['trial_id']
    c['als']['parameters'].update(PROPOSAL['fixed_als'],rank=trial['rank'],alpha=trial['alpha'])
    p=c['preprocessing'];p['event_type_weights']=trial['event_weights'].copy()
    ex=trial['purchase_half_life_exact']; h=trial['half_life_days'].copy();h['purchase']=ex['numerator']/ex['denominator']
    p['recency']['half_life_days']=h
    p['recency']['daily_retention_factor']={e:2**(-1/v) for e,v in h.items()}
    p['compression']['method']=trial['compression']
    p['operation_order']=['split_events_under_agreed_protocol','apply_per_event_weight_and_decay','sum_per_customer_product_pair',trial['compression']]
    return c

def strength_value(events,trial):
    c=trial_config(trial);p=c['preprocessing']
    raw=math.fsum(p['event_type_weights'][e]*p['recency']['daily_retention_factor'][e]**age for e,age in events)
    return {'none':lambda:raw,'sqrt':lambda:math.sqrt(raw),'log1p':lambda:math.log1p(raw)}[trial['compression']]()

"""Exhaustive float32 factor scoring, bounded tiles, exact total order.
No Spark dependency; original INT64 product IDs stay paired with factors.
Only final K candidates are sorted, never the complete scored catalog.
"""
import time
import numpy as np


def _select(scores, ids, k, memory):
    """Unordered exact best K, resolving kth-score ties by smallest IDs."""
    k=min(k,len(ids))
    if k==0: return ids[:0],scores[:0]
    if k==len(ids): return ids,scores
    partition=np.partition(scores,len(scores)-k)
    threshold=partition[len(scores)-k]
    above=np.flatnonzero(scores>threshold)
    tied=np.flatnonzero(scores==threshold)
    need=k-len(above)
    # Boundary ties may span an entire chunk. Select by ID, not partition position.
    tie_ids=ids[tied]
    tie_partition=np.argpartition(tie_ids,need-1)[:need]
    chosen=np.concatenate((above,tied[tie_partition]))
    memory['selection_arrays_bytes_max']=max(memory['selection_arrays_bytes_max'],int(partition.nbytes+above.nbytes+tied.nbytes+tie_ids.nbytes+len(tie_ids)*np.dtype(np.intp).itemsize+chosen.nbytes))
    return ids[chosen],scores[chosen]


def factor_matrix(rows, rank, expected_ids):
    """Validate every collected row then construct sorted original-ID float32 matrix."""
    original=[]; values=[]
    for identifier,features in rows:
        if not isinstance(identifier,(int,np.integer)) or isinstance(identifier,bool):
            raise ValueError('Factor ID must be integer')
        if len(features)!=rank: raise ValueError('Factor rank mismatch')
        original.append(identifier); values.append(features)
    ids=np.asarray(original,dtype=np.int64)
    expected=np.asarray(expected_ids,dtype=np.int64)
    if len(np.unique(ids))!=len(ids) or not np.array_equal(np.sort(ids),np.sort(expected)):
        raise ValueError('Duplicate, missing or extra factor IDs')
    matrix=np.asarray(values,dtype=np.float32).reshape(len(ids),rank)
    if not np.isfinite(matrix).all(): raise ValueError('Nonfinite factors')
    order=np.argsort(ids)
    return np.ascontiguousarray(ids[order]),np.ascontiguousarray(matrix[order])


def batched_topk(user_matrix,item_matrix,item_ids,k=20,user_batch=128,item_batch=16384):
    """Return (IDs, scores, instrumentation), retaining no all-user score matrix."""
    u=np.asarray(user_matrix); v=np.asarray(item_matrix); ids=np.asarray(item_ids)
    if any(not isinstance(x,(int,np.integer)) or isinstance(x,bool) or x<=0 for x in (k,user_batch,item_batch)):
        raise ValueError('k and batch sizes must be positive integers')
    if u.ndim!=2 or v.ndim!=2 or u.shape[1]!=v.shape[1] or u.shape[1]==0:
        raise ValueError('Factor matrices require matching positive rank')
    if u.dtype!=np.float32 or v.dtype!=np.float32:
        raise ValueError('Factors must be float32 without implicit precision conversion')
    if ids.ndim!=1 or ids.dtype!=np.int64 or len(ids)!=len(v) or len(np.unique(ids))!=len(ids):
        raise ValueError('Item IDs must be unique INT64 and cover every factor row')
    if not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError('Nonfinite factor')
    n=len(u); m=len(v); width=min(k,m)
    out_ids=np.empty((n,width),np.int64); out_scores=np.empty((n,width),np.float32)
    stats={'score_count':0,'matmul_seconds':0.,'selection_merge_seconds':0.,'final_sort_output_seconds':0.,'score_tile_bytes_max':0,'selection_arrays_bytes_max':0}
    started=time.perf_counter()
    for a in range(0,n,user_batch):
        rows=min(user_batch,n-a)
        best=[(np.empty(0,np.int64),np.empty(0,np.float32)) for _ in range(rows)]
        for b in range(0,m,item_batch):
            t=time.perf_counter(); tile=u[a:a+rows]@v[b:b+item_batch].T
            stats['matmul_seconds']+=time.perf_counter()-t
            if not np.isfinite(tile).all(): raise ValueError('Nonfinite computed score; refusing silent candidate loss')
            stats['score_tile_bytes_max']=max(stats['score_tile_bytes_max'],int(tile.nbytes))
            stats['score_count']+=tile.size
            t=time.perf_counter()
            for row in range(rows):
                ci,cs=_select(tile[row],ids[b:b+item_batch],width,stats)
                bi,bs=best[row]
                best[row]=_select(np.concatenate((bs,cs)),np.concatenate((bi,ci)),width,stats)
            stats['selection_merge_seconds']+=time.perf_counter()-t
            del tile
        t=time.perf_counter()
        for row,(bi,bs) in enumerate(best):
            order=np.lexsort((bi,-bs)); out_ids[a+row]=bi[order]; out_scores[a+row]=bs[order]
        stats['final_sort_output_seconds']+=time.perf_counter()-t
    stats['total_seconds']=time.perf_counter()-started
    stats['throughput_scores_per_second']=stats['score_count']/stats['total_seconds'] if stats['total_seconds'] else None
    return out_ids,out_scores,stats

NUMERIC_MODULE_SHA256='1aa393b9f353f96f8f235048f4b63a4bf96daac54089bbdfb22d093d4653a736'
EVALUATION_GAINS={'view':1,'cart':7,'purchase':10}
def utc(): return datetime.now(timezone.utc).isoformat()

def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

class RSSSampler:
    """Sample this Python driver's RSS only; not a whole-cluster peak."""
    def __init__(self):
        self.interval_seconds=.02; self.samples=[]; self.stop_event=threading.Event(); self.process=None; self.error=None
        try:
            import psutil
            self.process=psutil.Process()
        except Exception as e: self.error=str(e)
    def sample(self):
        if self.process is not None:
            try: self.samples.append((time.perf_counter(),int(self.process.memory_info().rss)))
            except Exception as e: self.error=str(e); self.process=None
    def loop(self):
        while not self.stop_event.wait(self.interval_seconds): self.sample()
    def __enter__(self):
        self.sample(); self.thread=threading.Thread(target=self.loop,daemon=True); self.thread.start(); return self
    def __exit__(self,*args):
        self.stop_event.set(); self.thread.join(); self.sample()
    def report(self):
        return {'method':'psutil sampled Python-driver RSS, not measured instantaneous peak or whole-cluster RAM' if self.samples else 'unavailable; array nbytes lower bound only',
                'requested_sample_interval_seconds':self.interval_seconds,'sample_count':len(self.samples),
                'sampled_peak_rss_bytes':max((v for _,v in self.samples),default=None),
                'start_rss_bytes':self.samples[0][1] if self.samples else None,'end_rss_bytes':self.samples[-1][1] if self.samples else None,
                'max_observed_sample_gap_seconds':max((b[0]-a[0] for a,b in zip(self.samples,self.samples[1:])),default=None),'unavailable_reason':self.error}

def user_metrics(recommendations, targets, k):
    """Binary relevance, fixed-k precision, AP denominator min(k, |targets|)."""
    if len(recommendations) != len(set(recommendations)):
        raise ValueError('Duplicate recommendation IDs')
    targets=set(targets)
    if not targets:
        raise ValueError('No positives: undefined macro denominator')
    hits=0; ap=0.0; dcg=0.0; rr=0.0
    for rank, item in enumerate(recommendations[:k], 1):
        if item in targets:
            hits += 1; ap += hits/rank; dcg += 1/math.log2(rank+1)
            if rr == 0: rr=1/rank
    ideal=sum(1/math.log2(i+1) for i in range(1,min(k,len(targets))+1))
    return dict(precision=hits/k, recall=hits/len(targets), ndcg=dcg/ideal,
                map=ap/min(k,len(targets)),hit_rate=float(hits>0),mrr=rr)

def summarize_rankings(recs, targets, ks):
    if not targets:
        raise ValueError('No purchase-positive users')
    for uid in targets:
        if uid not in recs or len(recs[uid]) < max(ks):
            raise ValueError('Missing or underfilled recommendation list')
    result={}
    for k in ks:
        totals={key:0.0 for key in ('precision','recall','ndcg','map','hit_rate','mrr')}
        for uid, relevant in targets.items():
            for key, value in user_metrics(recs.get(uid,[]),relevant,k).items():
                totals[key] += value
        result[str(k)]={key:value/len(targets) for key,value in totals.items()}
        result[str(k)]['evaluated_users']=len(targets)
    return result

def build_outcomes(full):
    full = {event: full[event] for event in EVENTS}
    grades = {}
    for event in EVENTS:
        for u, items in full[event].items():
            user_grades = grades.setdefault(u, {})
            for item in items:
                user_grades[item] = max(user_grades.get(item, 0), EVALUATION_GAINS[event])
    full['any_interaction'] = {u: set(items) for u, items in grades.items()}
    return full, grades

def known_outcomes(full, train_items):
    return {event: {u: hits for u, items in targets.items() if (hits := items & train_items)}
            for event, targets in full.items()}

def graded_ndcg(recs, gains, k):
    dcg = sum(gains.get(item, 0)/math.log2(rank+1) for rank, item in enumerate(recs[:k], 1))
    ideal = sum(gain/math.log2(rank+1) for rank, gain in enumerate(sorted(gains.values(), reverse=True)[:k], 1))
    return dcg/ideal

def binary_panels(recs, full, known, ks):
    result = {event: {panel: summarize_rankings(recs, targets, ks) if targets else None
                      for panel, targets in [('full_targets', full[event]), ('known_targets', known[event])]}
              for event in full}
    # Only defined metrics: fixed-K precision, any-hit, first-hit RR. No-target = zero.
    purchases = result['purchase']['full_targets']
    result['purchase_fixed'] = {str(k): dict(evaluated_users=len(recs),
        **{m: purchases[str(k)][m]*len(full['purchase'])/len(recs) if purchases else 0.0
           for m in ('precision','hit_rate','mrr')}) for k in ks}
    return result

def outcome_fixture():
    full, grades = build_outcomes({'view': {1: {11, 12}}, 'cart': {1: {12}}, 'purchase': {1: {12, 13}, 2: {14}}})
    assert grades == {1: {11: 1, 12: 10, 13: 10}, 2: {14: 10}}
    assert full['view'][1] & full['cart'][1] & full['purchase'][1] == {12}
    assert full['any_interaction'][1] == {11, 12, 13}
    known = known_outcomes(full, {11, 12})
    assert known['purchase'] == {1: {12}}
    assert known_outcomes(full, {99})['purchase'] == {}
    assert graded_ndcg([12, 13], grades[1], 2) == 1
    assert math.isclose(graded_ndcg([11, 12], grades[1], 1), .1)
    assert graded_ndcg([99], grades[1], 1) == 0
    assert graded_ndcg([11, 99], {11: 1, 12: 1}, 2) == user_metrics([11, 99], {11, 12}, 2)['ndcg']

def write_artifact(name,value):
    raw=json.dumps(value,separators=(',',':'),allow_nan=False).encode('utf-8')
    assert len(raw)<9_000_000, 'Shard too large for workspace export; refuse truncation'
    path=ARTIFACT_DIR+'/'+name
    with open(path,'wb') as f: f.write(raw)
    with open(path,'rb') as f: assert f.read()==raw, 'Artifact readback mismatch'
    return {'path':path,'name':name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'readback_verified':True}
def prepare_strengths(train, c):
    from pyspark.sql import functions as F
    cutoff=F.lit(c['split']['train_end_utc']).cast('timestamp')
    if train.where(F.col('event_time') >= cutoff).limit(1).count():
        raise ValueError('Training event at/after cutoff; no clipping/future features')
    weights=F.create_map(*[F.lit(v) for pair in c['preprocessing']['event_type_weights'].items() for v in pair])
    factors=F.create_map(*[F.lit(v) for pair in c['preprocessing']['recency']['daily_retention_factor'].items() for v in pair])
    ages=(F.unix_micros(cutoff)-F.unix_micros(F.col('event_time')))/F.lit(86400000000.0)
    contributions=train.withColumn('contribution',weights[F.col('event_type')]*F.pow(factors[F.col('event_type')],ages))
    return contributions.groupBy('user_id','product_id').agg(
        F.sum('contribution').alias('raw_strength'),
        *[F.sum(F.when(F.col('event_type')==t,1).otherwise(0)).alias(t+'_count') for t in ('view','cart','purchase')]
    ).withColumn('interaction_strength', F.col('raw_strength') if c['preprocessing']['compression']['method']=='none' else F.sqrt(F.col('raw_strength')) if c['preprocessing']['compression']['method']=='sqrt' else F.log1p(F.col('raw_strength')))
"""Embedded production evaluation helpers. No Spark actions on import."""
EVENTS=('view','cart','purchase')
GROUPS=('previously_purchased','previously_interacted_never_purchased','new_to_customer_known_catalog','unknown_catalog')
METRICS=('precision','recall','hit_rate','ndcg','map','mrr')
KS=(5,10,20)

def history_group(item,h,catalog):
    if item not in catalog:return 'unknown_catalog'
    if item in h['purchased']:return 'previously_purchased'
    if item in h['seen']:return 'previously_interacted_never_purchased'
    return 'new_to_customer_known_catalog'

def binary_cell(recs,targets,k):
    targets=set(targets);hits=0;ap=0.;dcg=0.;rr=0.
    for rank,item in enumerate(recs[:k],1):
        if item in targets:
            hits+=1;ap+=hits/rank;dcg+=1/math.log2(rank+1)
            if not rr:rr=1/rank
    ideal=math.fsum(1/math.log2(r+1) for r in range(1,min(k,len(targets))+1))
    return dict(precision=hits/k,recall=hits/len(targets) if targets else None,
        hit_rate=float(hits>0),ndcg=dcg/ideal if ideal else None,
        map=ap/min(k,len(targets)) if targets else None,mrr=rr)

def evaluate_extended(recs,by_event,history,catalog):
    full={e:{u:set(t) for u,t in by_event[e].items()} for e in EVENTS}
    grades={u:{} for u in recs}
    for e,g in zip(EVENTS,(1,7,10)):
        for u,ts in full[e].items():
            for p in ts:grades[u][p]=max(grades[u].get(p,0),g)
    full['any_interaction']={u:set(g) for u,g in grades.items()}
    users=set(recs);purchasers={u for u,ts in full['purchase'].items() if ts}
    repeats={u for u in purchasers if full['purchase'][u] & history[u]['purchased']}
    segments={'all':sorted(users),'nonpurchasers':sorted(users-purchasers),'purchasers':sorted(purchasers),'repeat_purchasers':sorted(repeats)}
    assert set(segments['nonpurchasers']).isdisjoint(purchasers)
    assert set(segments['nonpurchasers'])|purchasers==users
    assert repeats<=purchasers
    panels={};graded={};mix={};group_counts={}
    for action,targets in full.items():
        classified={u:{p:history_group(p,history[u],catalog) for p in targets.get(u,())} for u in users}
        partitions={g:{u:{p for p,v in classified[u].items() if v==g} for u in users} for g in GROUPS}
        for u in users:
            assert sum(len(partitions[g][u]) for g in GROUPS)==len(targets.get(u,()))
        variants={'all':{u:targets.get(u,set()) for u in users},'known_catalog':{u:targets.get(u,set()) & catalog for u in users},**partitions}
        for group,tsets in variants.items():
            cells={u:{str(k):binary_cell(recs[u],tsets[u],k) for k in KS} for u in users}
            for segment,ids in segments.items():
                positive=[u for u in ids if tsets[u]]
                group_counts[segment+'/'+action+'/'+group]={'target_pairs':sum(len(tsets[u]) for u in ids),'positive_users':len(positive),'no_target_users':len(ids)-len(positive)}
                for policy,pop in [('fixed',ids),('positive',positive)]:
                    denom={m:len(positive) if m in ('recall','map','ndcg') else len(pop) for m in METRICS}
                    at_k={str(k):{m:math.fsum(cells[u][str(k)][m] for u in pop if cells[u][str(k)][m] is not None)/denom[m] if denom[m] else None for m in METRICS} for k in KS}
                    panels['/'.join((segment,action,group,policy))]={'population_users':len(ids),'evaluated_users':len(pop),'positive_users':len(positive),'no_target_users':len(ids)-len(positive),'target_pairs':sum(len(tsets[u]) for u in ids),'metric_denominators':denom,'at_k':at_k}
    for segment,ids in segments.items():
        for group in ('all','known_catalog',*GROUPS):
            vals={str(k):[] for k in KS};pairs=0;positive=0
            for u in ids:
                gs={p:g for p,g in grades[u].items() if group=='all' or (group=='known_catalog' and p in catalog) or history_group(p,history[u],catalog)==group}
                pairs+=len(gs)
                if not gs:continue
                positive+=1
                for k in KS:
                    ideal=math.fsum(g/math.log2(r+1) for r,g in enumerate(sorted(gs.values(),reverse=True)[:k],1))
                    score=math.fsum(gs.get(p,0)/math.log2(r+1) for r,p in enumerate(recs[u][:k],1))
                    vals[str(k)].append(score/ideal)
            graded[segment+'/'+group]={'population_users':len(ids),'positive_users':positive,'no_target_users':len(ids)-positive,'target_pairs':pairs,'at_k':{k:math.fsum(v)/len(v) if v else None for k,v in vals.items()}}
        mix[segment]={}
        for k in KS:
            counts={g:0 for g in GROUPS};unique=set()
            for u in ids:
                for p in recs[u][:k]:counts[history_group(p,history[u],catalog)]+=1;unique.add(p)
            mix[segment][str(k)]={'recommendations':len(ids)*k,'groups':counts,'unique_recommended_items':len(unique),'catalog_fraction':len(unique)/len(catalog) if catalog else None}
    return {'segments':segments,'segment_counts':{s:len(ids) for s,ids in segments.items()},'segment_overlap':{'repeat_is_subset_of_purchasers':True,'repeat_with_mixed_purchase_target_groups':sum(len({history_group(p,history[u],catalog) for p in full['purchase'][u]})>1 for u in repeats)},'panels':panels,'graded_ndcg':graded,'recommendation_mix':mix,'target_coverage':group_counts,'primary_display_panel':'all/any_interaction/all/fixed','selection_metric':None,'winner':None}

"""Actual production helper fixtures, run on serverless before any requested fit."""
def collect_history(train,active_ids):
    from pyspark.sql import functions as F
    rows=train.where(F.col('user_id').isin(list(active_ids))).groupBy('user_id').agg(F.collect_set('product_id').alias('seen'),F.collect_set(F.when(F.col('event_type')=='purchase',F.col('product_id'))).alias('purchased')).collect()
    return {r.user_id:{'seen':set(r.seen),'purchased':set(r.purchased)} for r in rows}

def collect_outcomes(holdout):
    from pyspark.sql import functions as F
    rows=holdout.groupBy('event_type','user_id').agg(F.collect_set('product_id').alias('targets'),F.count('*').alias('events')).collect()
    by_event={e:{} for e in EVENTS};counts={e:0 for e in EVENTS}
    for row in rows:
        by_event[row.event_type][row.user_id]=set(row.targets);counts[row.event_type]+=row.events
    return by_event,counts

def spark_fixture_gate(spark):
    from pyspark.sql import functions as F
    spark.conf.set('spark.sql.session.timeZone','UTC')
    ref=datetime(2020,3,8,9,2,43)
    events=[(1,11,'view',ref-timedelta(days=4)),(1,11,'cart',ref-timedelta(days=3)),(1,12,'purchase',ref-timedelta(days=3)),(1,12,'purchase',ref-timedelta(days=7)),(2,13,'view',ref-timedelta(microseconds=1))]
    train=spark.createDataFrame(events,'user_id LONG,product_id LONG,event_type STRING,event_time TIMESTAMP')
    checked=[]
    for trial in PROPOSAL['trials']:
        got={(r.user_id,r.product_id):r.asDict() for r in prepare_strengths(train,trial_config(trial)).collect()}
        exact=trial['purchase_half_life_exact'];half=exact['numerator']/exact['denominator']
        raw={(1,11):trial['event_weights']['view']*2**(-4)+trial['event_weights']['cart']*2**(-3),(1,12):10*(2**(-3/half)+2**(-7/half)),(2,13):2**(-(1/86400000000))}
        for pair,value in raw.items():
            expected=value if trial['compression']=='none' else math.sqrt(value) if trial['compression']=='sqrt' else math.log1p(value)
            assert math.isclose(got[pair]['interaction_strength'],expected,rel_tol=2e-12,abs_tol=1e-14),(trial['trial_id'],pair,got[pair],expected)
            assert math.isclose(got[pair]['raw_strength'],value,rel_tol=2e-12)
        checked.append(trial['trial_id'])
    boundary=spark.createDataFrame([(1,11,'view',ref)],train.schema)
    try:prepare_strengths(boundary,trial_config(PROPOSAL['trials'][0]));raise AssertionError('cutoff guard')
    except ValueError:pass
    history=collect_history(train,{1,2})
    assert history=={1:{'seen':{11,12},'purchased':{12}},2:{'seen':{13},'purchased':set()}}
    held=spark.createDataFrame([(1,11,'view',ref),(1,11,'view',ref),(1,12,'purchase',ref),(1,99,'purchase',ref),(2,13,'cart',ref)],train.schema)
    full,counts=collect_outcomes(held)
    assert counts=={'view':2,'cart':1,'purchase':2}
    assert full=={'view':{1:{11}},'cart':{2:{13}},'purchase':{1:{12,99}}}
    recs={1:list(range(11,31)),2:list(range(11,31))}
    out=evaluate_extended(recs,full,history,set(range(11,31)))
    assert out['segments']=={'all':[1,2],'nonpurchasers':[2],'purchasers':[1],'repeat_purchasers':[1]}
    assert out['panels']['nonpurchasers/purchase/all/fixed']['at_k']['5']==dict(precision=0.,recall=None,hit_rate=0.,ndcg=None,map=None,mrr=0.)
    assert out['panels']['all/purchase/unknown_catalog/positive']['at_k']['20']['recall']==0
    assert out['panels']['all/purchase/previously_purchased/positive']['at_k']['5']['mrr']==.5
    assert out['panels']['nonpurchasers/purchase/all/positive']['evaluated_users']==0
    for rank in (10,20):
        u=np.array([[1.]*rank,[0.]*rank],dtype=np.float32)
        v=np.array([[1.]*rank]*4,dtype=np.float32);ids=np.array([50,20,10,30],dtype=np.int64)
        ni,ns,stats=batched_topk(u,v,ids,k=3,user_batch=1,item_batch=2)
        expected=[[int(ids[j]) for j in sorted(range(len(ids)),key=lambda j:(-float(np.dot(row,v[j])),int(ids[j])))[:3]] for row in u]
        assert ni.tolist()==expected
        factor_matrix([(1,[1.]*rank)],rank,[1])
    return {'status':'passed','trial_ids':checked,'production_strength_helpers':18,'spark_targets_and_history':'passed','metric_empty_and_repeat_partitions':'passed','factor_ranks':[10,20],'full_data_fits':0,'spark_version':spark.version,'numpy_version':np.__version__}


def validate_config(c):
    expected=trial_config(next(t for t in PROPOSAL['trials'] if t['trial_id']==c['experiment_id']))
    assert c==expected
    assert not RUN_POPULARITY_BASELINE

def run_experiment(spark,c):
    from pyspark.sql import functions as F
    from pyspark.ml.recommendation import ALS
    started=time.perf_counter(); stage_started=started
    result={'experiment_id':c['experiment_id'],'status':'running','stage':'preparing','started_at_utc':utc(),
        'configuration_sha256':digest(c),'numeric_module_sha256':NUMERIC_MODULE_SHA256,
        'source_table_writes':0,'model_persisted':False,'full_fit_count':0,
        'full_data_fit_attempted':False,'full_data_fit_completed':False,'metrics':None,
        'popularity_baseline':'deferred_by_user_not_computed',
        'evaluation_role':'development_holdout_not_untouched_final_test',
        'limitations':['Future-selected January-March recurring-buyer cohort','Holdout explored during earlier development','Scores are rankings, not calibrated purchase probabilities'],
        'metric_definitions':{'precision':'hits/K','recall':'hits/number of distinct target products',
            'ndcg':'sum(hit_rank/log2(rank+1))/sum(1/log2(rank+1) for rank=1..min(K,number_targets))',
            'map':'mean over users of sum(precision_at_hit_rank)/min(K,number_targets)',
            'hit_rate':'mean(any hit in first K)','mrr':'mean(1/first hit rank; zero when no hit)',
            'full_targets_denominator':'all users with an observed positive for that outcome, including unknown items',
            'known_targets_denominator':'conditional on named outcome and a positive target in fitted catalog',
            'graded_ndcg':'linear gain 1/7/10; strongest observed action per user/product, ideal includes unseen items',
            'fixed_purchase':'all holdout-active users, no-target counts as zero for precision, hit rate, MRR only'},
        'unavailable_metrics':{'auc':'No approved negative population','accuracy_f1':'No classification threshold or negative population','rmse_mae':'Implicit scores are not purchase probabilities or explicit ratings','training_loss':'No per-iteration objective history exposed'},
        'timings':{},'timeline':[],'artifact_manifest':[]}
    def progress(**extra):
        write_artifact('progress.json',{'experiment_id':c['experiment_id'],'stage':result['stage'],'status':result['status'],'updated_at_utc':utc(),**extra})
    def stage(name):
        nonlocal stage_started
        now=time.perf_counter()
        if result['timeline']:
            result['timeline'][-1].update(seconds=now-stage_started,end_utc=utc())
        result['stage']=name;stage_started=now
        result['timeline'].append({'stage':name,'begin_utc':utc()})
        progress()
    try:
        validate_config(c)
        stage('runtime_and_workspace_compatibility')
        result['numpy_version']=np.__version__;result['python_version']=platform.python_version();result['spark_version']=spark.version
        assert spark.version=='4.2.0'
        try:
            from threadpoolctl import threadpool_info
            result['threadpool_info']=threadpool_info()
        except Exception as e: result['threadpool_info_unavailable']=str(e)
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):np.show_config()
        result['numpy_blas_build_configuration']=buf.getvalue()
        spark.conf.set('spark.sql.session.timeZone','UTC')
        estimator=ALS(userCol='user_id',itemCol='product_id',ratingCol='interaction_strength',**c['als']['parameters'])
        effective={p.name:v for p,v in estimator.extractParamMap().items()}
        for key,value in c['als']['parameters'].items():assert effective[key]==value
        result['effective_als_parameters']=effective;result['actual_runtime_seed']=estimator.getSeed()
        result['seed_note']='Explicit replay of captured runtime seed -7777456287253977377, implementation substitution not tuning; original requested seed unset preserved in als_001.'
        result['strength_fixture']='separate_frozen_deployment_fixture_gate_before_batch_no_extra_ALS_fit'
        stage('frozen_source_preparation');t=time.perf_counter()
        events=spark.read.format('delta').option('versionAsOf',1).table(c['data']['source_table']).select('user_id','product_id','event_type','event_time')
        cutoff=F.lit(c['split']['train_end_utc']).cast('timestamp')
        bad=F.col('event_time').isNull()|F.col('event_type').isNull()|~F.col('event_type').isin('view','cart','purchase')
        for name in ('user_id','product_id'):
            assert events.schema[name].dataType.simpleString() in ('bigint','int')
            bad=bad|F.col(name).isNull()|~F.col(name).between(-2147483648,2147483647)
        bad=bad|(F.col('event_time')<F.lit(c['data']['observation_start_utc']).cast('timestamp'))|(F.col('event_time')>=F.lit(c['data']['observation_end_exclusive_utc']).cast('timestamp'))
        assert not events.where(bad).limit(1).count(),'Invalid IDs, event type or time: no silent loss'
        assert not events.where(F.to_date('event_time')==F.lit('2020-01-02').cast('date')).limit(1).count()
        counts=events.agg(F.count('*').alias('total'),F.countDistinct('user_id').alias('users'),F.sum(F.when(F.col('event_time')<cutoff,1).otherwise(0)).alias('training_events')).first().asDict()
        counts['holdout_events']=counts['total']-counts['training_events']
        assert (counts['total'],counts['users'],counts['training_events'],counts['holdout_events'])==(7734928,39898,6187944,1546984)
        result['source_counts']=counts;result['source_snapshot']=c['data']
        train=events.where(F.col('event_time')<cutoff);holdout=events.where(F.col('event_time')>=cutoff)
        pairs=prepare_strengths(train,c)
        strength=pairs.agg(F.count('*').alias('matrix_rows'),F.countDistinct('user_id').alias('training_users'),F.countDistinct('product_id').alias('training_items'),
            F.min('interaction_strength').alias('min_strength'),F.max('interaction_strength').alias('max_strength'),F.avg('interaction_strength').alias('mean_strength'),
            F.sum(F.when(F.col('interaction_strength')<=0,1).otherwise(0)).alias('nonpositive_strength'),
            F.sum(F.when(F.col('interaction_strength').isNull()|F.isnan('interaction_strength')|(F.abs(F.col('interaction_strength'))==float('inf')),1).otherwise(0)).alias('nonfinite_strength'),
            *[F.sum(e+'_count').alias(e+'_events') for e in ('view','cart','purchase')]).first().asDict()
        assert (strength['matrix_rows'],strength['training_users'],strength['training_items'])==(2290624,39898,175403)
        assert strength['nonpositive_strength']==strength['nonfinite_strength']==0
        assert sum(strength[e+'_events'] for e in ('view','cart','purchase'))==counts['training_events']
        result['training_matrix']=strength
        train_users={r.user_id for r in pairs.select('user_id').distinct().collect()}
        train_items={r.product_id for r in pairs.select('product_id').distinct().collect()}
        by_event,event_counts=collect_outcomes(holdout)
        full,grades=build_outcomes(by_event)
        known=known_outcomes(full,train_items)
        active_ids=set(full['any_interaction'])
        assert len(active_ids)==34848 and active_ids<=train_users
        assert sum(event_counts.values())==counts['holdout_events']
        assert len(full['purchase'])==29945 and len(known['purchase'])==29715
        history=collect_history(train,active_ids)
        assert set(history)==active_ids
        result['outcome_coverage']={}
        for event,targets in full.items():
            pairs_count=sum(map(len,targets.values()));known_count=sum(map(len,known[event].values()))
            items=set().union(*targets.values())
            result['outcome_coverage'][event]={'positive_users':len(targets),'no_target_users':len(active_ids)-len(targets),
                'known_target_positive_users':len(known[event]),'unknown_only_users':len(targets)-len(known[event]),
                'full_pairs':pairs_count,'known_pairs':known_count,'unknown_pairs':pairs_count-known_count,
                'unique_items':len(items),'known_unique_items':len(items & train_items),'unknown_unique_items':len(items-train_items),
                'pair_coverage':known_count/pairs_count,'raw_events':event_counts.get(event,sum(event_counts.values()))}
        result['coverage']={'holdout_active_users':len(active_ids),'known_holdout_active_users':len(active_ids),
            'unknown_holdout_active_users':0,'candidate_items':len(train_items),'seen_pairs_excluded':0,'negative_sampling':False,'catalog_pruning':False}
        result['timings']['preparation_seconds']=time.perf_counter()-t
        stage('full_data_fit');result['full_data_fit_attempted']=True;result['full_fit_count']=1;result['full_data_fit_started_at_utc']=utc();t=time.perf_counter()
        projection=pairs.selectExpr('CAST(user_id AS INT) user_id','CAST(product_id AS INT) product_id','interaction_strength')
        model=estimator.fit(projection)  # ONE fit; no compatibility fit, sweep or retries.
        result['timings']['fit_seconds']=time.perf_counter()-t;result['full_data_fit_completed']=True;result['model_uid']=model.uid
        stage('factor_extraction_and_validation')
        with RSSSampler() as extraction_rss:
            t=time.perf_counter();urows=model.userFactors.collect();vrows=model.itemFactors.collect()
            result['timings']['factor_collect_seconds']=time.perf_counter()-t
            assert len(urows)==len(train_users) and len(vrows)==len(train_items)
            t=time.perf_counter()
            uids,U=factor_matrix([(r.id,r.features) for r in urows],c['als']['parameters']['rank'],sorted(train_users))
            vids,V=factor_matrix([(r.id,r.features) for r in vrows],c['als']['parameters']['rank'],sorted(train_items))
            result['timings']['matrix_construction_seconds']=time.perf_counter()-t
            del urows,vrows
        result['factor_extraction_memory']=extraction_rss.report()
        result['factor_counts']={'users':len(U),'items':len(V)}
        result['factors']={'user_shape':list(U.shape),'item_shape':list(V.shape),'factor_array_bytes':int(U.nbytes+V.nbytes),'id_array_bytes':int(uids.nbytes+vids.nbytes),
            'user_factors_sha256':hashlib.sha256(U.astype('<f4',copy=False).tobytes()).hexdigest(),'item_factors_sha256':hashlib.sha256(V.astype('<f4',copy=False).tobytes()).hexdigest(),
            'all_rows_rank_finite_unique_and_exact_training_coverage_verified':True}
        stage('full_holdout_numpy_top20');t=time.perf_counter()
        selected=np.array(sorted(active_ids),dtype=np.int64)
        indices=np.searchsorted(uids,selected);assert np.array_equal(uids[indices],selected)
        topids=np.empty((len(selected),20),dtype=np.int64);scores=np.empty((len(selected),20),dtype=np.float32)
        aggregate={'score_count':0,'matmul_seconds':0.,'selection_merge_seconds':0.,'final_sort_output_seconds':0.,'total_seconds':0.,'score_tile_bytes_max':0,'selection_arrays_bytes_max':0}
        with RSSSampler() as scoring_rss:
            for a in range(0,len(selected),5120):
                b=min(a+5120,len(selected))
                ni,ns,stats=batched_topk(U[indices[a:b]],V,vids,k=20,user_batch=128,item_batch=32768)
                assert ni.shape==(b-a,20) and np.isfinite(ns).all()
                assert stats['score_count']==(b-a)*len(V)
                topids[a:b]=ni;scores[a:b]=ns
                for key in aggregate:
                    aggregate[key]=max(aggregate[key],stats[key]) if key.endswith('_max') else aggregate[key]+stats[key]
                progress(processed_users=b,total_users=len(selected),sampled_driver_rss_bytes=scoring_rss.samples[-1][1] if scoring_rss.samples else None)
        result['timings']['recommendation_seconds']=time.perf_counter()-t
        result['scoring_driver_memory']=scoring_rss.report();result['scoring']=aggregate
        assert aggregate['score_count']==len(selected)*len(V)
        assert topids.shape==(34848,20) and np.isfinite(scores).all()
        recommendations={int(u):topids[i].tolist() for i,u in enumerate(selected)}
        assert set(recommendations)==active_ids
        for i,u in enumerate(selected):
            ids=recommendations[int(u)];sc=scores[i].tolist()
            assert len(ids)==len(set(ids))==20 and set(ids)<=train_items
            assert list(zip(sc,ids))==sorted(zip(sc,ids),key=lambda p:(-p[0],p[1]))
        result['coverage'].update(recommended_users=len(recommendations),user_coverage_fraction=len(recommendations)/len(active_ids),recommendation_rows=int(topids.size),
            recommendation_list_length_distribution={'20':len(recommendations)},empty_lists=0,duplicate_recommendations=0,wrong_item_ids=0,
            finite_recommendation_scores=int(scores.size),nonfinite_recommendation_scores=0,finite_recommendation_score_fraction=1.)
        result['coverage']['catalog_coverage_at_k']={str(k):{'recommended_unique_items':len(np.unique(topids[:,:k])),'fraction':len(np.unique(topids[:,:k]))/len(V)} for k in c['evaluation']['k']}
        result['coverage']['recommended_unique_items']=len(np.unique(topids));result['coverage']['catalog_coverage_at_20']=len(np.unique(topids))/len(V)
        purchasers={u for u,ts in by_event['purchase'].items() if ts}
        repeats={u for u in purchasers if by_event['purchase'][u] & history[u]['purchased']}
        shard_segments={'all':active_ids,'nonpurchasers':active_ids-purchasers,'purchasers':purchasers,'repeat_purchasers':repeats}
        result['handoff_protocol']='predictions_ready_v1'
        result['metrics']=None
        result['extended_evaluation']=None
        result['timings']['evaluation_seconds']=0.0
        result['evaluation_location']='deterministic_local_worker_pending'
        stage('saving_complete_recommendations_and_event_targets');t=time.perf_counter()
        for a in range(0,len(selected),250):
            b=min(a+250,len(selected));users=selected[a:b].tolist()
            payload={'user_ids':users,'product_ids':topids[a:b].tolist(),'scores':scores[a:b].tolist(),
                     'targets':{event:[sorted(full[event].get(u,())) for u in users] for event in EVENTS},
                     'train_history':{kind:[sorted(history[u][kind]) for u in users] for kind in ('seen','purchased')},
                     'target_groups':{event:[{str(p):history_group(p,history[u],train_items) for p in sorted(full[event].get(u,()))} for u in users] for event in EVENTS},
                     'segments':{segment:[u in members for u in users] for segment,members in shard_segments.items()}}
            receipt=write_artifact('recommendations_%05d_%05d.json'%(a,b),payload)
            receipt.update(user_count=b-a,recommendation_rows=(b-a)*20,first_user_id=users[0],last_user_id=users[-1])
            result['artifact_manifest'].append(receipt)
        result['catalog_ids_artifact']=write_artifact('fitted_ids.json',{'item_ids':vids.tolist(),'user_ids':uids.tolist()})
        result['artifact_manifest_receipt']=write_artifact('artifact_manifest.json',result['artifact_manifest'])
        result['timings']['artifact_output_write_seconds']=time.perf_counter()-t
        assert sum(x['user_count'] for x in result['artifact_manifest'])==len(active_ids)
        assert sum(x['recommendation_rows'] for x in result['artifact_manifest'])==len(active_ids)*20
        result['status']='completed';stage('completed')
    except Exception as error:
        result.update(status='blocked',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
    result['completed_at_utc']=utc();result['notebook_wall_seconds']=time.perf_counter()-started
    if result['timeline']:result['timeline'][-1].update(seconds=time.perf_counter()-stage_started,end_utc=utc())
    result['timing_notes']='Action wall times, not CPU time; no cache/persist. Lazy Spark may recompute preparation. Fit/factor/TopK/metrics/output measured separately; notebook wall includes other checks. Queue/startup reported separately.'
    result['memory_notes']='Sampled Python-driver RSS only; requested 20ms interval and actual gaps saved; not instantaneous peak or whole-cluster RAM. No full 34848x175403 score matrix.'
    try:
        result_receipt=write_artifact('result.json',result)
        progress()
        if result['status']=='completed':
            ready={'protocol':'predictions_ready_v1','experiment_id':c['experiment_id'],'full_fit_count':1,'saved_at_utc':utc(),'result':result_receipt,'inputs':result['artifact_manifest']+[result['catalog_ids_artifact'],result['artifact_manifest_receipt']],'users':len(active_ids),'recommendation_rows':len(active_ids)*20,'metrics_calculated_remotely':False}
            write_artifact('prediction_ready.json',ready)
    except Exception as error:
        result.update(status='blocked',artifact_finalization_error=str(error),artifact_finalization_traceback=traceback.format_exc())
    return result

# COMMAND ----------
if 'dbutils' in globals() and 'spark' in globals():
    dbutils.widgets.text('run_mode','disabled')
    dbutils.widgets.text('trial_id','')
    dbutils.widgets.text('artifact_dir','')
    mode=dbutils.widgets.get('run_mode')
    if mode=='trial':
        ARTIFACT_DIR=dbutils.widgets.get('artifact_dir')
        assert ARTIFACT_DIR.startswith('/Workspace/Users/<your-user>/customer_behavior_models/als_structured_search_18_prediction_inputs_v1/')
        if mode=='fixture':
            outcome=spark_fixture_gate(spark)
            write_artifact('fixture_result.json',outcome)
        else:
            chosen=next(t for t in PROPOSAL['trials'] if t['trial_id']==dbutils.widgets.get('trial_id'))
            outcome=run_experiment(spark,trial_config(chosen))
            if outcome['status']!='completed':raise RuntimeError(json.dumps(outcome,allow_nan=False))
        dbutils.notebook.exit(json.dumps(outcome,allow_nan=False))
