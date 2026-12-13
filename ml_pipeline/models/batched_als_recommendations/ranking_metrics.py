import math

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
