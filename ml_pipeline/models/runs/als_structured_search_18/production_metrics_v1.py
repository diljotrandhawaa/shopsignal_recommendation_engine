# Exact production metric helpers extracted from frozen original, not verifier.
import math

EVALUATION_GAINS={'view':1,'cart':7,'purchase':10}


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

