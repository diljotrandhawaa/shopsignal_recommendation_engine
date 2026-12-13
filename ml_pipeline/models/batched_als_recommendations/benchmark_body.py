"""Notebook orchestration body; generator embeds the exact tested numeric module.
Imported locally without running Spark; execution is explicit at notebook bottom.
"""
import contextlib, io, json, math, os, platform, threading, time, traceback, hashlib
from datetime import datetime, timezone

ARTIFACT_DIR='/Workspace/Users/<your-user>/customer_behavior_models/als_batched_topk_001_artifacts'
RTOL=1e-5
ATOL=1e-6

def utc(): return datetime.now(timezone.utc).isoformat()
def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

class Evidence:
    def __init__(self,result):
        self.result=result; self.supported=None; self.started=time.perf_counter(); self.stage_started=self.started
    def artifact(self,name,value):
        text=json.dumps(value,separators=(',',':'),allow_nan=False)
        try:
            path=ARTIFACT_DIR+'/'+name
            with open(path,'w',encoding='utf-8') as f: f.write(text)
            with open(path,encoding='utf-8') as f: reread=f.read()
            assert reread==text
            self.supported=True
            return {'path':path,'sha256':hashlib.sha256(text.encode()).hexdigest(),'bytes':len(text.encode()),'readback_verified':True}
        except Exception as e:
            self.supported=False
            self.result['workspace_artifact_error']=str(e)[:500]
            return {'supported':False,'error':str(e)[:500],'sha256':hashlib.sha256(text.encode()).hexdigest()}
    def stage(self,name):
        now=time.perf_counter()
        if self.result.get('timeline'): self.result['timeline'][-1].update(end_utc=utc(),end_monotonic=now,seconds=now-self.stage_started)
        self.stage_started=now
        self.result['stage']=name
        self.result.setdefault('timeline',[]).append({'stage':name,'begin_utc':utc(),'begin_monotonic':now})
        print('ALS_BATCH_STAGE '+json.dumps({'stage':name,'utc':utc()}),flush=True)
        self.artifact('progress.json',self.result)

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

def pack(users,ids,scores):
    return {'user_ids':[int(u) for u in users],'product_ids':ids.tolist(),'scores':scores.tolist()}

def compare_outputs(users,nids,nscores,sids,sscores):
    """Strict order/ID equality independent of the declared approximate score gate."""
    matching=np.all(nids==sids,axis=1)
    delta=np.abs(nscores.astype(np.float64)-sscores.astype(np.float64))
    close=np.isclose(nscores,sscores,rtol=RTOL,atol=ATOL)
    relative=delta/np.maximum(np.abs(sscores.astype(np.float64)),np.finfo(np.float32).tiny)
    mismatches=[]
    for row in np.flatnonzero(~matching):
        mismatches.append({'user_id':int(users[row]),'overlap_count':len(set(nids[row].tolist())&set(sids[row].tolist())),
            'rank_mismatch_positions_1based':(np.flatnonzero(nids[row]!=sids[row])+1).tolist(),
            'numpy_ids':nids[row].tolist(),'spark_ids':sids[row].tolist(),'numpy_scores':nscores[row].tolist(),'spark_scores':sscores[row].tolist()})
    return {'exact_id_order_match':bool(matching.all()),'mismatching_users':int((~matching).sum()),'mismatches':mismatches,
        'rank_aligned_score_tolerance_violations':int((~close).sum()),'max_rank_aligned_absolute_error':float(delta.max(initial=0)),
        'max_rank_aligned_relative_error':float(relative.max(initial=0)),'rtol':RTOL,'atol':ATOL,
        'note':'Rank-aligned errors are not same-pair errors if IDs differ; same-pair union checked separately.'}

def run_benchmark(spark,c):
    from pyspark.sql import functions as F
    from pyspark.ml.recommendation import ALS
    result={'experiment_id':'als_batched_topk_001','status':'running','started_at_utc':utc(),'full_data_fit_attempted':False,'full_data_fit_completed':False,
        'full_fit_count':0,'source_table_writes':0,'model_persisted':False,'quality_metrics':None,'benchmarks':[],
        'configuration_sha256':digest(c),'numeric_module_sha256':NUMERIC_MODULE_SHA256,
        'selection_policy':'nested lowest 5/100/500/1000 known holdout purchaser IDs; deterministic, unrepresentative; not quality evaluation',
        'scoring_policy':'all fitted items; training-seen products allowed; no sampling/pruning; float32 BLAS dot products; total order (-score, product_id)',
        'seed_note':'Explicit replay -7777456287253977377 of prior actual runtime seed, not tuning; original requested seed unset remains unchanged',
        'physical_cluster_cpu':None,'physical_cluster_ram_bytes':None,'hardware_verified':False}
    evidence=Evidence(result); started=time.perf_counter()
    try:
        evidence.stage('runtime_and_workspace_compatibility')
        evidence.artifact('probe.json',{'utc':utc(),'purpose':'owned small artifact compatibility probe'})
        result['numpy_version']=np.__version__; result['python_version']=platform.python_version(); result['spark_version']=spark.version
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf): np.show_config()
        result['numpy_blas_build_configuration']=buf.getvalue()
        try:
            from threadpoolctl import threadpool_info
            result['threadpool_info']=threadpool_info()
        except Exception as e: result['threadpool_info_unavailable']=str(e)
        result['resource_visibility']={}
        for key in ('spark.driver.cores','spark.driver.memory','spark.executor.cores','spark.executor.memory','spark.executor.instances'):
            try: result['resource_visibility'][key]=spark.conf.get(key)
            except Exception as e: result['resource_visibility'][key]={'unavailable':str(e)[:250]}
        assert spark.version=='4.2.0', 'Unexpected runtime; do not change recipe defaults'
        spark.conf.set('spark.sql.session.timeZone','UTC')
        estimator=ALS(userCol='user_id',itemCol='product_id',ratingCol='interaction_strength',implicitPrefs=True,seed=-7777456287253977377)
        effective={p.name:v for p,v in estimator.extractParamMap().items()}
        for key,value in c['als']['parameters'].items():
            if key!='seed': assert effective[key]==value, 'ALS runtime default drift '+key
        result['effective_als_parameters']=effective
        result['spark_tie_fixture']=ranking_fixture(spark)
        evidence.stage('frozen_source_preparation')
        events=spark.read.format('delta').option('versionAsOf',1).table(c['data']['source_table']).select('user_id','product_id','event_type','event_time')
        cutoff=F.lit(c['split']['train_end_utc']).cast('timestamp')
        bad=F.col('event_time').isNull()|F.col('event_type').isNull()|~F.col('event_type').isin('view','cart','purchase')
        for name in ('user_id','product_id'):
            assert events.schema[name].dataType.simpleString() in ('bigint','int')
            bad=bad|F.col(name).isNull()|~F.col(name).between(-2147483648,2147483647)
        bad=bad|(F.col('event_time')<F.lit(c['data']['observation_start_utc']).cast('timestamp'))|(F.col('event_time')>=F.lit(c['data']['observation_end_exclusive_utc']).cast('timestamp'))
        assert not events.where(bad).limit(1).count()
        counts=events.agg(F.count('*').alias('total'),F.sum(F.when(F.col('event_time')<cutoff,1).otherwise(0)).alias('training_events')).first().asDict()
        assert (counts['total'],counts['training_events'])==(7734928,6187944)
        counts['holdout_events']=counts['total']-counts['training_events']; result['source_counts']=counts
        result['source_snapshot']={'table':c['data']['source_table'],'delta_version':1,'train_end_utc':c['split']['train_end_utc'],'holdout_end_exclusive':'2020-04-01T00:00:00Z'}
        train=events.where(F.col('event_time')<cutoff); holdout=events.where(F.col('event_time')>=cutoff)
        pairs=prepare_strengths(train,c)
        summary=pairs.agg(F.count('*').alias('pairs'),F.countDistinct('user_id').alias('users'),F.countDistinct('product_id').alias('items'),F.min('interaction_strength').alias('min_strength'),F.max('interaction_strength').alias('max_strength'),F.sum(F.when(F.col('interaction_strength').isNull()|F.isnan('interaction_strength')|(F.abs(F.col('interaction_strength'))==float('inf'))|(F.col('interaction_strength')<=0),1).otherwise(0)).alias('invalid_strength')).first().asDict()
        assert (summary['pairs'],summary['users'],summary['items'])==(2290624,39898,175403) and summary['invalid_strength']==0
        result['training_matrix']=summary
        projection=pairs.selectExpr('CAST(user_id AS INT) user_id','CAST(product_id AS INT) product_id','interaction_strength')
        evidence.stage('full_data_fit')
        result['full_data_fit_attempted']=True; result['full_fit_count']=1
        t=time.perf_counter(); model=estimator.fit(projection)  # Exactly ONE fit; same object for every sample.
        result['fit_seconds']=time.perf_counter()-t; result['full_data_fit_completed']=True; result['model_uid']=model.uid
        evidence.stage('factor_access_collect_once')
        with RSSSampler() as extraction_rss:
            t=time.perf_counter()
            # No candidate-score collect. Only factors; API compatibility failures stop the run.
            uf=model.userFactors; vf=model.itemFactors
            urows=uf.orderBy('id').collect(); vrows=vf.orderBy('id').collect()
            result['factor_collect_seconds']=time.perf_counter()-t
            assert len(urows)==39898 and len(vrows)==175403
            # Prove fitted IDs exactly cover training IDs, without collecting source IDs/events.
            for factors,column in ((uf,'user_id'),(vf,'product_id')):
                expected=projection.select(column).distinct()
                actual=factors.select(F.col('id').alias(column))
                assert not expected.join(actual,column,'left_anti').limit(1).count(), 'Missing factor ID'
                assert not actual.join(expected,column,'left_anti').limit(1).count(), 'Extra factor ID'
            t=time.perf_counter()
            uids,U=factor_matrix([(r.id,r.features) for r in urows],10,[r.id for r in urows])
            vids,V=factor_matrix([(r.id,r.features) for r in vrows],10,[r.id for r in vrows])
            result['matrix_construction_seconds']=time.perf_counter()-t
            del urows,vrows
        result['factor_extraction_memory']=extraction_rss.report()
        result['factors']={'user_shape':list(U.shape),'item_shape':list(V.shape),'float_entries':int(U.size+V.size),'factor_array_bytes':int(U.nbytes+V.nbytes),'id_array_bytes':int(uids.nbytes+vids.nbytes),
            'user_ids_sha256':hashlib.sha256(uids.astype('<i8',copy=False).tobytes()).hexdigest(),'item_ids_sha256':hashlib.sha256(vids.astype('<i8',copy=False).tobytes()).hexdigest(),
            'user_factors_sha256':hashlib.sha256(U.astype('<f4',copy=False).tobytes()).hexdigest(),'item_factors_sha256':hashlib.sha256(V.astype('<f4',copy=False).tobytes()).hexdigest(),
            'all_rows_rank_finite_unique_and_coverage_verified':True,'memory_note':'Raw arrays only, not peak RSS; collection temporarily holds Python/Arrow/JVM copies. No tracemalloc claim.'}
        evidence.stage('nested_user_selection_and_blas_warmup')
        catalog=vf.selectExpr('CAST(id AS INT) product_id'); known=uf.selectExpr('CAST(id AS INT) user_id')
        positive=holdout.where(F.col('event_type')=='purchase').selectExpr('CAST(user_id AS INT) user_id','CAST(product_id AS INT) product_id').distinct().join(known,'user_id','left_semi')
        known_count=positive.select('user_id').distinct().count()
        eligible=positive.join(catalog,'product_id','left_semi').select('user_id').distinct()
        eligible_count=eligible.count(); assert (known_count,eligible_count)==(29945,29715)
        selected=np.array([r.user_id for r in eligible.orderBy('user_id').limit(1000).collect()],dtype=np.int64)
        assert len(selected)==1000 and np.isin(selected,uids).all()
        result['selection']={'known_holdout_purchasers':known_count,'with_fitted_item_targets':eligible_count,'nested_user_ids':selected.tolist(),'population_scored':False}
        indices=np.searchsorted(uids,selected); assert np.array_equal(uids[indices],selected)
        t=time.perf_counter(); _=U[:8]@V[:128].T; result['blas_warmup_seconds']=time.perf_counter()-t
        configs=[(128,16384),(64,8192),(256,16384),(128,32768)]
        for ub,ib in configs:
            # Conservative explicit arrays budget; BLAS/library and Python overhead measured separately with RSS.
            estimate=ub*ib*5+ib*40+ub*40*24
            assert estimate<=256*1024**2
        result['configuration_scratch_estimates']=[{'user_batch':a,'item_batch':b,'score_tile_bytes':a*b*4,'conservative_explicit_scratch_bytes':a*b*5+b*40+a*40*24} for a,b in configs]
        result['memory_policy']='At most one user-batch/item-batch score tile. Partial selection uses 1D float32 partition plus 1D intp tie indexes, not an int64 index matrix across the tile. Estimates exclude BLAS/Python; sampled RSS is reported per call.'
        for size in (5,100,500,1000):
            evidence.stage('same_model_full_catalog_'+str(size))
            users=selected[:size]; query=U[indices[:size]]
            t=time.perf_counter()
            sdf=spark.createDataFrame([(int(u),) for u in users],'user_id INT')
            rows=rank_candidates(model.transform(sdf.crossJoin(catalog)).select('user_id','product_id','prediction'),20).orderBy('user_id','rank').collect()
            spark_seconds=time.perf_counter()-t
            assert len(rows)==size*20
            sid=np.empty((size,20),np.int64); ss=np.empty((size,20),np.float32)
            for rownum,user in enumerate(users):
                rr=rows[rownum*20:(rownum+1)*20]
                assert all(r.user_id==int(user) for r in rr)
                assert [r.rank for r in rr]==list(range(1,21))
                assert all(r.candidate_count==len(V) and r.finite_count==len(V) and math.isfinite(r.prediction) for r in rr)
                assert len({r.product_id for r in rr})==20
                sid[rownum]=[r.product_id for r in rr]; ss[rownum]=[r.prediction for r in rr]
                assert sorted(zip(ss[rownum],sid[rownum]),key=lambda p:(-p[0],p[1]))==list(zip(ss[rownum],sid[rownum]))
            stage={'user_count':size,'candidate_count':size*len(V),'finite_count':size*len(V),'spark_transform_full_catalog_top20_seconds':spark_seconds,'spark_returned_rows':size*20,'numpy_configurations':[]}
            result['benchmarks'].append(stage)
            # Baseline is identical to prior exact K20 scoring policy. Extra boundary actions occur only for failure diagnosis.
            stage['spark_output']=evidence.artifact('spark_top20_'+str(size)+'.json',pack(users,sid[:,:20],ss[:,:20]))
            active=configs[:1] if size==5 else configs
            if size==1000:
                prior=result['benchmarks'][-2]['numpy_configurations']
                active=[tuple(c['batch']) for c in sorted(prior,key=lambda c:np.median([r['total_seconds'] for r in c['runs']]))[:2]]
            for ub,ib in active:
                config={'batch':[ub,ib],'runs':[]}; stage['numpy_configurations'].append(config)
                repeats=1 if size==5 else 3
                compatibility_failed=False
                for repeat in range(repeats):
                    wall=time.perf_counter()
                    with RSSSampler() as rss:
                        ni,ns,stats=batched_topk(query,V,vids,20,ub,ib)
                    stats['driver_memory']=rss.report(); stats['end_to_end_call_seconds']=time.perf_counter()-wall
                    stats['amortized_end_to_end_including_factor_init_seconds']=stats['end_to_end_call_seconds']+result['factor_collect_seconds']+result['matrix_construction_seconds']
                    stats['factor_init_amortization_note']='Single shared factor initialization charged once per independent deployment scenario; fit shown separately. Same arrays reused for every measured configuration.'
                    assert stats['score_count']==size*len(V) and ni.shape==(size,20) and np.isfinite(ns).all()
                    comparison=compare_outputs(users,ni,ns,sid[:,:20],ss[:,:20]); stats['comparison']=comparison
                    config['runs'].append(stats)
                    if repeat==0:
                        config['numpy_output']=evidence.artifact('numpy_top20_'+str(size)+'_'+str(ub)+'_'+str(ib)+'.json',pack(users,ni,ns))
                        config['numpy_ids_sha256']=hashlib.sha256(ni.astype('<i8',copy=False).tobytes()).hexdigest()
                        config['spark_ids_sha256']=hashlib.sha256(sid[:,:20].astype('<i8',copy=False).tobytes()).hexdigest()
                        if not evidence.supported: result['latest_output_fallback']={'spark':pack(users,sid[:,:20],ss[:,:20]),'numpy':pack(users,ni,ns)}
                    if not comparison['exact_id_order_match'] or comparison['rank_aligned_score_tolerance_violations']:
                        # Evidence only: no re-ranking/rescoring correction, no top40-exactness claim.
                        mismatch_indices=np.flatnonzero(np.any(ni!=sid[:,:20],axis=1))
                        config['boundary_diagnostics']=[]
                        mismatch_users=[(int(users[i]),) for i in mismatch_indices[:20]]
                        boundary_rows=[]
                        if mismatch_users:
                            boundary_df=spark.createDataFrame(mismatch_users,'user_id INT')
                            boundary_rows=rank_candidates(model.transform(boundary_df.crossJoin(catalog)).select('user_id','product_id','prediction'),21).collect()
                        for i in mismatch_indices[:20]:
                            union=np.array(sorted(set(ni[i].tolist()+sid[i].tolist())),np.int64)
                            dots=(query[i:i+1]@V[np.searchsorted(vids,union)].T)[0]
                            config['boundary_diagnostics'].append({'user_id':int(users[i]),'spark_20_21_margin':next((float(ss[i,19])-float(r.prediction) for r in boundary_rows if r.user_id==int(users[i]) and r.rank==21),None),'spark_20_score_ulp':float(abs(np.spacing(ss[i,19]))),'numpy_20_score_ulp':float(abs(np.spacing(ns[i,19]))),'candidate_ids':union.tolist(),'numpy_union_scores':dots.tolist(),'note':'Exact float32 equality alone is a tie; near values are NOT automatically ties. Diagnostic 1-row BLAS can itself accumulate differently from benchmark tile.'})
                        evidence.artifact('mismatch_'+str(size)+'_'+str(ub)+'_'+str(ib)+'.json',config)
                        compatibility_failed=True
                        break
                # Independent same-pair transform on union of top20 + boundary21, outside core timers.
                union_pairs=[]
                for i,user in enumerate(users):
                    union_pairs.extend((int(user),int(p)) for p in set(ni[i].tolist()+sid[i].tolist()))
                pred=model.transform(spark.createDataFrame(union_pairs,'user_id INT, product_id INT')).collect()
                maxabs=0.; maxrel=0.; violations=0; diagnostic=[]
                # Compute NumPy top-union pair scores with the SAME user/item tile shapes as core scoring.
                # Core retained top20 scores are authoritative for its candidates; extra Spark boundary uses a separate diagnostic dot.
                core={(int(user),int(p)):float(score) for i,user in enumerate(users) for p,score in zip(ni[i],ns[i])}
                for r in pred:
                    key=(int(r.user_id),int(r.product_id)); i=int(np.searchsorted(users,r.user_id)); j=int(np.searchsorted(vids,r.product_id))
                    score=core.get(key)
                    if score is None: score=float((query[i:i+1]@V[j:j+1].T)[0,0])
                    diff=abs(score-r.prediction); rel=diff/max(abs(r.prediction),float(np.finfo(np.float32).tiny))
                    maxabs=max(maxabs,diff); maxrel=max(maxrel,rel)
                    good=bool(np.isclose(score,r.prediction,rtol=RTOL,atol=ATOL)); violations+=not good
                    if not good or size==5 or compatibility_failed: diagnostic.append({'user_id':r.user_id,'product_id':r.product_id,'numpy_score':score,'spark_score':r.prediction,'absolute_error':diff,'relative_error':rel})
                config['same_pair_union_scores']={'pairs':len(pred),'max_absolute_error':maxabs,'max_relative_error':maxrel,'tolerance_violations':int(violations),'rtol':RTOL,'atol':ATOL,'diagnostic_pairs':diagnostic[:200]}
                assert len(pred)==len(union_pairs) and not violations, 'Same-pair score tolerance failure'
                if compatibility_failed:
                    raise ValueError('Strict same-model compatibility failed; larger stages prohibited, no relaxed tolerance or silent boundary correction')
            # Extra non-top sample pairs exercise both positive and negative/non-selected item scores.
            if size==5:
                sample_pairs=[(int(user),int(vids[j])) for user in users for j in np.linspace(0,len(vids)-1,17,dtype=int)]
                actual=model.transform(spark.createDataFrame(sample_pairs,'user_id INT, product_id INT')).collect()
                checks=[]
                for r in actual:
                    i=int(np.searchsorted(users,r.user_id)); j=int(np.searchsorted(vids,r.product_id)); score=float((query[i:i+1]@V[j:j+1].T)[0,0])
                    checks.append({'user_id':r.user_id,'product_id':r.product_id,'numpy_score':score,'spark_score':r.prediction,'absolute_error':abs(score-r.prediction),'relative_error':abs(score-r.prediction)/max(abs(r.prediction),float(np.finfo(np.float32).tiny))})
                assert all(np.isclose(x['numpy_score'],x['spark_score'],rtol=RTOL,atol=ATOL) for x in checks)
                result['sample_pair_compatibility']={'pair_count':len(checks),'max_absolute_error':max(x['absolute_error'] for x in checks),'max_relative_error':max(x['relative_error'] for x in checks),'violations':0,'pairs':checks}
            stage['status']='passed'; evidence.artifact('progress.json',result)
        evidence.stage('measured_scaling_projection_not_execution')
        projection={}
        for method in ('spark','numpy'):
            points=[]
            for b in result['benchmarks'][1:]:
                values=[b['spark_transform_full_catalog_top20_seconds']] if method=='spark' else [r['total_seconds'] for c0 in b['numpy_configurations'] for r in c0['runs']]
                points.append((b['user_count'],values))
            slopes=[]; estimates=[]
            for a,b in zip(points,points[1:]):
                for ta in a[1]:
                    for tb in b[1]:
                        slope=(tb-ta)/(b[0]-a[0]); fixed=ta-slope*a[0]
                        slopes.append(slope); estimates.append(max(0.,fixed+slope*29945))
            projection[method]={'measured_points':[{'users':n,'seconds':v} for n,v in points],'seconds_per_user_slope_range':[min(slopes),max(slopes)],'projected_29945_seconds_range':[min(estimates),max(estimates)],'warning':'Adjacent measured 100/500/1000 point affine extrapolation across replicate/config ranges; unstable parallelism/fixed overhead and unrepresentative lowest IDs; not measured full workload, not a guarantee or DBU/dollar estimate.'}
        result['projection']=projection
        result['projection'].update(full_population_dot_products=29945*len(V),rank=10,maximum_output_rows=29945*20,factor_init_seconds=result['factor_collect_seconds']+result['matrix_construction_seconds'],fit_seconds=result['fit_seconds'],complexity='O(users*items*rank) unchanged: avoids Spark candidate rows, not dot-product arithmetic. No full user-by-item matrix or 29945-user execution.')
        result['status']='completed'; evidence.stage('completed')
    except Exception as error:
        result['status']='blocked'; result['error_type']=type(error).__name__; result['error']=str(error); result['traceback']=traceback.format_exc()
        evidence.artifact('blocked.json',result)
    result['completed_at_utc']=utc(); result['notebook_wall_seconds']=time.perf_counter()-started
    if result.get('timeline'):
        result['timeline'][-1].update(end_utc=utc(),end_monotonic=time.perf_counter(),seconds=time.perf_counter()-evidence.stage_started)
    result['artifact_workspace_fs_supported']=evidence.supported
    evidence.artifact('result.json',result)
    return result
