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
