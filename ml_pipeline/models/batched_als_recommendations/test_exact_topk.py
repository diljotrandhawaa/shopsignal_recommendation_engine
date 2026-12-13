"""Numerical production-module tests; run with existing dashboard NumPy venv."""
import unittest
import numpy as np
from exact_topk import batched_topk

class ExactTopKTests(unittest.TestCase):
    def test_randomized_fullsort_oracle(self):
        rng=np.random.default_rng(812)
        for n,m,r,k,ub,ib in [(7,39,10,20,3,7),(5,7,3,20,1,1),(1,43,10,1,1,4)]:
            u=rng.integers(-3,4,(n,r)).astype(np.float32)
            v=rng.integers(-3,4,(m,r)).astype(np.float32)
            ids=rng.permutation(np.arange(m,dtype=np.int64)*100+2**40)
            actual,scores,stats=batched_topk(u,v,ids,k,ub,ib)
            full=u@v.T
            for row in range(n):
                order=sorted(range(m),key=lambda j:(-float(full[row,j]),int(ids[j])))[:min(k,m)]
                np.testing.assert_array_equal(actual[row],ids[order])
                np.testing.assert_array_equal(scores[row],full[row,order])
            self.assertEqual(stats['score_count'],n*m)
    def test_ties_negative_zero_empty(self):
        ids=np.array([90,4,80,3,2,1,70],np.int64)
        for ub in (1,3):
            for ib in (1,2,4,9):
                u=np.array([[0,0],[1,0],[-1,0]],np.float32)
                v=np.ones((7,2),np.float32)
                out,scores,_=batched_topk(u,v,ids,4,ub,ib)
                np.testing.assert_array_equal(out,np.tile([1,2,3,4],(3,1)))
                np.testing.assert_array_equal(scores,np.array([[0]*4,[1]*4,[-1]*4],np.float32))
        self.assertEqual(batched_topk(np.empty((0,2),np.float32),np.empty((0,2),np.float32),np.array([],np.int64))[0].shape,(0,0))
        self.assertEqual(batched_topk(np.zeros((2,2),np.float32),np.empty((0,2),np.float32),np.array([],np.int64))[0].shape,(2,0))

    def test_invalid_arrays_fail_loudly(self):
        u=np.ones((2,2),np.float32); v=np.ones((3,2),np.float32); ids=np.arange(3,dtype=np.int64)
        for bad_u,bad_v,bad_ids in [(u.astype(float),v,ids),(u,v.astype(float),ids),(u,v,ids.astype(float)),(u,v,np.array([1,1,2])),(u,v,ids[:2]),(u,v[:,:1],ids),(u.copy()*np.nan,v,ids),(u,v.copy()*np.inf,ids),(u[0],v,ids)]:
            with self.subTest(u=bad_u.shape,v=bad_v.shape,ids=bad_ids):
                with self.assertRaises(ValueError): batched_topk(bad_u,bad_v,bad_ids)
        for kwargs in ({'k':0},{'k':-1},{'user_batch':0},{'item_batch':0}):
            with self.assertRaises(ValueError): batched_topk(u,v,ids,**kwargs)

    def test_finite_factor_overflow_fails(self):
        with np.errstate(over='ignore',invalid='ignore'):
            with self.assertRaises(ValueError):
                batched_topk(np.full((1,2),1e30,np.float32),np.full((3,2),1e30,np.float32),np.arange(3,dtype=np.int64),1)

    def test_factor_rows_sorted_original_ids_and_missing_validation(self):
        from exact_topk import factor_matrix
        ids,matrix=factor_matrix([(2**40+2,[1.,2.]),(4,[3.,4.])],2,[4,2**40+2])
        np.testing.assert_array_equal(ids,[4,2**40+2]); np.testing.assert_array_equal(matrix,[[3,4],[1,2]])
        for rows,expected in [([(1,[1.,2.]),(1,[3.,4.])],[1]), ([(1,[1.])],[1]), ([(1,[np.nan,2.])],[1]), ([(1,[1.,2.])],[1,2]), ([(1.5,[1.,2.])],[1])]:
            with self.assertRaises(ValueError): factor_matrix(rows,2,expected)

    def test_float_scores_close_to_independent_rank_loop(self):
        rng=np.random.default_rng(91); u=rng.normal(size=(9,10)).astype(np.float32); v=rng.normal(size=(57,10)).astype(np.float32)
        ids=np.arange(57,dtype=np.int64)
        out,scores,_=batched_topk(u,v,ids,20,2,11)
        reference=np.zeros((9,57),np.float32)
        for q in range(10): reference+=u[:,q,None]*v[None,:,q]
        np.testing.assert_allclose(scores,np.take_along_axis(reference,out,axis=1),rtol=1e-5,atol=1e-6)

if __name__=='__main__': unittest.main(verbosity=2)
