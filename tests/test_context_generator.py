import unittest
import numpy as np
import pandas as pd
from study.context_generator import fit,clock_context,conditional_probabilities

class ContextGeneratorTests(unittest.TestCase):
    def data(self):
        return pd.DataFrame(dict(individual=['a','a','b','b'],location_id=['x','y','x','y'],bin=pd.to_datetime(['2020-01-01 08:00','2020-01-01 16:00','2020-01-01 08:00','2020-01-01 16:00'])))
    def test_clock_boundaries(self):
        self.assertEqual(clock_context(pd.to_datetime(['2020-01-01 09:59','2020-01-01 10:00','2020-01-01 13:59','2020-01-01 14:00'])).tolist(),[0,1,1,2])
    def test_normalization_and_unseen_identity(self):
        p=fit(self.data(),['a','b','unseen'],['x','y','new'],20,7)
        self.assertTrue(np.allclose(p.sum(axis=2),1))
        self.assertTrue((p>0).all())
        self.assertGreater(p[0,2,0],p[0,2,1])
        self.assertGreater(p[2,2,1],p[2,2,0])
    def test_positive_risk_sets_and_singleton_score(self):
        m=self.data();p=fit(m,['a','b'],['x','y','new'])
        prob,ll,risk=conditional_probabilities(m,p,['a','b'],['x','y','new'])
        self.assertTrue(np.allclose(ll,0));self.assertTrue(np.all(risk==1));self.assertTrue(np.all(prob[:,2]==0))
    def test_test_label_permutation_keeps_parameters_and_risk_sets(self):
        m=self.data();m.loc[2,'location_id']='y';m.loc[3,'location_id']='x'
        p=fit(self.data(),['a','b'],['x','y']);before=p.copy()
        prob,ll,_=conditional_probabilities(m,p,['a','b'],['x','y'])
        altered=m.copy();altered['location_id']=altered.location_id.map({'x':'y','y':'x'})
        other,otherll,_=conditional_probabilities(altered,p,['a','b'],['x','y'])
        self.assertTrue(np.array_equal(p,before));self.assertTrue(np.allclose(prob,other));self.assertFalse(np.allclose(ll,otherll))
    def test_recency_weights_use_elapsed_days(self):
        m=pd.DataFrame(dict(individual=['a','a'],location_id=['x','y'],bin=pd.to_datetime(['2020-01-01 08:00','2020-02-01 08:00'])))
        p=fit(m,['a'],['x','y'],20,7)
        self.assertGreater(p[0,0,1],p[0,0,0])

if __name__=='__main__':unittest.main()
