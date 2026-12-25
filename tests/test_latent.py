import unittest,itertools,tempfile,json
from pathlib import Path
import pandas as pd
from latent.profiles import build
from latent.sanity import check_hierarchy
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from latent.hmm import fb,fit,run_hmm
from latent.simulation import hmm_fixture,categorical_fixture
from latent.categorical import run_hmm as categorical_run,encode

def profiles(root, birds, visits, effort=()):
    def table(data, cols):
        return pd.DataFrame(data, columns=cols.split())
    build(root/'output',
          table([(who,where,'2030-04-01T'+when,'2030-04-01','C1',2030,'P','daytime') for who,where,when in visits],
                'bird_id location_id timestamp behavioral_date colony year plot period'),
          table(birds,'bird_id canonical_uid sex'),
          table(effort,'location_id date am_start am_stop_final pm_start_final_adj pm_stop'))


class LatentTests(unittest.TestCase):
    def test_profile_gate_requires_support_and_does_not_infer_uptime(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaisesRegex(RuntimeError,'Profile integrity gate failed'):
                profiles(root,[('A','1','M'),('B','2','F')],
                         [('A','n1','07:00:00'),('B','n1','07:03:00'),('A','n2','07:12:00')],
                         [('n1','2030-04-01','2030-04-01T07:00:00','2030-04-01T07:03:00',None,None),
                          ('n2','2030-04-01','2030-04-01T07:10:00','2030-04-01T07:15:00',None,None)])
            d=pd.read_csv(root/'output'/'daily_profiles.csv').set_index('bird_id')
            self.assertEqual(d.loc['A','known_active_bins'],1);self.assertEqual(d.loc['B','known_active_bins'],0);self.assertEqual(d.loc['A','social_fraction'],.5);self.assertEqual(d.loc['B','n_partners'],1)

    def test_partner_ring_changes_do_not_duplicate_individuals(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaisesRegex(RuntimeError,'Profile integrity gate failed'):
                profiles(root,[('A','1','M'),('B','1','M'),('C','2','F')],
                         [(b,'n1','07:00:00') for b in ['A','B','C']])
            d=pd.read_csv(root/'output'/'daily_profiles.csv');self.assertEqual(d.bird_id.tolist(),['C']);self.assertEqual(d.n_partners.iloc[0],1);self.assertEqual(d.ring_partner_count.iloc[0],2)
            self.assertEqual(len(pd.read_csv(root/'output'/'identity_collisions.csv')),2)

    def test_complete_hmm_workflow_recovers_two_states(self):
        with tempfile.TemporaryDirectory() as folder:
            root=hmm_fixture(folder);run_hmm(root)
            gate=json.loads((root/'hmm_gate.json').read_text());self.assertTrue(gate['passed']);self.assertEqual(gate['regimes'][0]['selected_k'],2);self.assertTrue(gate['regimes'][0]['state_interpretation_supported'])

    def test_categorical_workflow_recovers_two_states_with_structural_zeros(self):
        with tempfile.TemporaryDirectory() as folder:
            root=categorical_fixture(folder);categorical_run(root)
            gate=json.loads((root/'hmm_gate.json').read_text());self.assertTrue(gate['passed']);self.assertEqual(gate['regimes'][0]['selected_k'],2);self.assertTrue(gate['regimes'][0]['state_interpretation_supported'])
    def test_categorical_encoding_preserves_observed_zero(self):
        d=pd.DataFrame(dict(nest_entropy=[0.,.5,0.],n_partners=[0,2,1],social_fraction=[0.,.5,.8]));self.assertEqual(encode(d).tolist(),[0,15,3])
        d.loc[0,'social_fraction']=.1
        with self.assertRaisesRegex(ValueError,'Inconsistent'):encode(d)

    def test_replication_halves_do_not_share_day_night_rows_of_same_week(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rows=[]
            for bird in range(30):
                effect=.05+.01*bird
                for week in range(8):
                    value=1+effect*(1 if week%2==0 else -1)
                    for period in ['daytime','nighttime']:
                        rows.append(dict(individual='sim:'+str(bird),year=2030,plot='P',period=period,week=(pd.Timestamp('2030-04-01')+pd.Timedelta(weeks=week)).strftime('%Y-%m-%d'),n_bins=40,n_days=3,known_active_fraction=.95,nest_entropy=np.expm1(value),n_partners=np.expm1(value),social_fraction=1/(1+np.exp(-value)),eligible=True))
            pd.DataFrame(rows).to_csv(root/'weekly_profiles.csv',index=False)
            pd.DataFrame(dict(trait=['spatial','partners','social'],actual_sd=[1]*3,sim_sd_low=[.9]*3,sim_sd_high=[1.1]*3)).to_csv(root/'posterior_predictive_checks.csv',index=False)
            check_hierarchy(root);r=pd.read_csv(root/'empirical_repeatability_checks.csv');self.assertTrue((r.alternating_week_spearman<-.8).all());self.assertEqual(r.individuals.tolist(),[30]*3)

    def test_forward_likelihood_matches_exhaustive_paths_with_missing_day(self):
        x=np.array([[[0.],[np.nan],[1.]]]);length=np.array([3]);mu=np.array([[0.],[2.]]);cov=np.array([[[1.]],[[1.]]]);a=np.array([[[.8,.2],[.3,.7]]]);pi=np.array([.6,.4])
        ll,g,xi,mask=fb(x,length,mu,cov,a,pi);terms=[]
        for z in itertools.product(range(2),repeat=3):terms.append(np.log(pi[z[0]])+np.log(a[0,z[0],z[1]])+np.log(a[0,z[1],z[2]])+norm.logpdf(0,mu[z[0],0],1)+norm.logpdf(1,mu[z[2],0],1))
        self.assertAlmostEqual(ll[0],logsumexp(terms),places=10);np.testing.assert_allclose(g.sum(2),1);np.testing.assert_allclose(xi.sum((2,3)),1);self.assertEqual(mask.tolist(),[[True,False,True]])
    def test_padding_does_not_change_likelihood(self):
        x=np.array([[[0.],[1.],[np.nan]],[[2.],[np.nan],[np.nan]]]);mu=np.array([[0.],[2.]]);cov=np.array([[[1.]],[[1.]]]);a=np.broadcast_to(np.array([[.8,.2],[.3,.7]]),(2,2,2));pi=np.array([.6,.4]);ll,g,xi,_=fb(x,np.array([2,1]),mu,cov,a,pi)
        single=fb(x[1:2,:1],np.array([1]),mu,cov,a[1:2],pi)[0]
        self.assertAlmostEqual(ll[1],single[0]);self.assertEqual(g[1,1:].sum(),0);self.assertEqual(xi[1].sum(),0)
    def test_em_recovers_separated_states(self):
        rng=np.random.default_rng(42);x=np.concatenate([rng.normal(-2,.3,(6,20,1)),rng.normal(2,.3,(6,20,1))],axis=1)
        f=fit(x,np.full(6,40),2,42);self.assertTrue(f['converged']);self.assertGreater(abs(np.diff(np.sort(f['means'][:,0]))[0]),3);self.assertTrue((np.diff(f['trace'])>=-1e-3).all())
if __name__=='__main__':unittest.main()
