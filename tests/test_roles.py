import unittest
import pandas as pd
from roles.events import episodes, active_intervals, cover_bins, resolve
from roles.reunions import find_reunions, support
import numpy as np
from roles.context import cosine_alignment, split_weeks, model


def fixture(anchor=True):
    rows=[]
    schedule=[(0,'L1',['A','B']), (5,'L1',['A']), (5,'L2',['B']),
              (10,'L1',['A','B','C']+(['D'] if anchor else [])),
              (10,'L2',[] if anchor else ['D']),
              (15,'L1',['A','B','C']+(['D'] if anchor else []))]
    for minute,loc,birds in schedule:
        t=pd.Timestamp('2032-04-01 08:00')+pd.Timedelta(minutes=minute)
        for b in birds:
            rows.append(dict(individual=b,bird_id=b,location_id=loc,colony='COL',
                behavioral_date='2032-04-01',bin=t,start=t,end=t+pd.Timedelta(minutes=5),
                event=f'{t}|{loc}',covered=True))
    return pd.DataFrame(rows)


class TestRoles(unittest.TestCase):
    def test_reunion_requires_observed_separation_and_prior_association(self):
        m=fixture();e,o,_=find_reunions(m)
        self.assertEqual(e.episode.nunique(),1)
        self.assertTrue((e.prior_shared_time<e.separation_time).all())
        self.assertTrue((e.separation_time<e.reunion_time).all())
        self.assertIn('D',set(o.individual))
        self.assertTrue(o[o.individual=='D'].participated.all())
        for drop in [0,5]:
            h=m[m.bin!=pd.Timestamp('2032-04-01 08:00')+pd.Timedelta(minutes=drop)]
            self.assertTrue(find_reunions(h)[0].empty)

    def test_focal_cannot_manufacture_own_reunion(self):
        e,o,_=find_reunions(fixture())
        self.assertNotIn('A',set(o.individual))
        self.assertNotIn('B',set(o.individual))
        self.assertIn('C',set(o.individual))

    def test_nonparticipation_requires_positive_contemporaneous_detection(self):
        m=fixture(False);_,o,_=find_reunions(m)
        self.assertEqual(o.individual.tolist(),['D'])
        self.assertFalse(o.participated.iloc[0])
        m=m[~((m.individual=='D')&(m.bin==pd.Timestamp('2032-04-01 08:10')))]
        self.assertTrue(find_reunions(m)[1].empty)

    def test_multilocation_and_unknown_coverage_cannot_prove_separation(self):
        m=fixture();duplicate=m[(m.individual=='A')&(m.bin==pd.Timestamp('2032-04-01 08:05'))].copy()
        duplicate['location_id']='L2';duplicate['event']='duplicate'
        self.assertTrue(find_reunions(pd.concat([m,duplicate]))[0].empty)
        m.loc[m.bin==pd.Timestamp('2032-04-01 08:05'),'covered']=False
        self.assertTrue(find_reunions(m)[0].empty)

    def test_separation_locations_follow_sorted_bird_identity(self):
        m=fixture()
        m.loc[(m.individual=='A')&(m.bin==pd.Timestamp('2032-04-01 08:05')),'location_id']='L2'
        m.loc[(m.individual=='B')&(m.bin==pd.Timestamp('2032-04-01 08:05')),'location_id']='L1'
        m['event']=m.bin.astype(str)+'|'+m.location_id
        e,_,_=find_reunions(m)
        self.assertEqual(e.separation_location_a.tolist(),['L2'])
        self.assertEqual(e.separation_location_b.tolist(),['L1'])

    def test_episode_does_not_bridge_missing_bin(self):
        m=fixture();self.assertEqual(len(episodes(m)),4)
        m.loc[m.bin==pd.Timestamp('2032-04-01 08:15'),'start']+=pd.Timedelta(minutes=5)
        self.assertEqual(len(episodes(m)),5)

    def test_whole_bin_coverage_and_invalid_intervals(self):
        effort=pd.DataFrame([dict(location_id='L',date='2032-04-01',am_start='2032-04-01 08:02',
            am_stop_final='2032-04-01 08:11',pm_start_final_adj=None,pm_stop=None)])
        intervals,issues=active_intervals(effort)
        d=pd.DataFrame(dict(location_id=['L']*3,date=['2032-04-01']*3,
            bin=pd.to_datetime(['2032-04-01 08:00','2032-04-01 08:05','2032-04-01 08:10'])))
        self.assertEqual(cover_bins(d,intervals).tolist(),[False,True,False])
        self.assertEqual(len(issues),1)

    def test_multiple_tags_for_same_uid_are_audited_and_excluded(self):
        birds=pd.DataFrame(dict(bird_id=['K1','L1','K2'],canonical_uid=['same','same',None]))
        raw=pd.DataFrame([dict(bird_id=b,location_id='L',colony='COL',timestamp='2032-04-01 08:00:00',
            behavioral_date='2032-04-01',resolution_s=60) for b in ['K1','L1','K2']])
        d,excluded,collisions=resolve(raw,birds,{})
        self.assertEqual(d.individual.tolist(),['ring:K2'])
        self.assertEqual(set(excluded.bird_id),{'K1','L1'})
        self.assertEqual(collisions.individual.tolist(),['uid:same'])

    def test_sparse_opportunities_do_not_pass_support(self):
        _,o,_=find_reunions(fixture())
        self.assertFalse(support(o).eligible.any())

    def test_time_shuffling_or_location_specialization_does_not_manufacture_evidence(self):
        m=fixture()
        # Constant location preference has co-detections but no separate-positive
        # evidence; neither sparse observations nor duplicate reads replace it.
        m['location_id']='L1';m['event']=m.bin.astype(str)+'|L1'
        self.assertTrue(find_reunions(m)[0].empty)
        m=fixture();m['behavioral_date']=[f'2032-04-{i+1:02d}' for i in range(len(m))]
        self.assertTrue(find_reunions(m)[0].empty)

    def test_week_splits_never_mix_calendar_week_within_context(self):
        d=pd.DataFrame([dict(year=2032,plot='P',period='daytime',colony='C',
            week=pd.Timestamp('2032-04-04')+pd.Timedelta(weeks=w),individual=str(b))
            for w in range(8) for b in range(5)])
        s=split_weeks(d)
        self.assertTrue((s.groupby('week').split.nunique()==1).all())
        self.assertLess(s[s.split=='train'].week.max(),s[s.split=='validation'].week.min())
        self.assertLess(s[s.split=='validation'].week.max(),s[s.split=='test'].week.min())

    def test_factor_alignment_is_permutation_and_scale_invariant(self):
        a=np.array([[1.,2.,0.],[0.,1.,3.]])
        score,order=cosine_alignment(a,a[::-1]*np.array([[2.],[4.]]))
        self.assertAlmostEqual(score,1.)
        self.assertEqual(order.tolist(),[1,0])

    def test_nmf_recovers_known_nonnegative_factor_span(self):
        rng=np.random.default_rng(42)
        true=np.array([[3.,0.,.1,0.,2.],[0.,2.,1.,3.,0.]])
        x=rng.uniform(.01,2,(200,2))@true
        f,w,converged=model(x,2,42)
        self.assertTrue(converged)
        self.assertLess(np.mean((x-w@f.components_)**2),1e-5)


if __name__=='__main__':unittest.main()
