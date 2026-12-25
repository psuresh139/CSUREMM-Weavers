import unittest
import pandas as pd
import networkx as nx
from rebuild.networks import prepare,memberships,associations,colony_graph,metrics
from rebuild.learning import target_pairs

class RebuildTests(unittest.TestCase):
    def test_event_ids_are_nest_specific_and_single_days_count(self):
        m=pd.DataFrame([['d1','n1','A','d1|n1|0'],['d1','n1','B','d1|n1|0'],['d2','n1','A','d2|n1|0'],['d2','n2','B','d2|n2|0'],['d3','n1','A','d3|n1|0']],columns=['behavioral_date','location_id','bird_id','event'])
        e,s,_=associations(m,1,1);r=e.iloc[0]
        self.assertEqual(r.shared_events,1);self.assertEqual(r.ya,1);self.assertEqual(r.yab,1);self.assertAlmostEqual(r.weight,1/3);self.assertAlmostEqual(r.event_sri,1/4)
    def test_fixed_bin_no_cross_nest_pairs_and_isolates_retained(self):
        m=pd.DataFrame([['d1','n1','A','d1|n1|0'],['d1','n2','B','d1|n2|0']],columns=['behavioral_date','location_id','bird_id','event'])
        e,s,_=associations(m,1,1);self.assertTrue(e.empty);self.assertEqual(len(s),2)
    def test_night_continuity_and_minute_precision(self):
        d=pd.DataFrame(dict(bird_id=['A','A','A'],location_id=['n']*3,timestamp=['2013-04-01T23:59:01','2013-04-01T23:59:30','2013-04-02T00:00:00'],behavioral_date=['2013-04-01']*3))
        q=prepare(d);self.assertEqual(len(q),2);self.assertEqual(q.seconds.tolist(),[86340,86400]);m,f=memberships(q,'gmm');self.assertEqual(m.event.nunique(),1)
    def test_colony_projection_has_no_self_loops_and_thresholds(self):
        q=pd.DataFrame([(b,c,.5) for b in ['A','B','C'] for c in ['c1','c2']],columns=['bird_id','colony','fraction'])
        g,e,c=colony_graph(q);self.assertEqual(g.number_of_edges(),1);self.assertEqual(e.shared_birds.iloc[0],3);self.assertEqual(nx.number_of_selfloops(g),0)
        g,_,_=colony_graph(q,threshold=4);self.assertEqual(g.number_of_edges(),0)
    def test_metric_distance_and_edgeless_handling(self):
        g=nx.Graph();g.add_nodes_from(['A','B','C']);g.add_edge('A','B',weight=.5,distance=2)
        m=metrics(g).set_index('bird_id');self.assertEqual(m.loc['C','strength'],0);self.assertEqual(m.loc['C','participation'],0);self.assertAlmostEqual(m.loc['A','harmonic_closeness'],.5)
    def test_candidates_no_newcomers_or_self_pairs(self):
        old=pd.DataFrame(dict(bird_id=['A','B'],event=['x','x'],behavioral_date=['d1','d1']))
        new=pd.DataFrame(dict(bird_id=['A','B','C'],event=['y','y','y'],behavioral_date=['d2']*3))
        pairs,y=target_pairs(old,new,['A','B']);self.assertEqual(pairs,[('A','B')]);self.assertEqual(y.tolist(),[1])
if __name__=='__main__':unittest.main()
