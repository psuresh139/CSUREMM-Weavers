import unittest
import numpy as np
import pandas as pd

from study.weather import monthly_records,join_monthly
from study.transfer import stationary_distribution,exchangeable_score,support_design
from study.generative import location_probabilities

class StudyTests(unittest.TestCase):
    def test_monthly_weather_is_shared_and_previous_month_does_not_leak(self):
        raw=pd.DataFrame(dict(sheet=['by month']*2,year=[2032]*2,month=['Mar','Apr'],rainfall=[10.,30.],
            record_id=['march','april'],source_id=['simulation']*2))
        monthly=monthly_records(raw)
        daily=pd.DataFrame(dict(behavioral_date=['2032-04-01','2032-04-02','2032-03-20'],plot=['A','B','A']))
        joined=join_monthly(daily,monthly)
        self.assertEqual(joined.previous_month_rainfall_source_units.iloc[:2].tolist(),[10.,10.])
        self.assertTrue(np.isnan(joined.previous_month_rainfall_source_units.iloc[2]))
        self.assertEqual(joined.rainfall_month_total_source_units.iloc[:2].tolist(),[30.,30.])
        self.assertTrue(joined.current_month_usage.str.contains('Retrospective').all())

    def test_weather_conflicts_are_not_silently_averaged(self):
        raw=pd.DataFrame(dict(sheet=['by month']*2,year=[2032]*2,month=['Mar','Mar'],rainfall=[10.,20.]))
        with self.assertRaisesRegex(ValueError,'Duplicate'):monthly_records(raw)

    def test_stationary_baseline_does_not_depend_on_arbitrary_starting_state(self):
        a=np.array([[.999,.001],[.003,.997]])
        p=stationary_distribution(a)
        self.assertTrue(np.allclose(p,[.75,.25]))
        self.assertTrue(np.allclose(p@a,p))

    def test_exchangeable_baseline_ignores_order_but_not_repeated_preferences(self):
        x=np.array([[0,1,2,-1],[2,0,1,-1],[0,0,0,-1]])
        score=exchangeable_score(x,np.ones(20))
        self.assertAlmostEqual(score[0],score[1])
        self.assertAlmostEqual(np.exp(score[2]-score[0]),6.)
        self.assertTrue(np.allclose(score,exchangeable_score(np.pad(x,((0,0),(0,3)),constant_values=-1),np.ones(20))))

    def test_unseen_bird_generator_uses_training_population_only(self):
        train=pd.DataFrame(dict(individual=['A','A'],location_id=['L1','L1']))
        p=location_probabilities(train,['A','unseen'],['L1','L2'])
        self.assertTrue(np.allclose(p.sum(axis=1),1.))
        self.assertTrue(np.allclose(p[1],[.75,.25]))
        self.assertGreater(p[0,0],p[1,0])

    def test_support_baseline_cannot_use_category_defining_measurements(self):
        a=pd.DataFrame(dict(n_bins=[5,50],known_active_fraction=[1.,.9],n_partners=[0,1],nest_entropy=[0.,.1],social_fraction=[0.,.2]))
        b=a.copy();b['n_partners']=[20,30];b['nest_entropy']=[4.,5.];b['social_fraction']=[.9,1.]
        self.assertTrue(np.array_equal(support_design(a),support_design(b)))

if __name__=='__main__':unittest.main()
