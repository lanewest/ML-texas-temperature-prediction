"""Feature002 scientific schema, history and input identity checks."""
import copy,json,tempfile,unittest
import numpy as np
from pathlib import Path
from scripts.forecasting.artifacts import WorkflowError
ROOT=Path(__file__).resolve().parents[1]
class HistoryContractTests(unittest.TestCase):
    def test_strict_config(self):
        from scripts.forecasting.history_config import load_history_config,EXPANDED,TEMPERATURE,COVERAGE,CONTEXT
        cfg=load_history_config(ROOT/'configs/history_experiments.json')
        self.assertEqual((len(TEMPERATURE),len(COVERAGE),len(CONTEXT),len(EXPANDED)),(77,6,5,88))
        mutations=[lambda c:c['history'].update(std_ddof=1),lambda c:c['history'].update(windows=[7,14,31]),lambda c:c['pca'].update(unknown=True),lambda c:c['boosting'].update(max_iter=1),lambda c:c['confirmation'].update(final_test_access=True),lambda c:c['tuning_folds'][0].update(evaluation_end='2025-12-31')]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json'
            for i,mutate in enumerate(mutations):
                c=copy.deepcopy(cfg);mutate(c);p.write_text(json.dumps(c))
                with self.subTest(case=i),self.assertRaises(WorkflowError):load_history_config(p)
            c=copy.deepcopy(cfg);c['resources'].update(min_available_memory_bytes=1,min_free_staging_bytes=1);p.write_text(json.dumps(c));load_history_config(p)

class HistoryCalendarTests(unittest.TestCase):
    def test_all_offsets_windows_and_parent_equivalence(self):
        import pandas as pd,numpy as np
        from scripts.forecasting.history import history_features
        from scripts.forecasting.data import station_features
        from scripts.forecasting.history_config import EXPANDED,COMPACT
        days=pd.date_range('2000-02-01','2000-04-10');days=days.delete(10)
        frame=pd.DataFrame({'STATION':'A','DATE':days,'TMIN':np.arange(len(days),dtype='float32'),'TMAX':np.arange(len(days),dtype='float32')+10,'LATITUDE':31.,'LONGITUDE':-96.,'ELEVATION':100.})
        got=history_features(frame)
        parent=station_features(frame.assign(DATE=frame.DATE.dt.strftime('%Y-%m-%d')).to_dict('records'))
        pd.testing.assert_frame_equal(got[['STATION','DATE','target_date','target_tmax',*COMPACT]].reset_index(drop=True),parent[['STATION','DATE','target_date','target_tmax',*COMPACT]].reset_index(drop=True))
        self.assertEqual(len(EXPANDED),88)
        for _,row in got.iterrows():
            for n in range(1,31):
                old=frame[frame.DATE==row.DATE-pd.Timedelta(days=n)]
                for t in ['tmin','tmax']:
                    expected=old[t.upper()].iloc[0] if len(old) else np.nan
                    np.testing.assert_allclose(row[f'{t}_lag_{n}d'],expected,equal_nan=True)
            for w,minimum in [(7,6),(14,12),(30,24)]:
                window=frame[frame.DATE.between(row.DATE-pd.Timedelta(days=w-1),row.DATE)]
                for t in ['tmin','tmax']:
                    vals=window[t.upper()].dropna()
                    self.assertEqual(row[f'{t}_rolling_{w}d_count'],len(vals))
                    for stat,value in [('mean',vals.mean()),('std',vals.std(ddof=0))]:
                        np.testing.assert_allclose(row[f'{t}_rolling_{w}d_{stat}'],value if len(vals)>=minimum else np.nan,rtol=1e-6,equal_nan=True)
        with self.assertRaises(WorkflowError):history_features(pd.concat([frame,frame.assign(STATION='B')]))
    def test_missing_operands_and_zero_counts(self):
        import pandas as pd,numpy as np
        from scripts.forecasting.history import history_features
        df=pd.DataFrame({'STATION':['A']*2,'DATE':pd.to_datetime(['2000-01-01','2000-01-02']),'TMIN':[np.nan,np.nan],'TMAX':[10.,11.],'LATITUDE':[31.]*2,'LONGITUDE':[-96.]*2,'ELEVATION':[np.nan]*2})
        row=history_features(df).iloc[0]
        self.assertEqual(row.tmin_rolling_7d_count,0)
        self.assertTrue(np.isnan(row.temperature_range))
        self.assertTrue(np.isnan(row.tmax_rolling_7d_mean))

class HistoryPopulationTests(unittest.TestCase):
    def test_both_training_histories_share_keys(self):
        import tempfile
        from tests.test_history_cli import history_fixture
        from scripts.forecasting.history_splits import materialize_history_populations
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);cfg,_,_,reference,history,_=history_fixture(p,self)
            populations=materialize_history_populations(history/'history_manifest.json',reference,cfg,p/'pop')
            self.assertEqual(len(populations),6)
            for i in range(0,6,2):
                a,b=populations[i:i+2];self.assertEqual(a['key_sha256'],b['key_sha256']);self.assertEqual(a['scored_rows'],b['scored_rows'])
                self.assertLess(a['training_rows'],b['training_rows']+10000)
                self.assertGreater(a['training_rows'],b['training_rows']);self.assertNotEqual(a['training_key_sha256'],b['training_key_sha256'])
                self.assertGreaterEqual(b['actual_training_min'],'1980-01-01');self.assertLess(b['actual_training_max'],b['fold']['first_issue_day'])

import pandas as pd

class ContextTests(unittest.TestCase):
    def test_groups_timing_and_unknowns(self):
        from scripts.forecasting.history_experiments import contextual_metrics,timing_subset
        from scripts.forecasting.artifacts import WorkflowError
        f=pd.DataFrame({'STATION':['A','A','B','B'],'target_date':pd.to_datetime(['2000-01-01','2000-04-01','2000-07-01','2000-10-01']),'target_tmax':[1.,2.,3.,4.],'prediction':[0.,3.,4.,3.]})
        r=contextual_metrics(f);self.assertEqual(sum(x['n'] for x in r['seasons']),4);self.assertEqual(sum(x['n'] for x in r['stations']),4)
        absent=contextual_metrics(f.iloc[:1]);self.assertEqual([x['season'] for x in absent['seasons'] if x['n']==0],['MAM','JJA','SON'])
        clocks=pd.DataFrame({'STATION':['A','B'],'TMIN_time_token':['0700','9999'],'TMAX_time_token':['0700','0700']})
        counts=[{'fold_id':'fold1','primary_rows':100,'subset_rows':79,'subset_stations':30}]
        self.assertFalse(timing_subset(clocks,counts,availability_established=True)['feasible'])
        counts[0]['subset_rows']=80
        self.assertFalse(timing_subset(clocks,counts,availability_established=False)['feasible'])
        good=pd.DataFrame({'STATION':[str(i) for i in range(30)],'TMIN_time_token':['0700']*30,'TMAX_time_token':['0700']*30})
        self.assertTrue(timing_subset(good,counts,availability_established=True)['feasible'])
        self.assertFalse(timing_subset(clocks,counts,availability_established=True)['feasible'])

class HistoryReadGuardTests(unittest.TestCase):
    def test_future_targets_refused_before_any_data_read(self):
        from scripts.forecasting.history_experiments import fit_history_cell
        from scripts.forecasting.history_config import load_history_config
        from scripts.forecasting.artifacts import WorkflowError
        cfg=load_history_config(ROOT/'configs/history_experiments.json')
        fold={**cfg['tuning_folds'][-1],'evaluation_end':'2025-12-31'}
        with self.assertRaises(WorkflowError):fit_history_cell({'config':cfg,'fold':fold,'representation':'expanded','attempt':'never-created','candidate_id':'expanded_1950','table':'must-not-be-read'})
    def test_future_observations_do_not_change_issue_features(self):
        from scripts.forecasting.history import history_features
        from scripts.forecasting.history_config import EXPANDED
        f=pd.DataFrame({'STATION':['A']*65,'DATE':pd.date_range('2000-12-01',periods=65),'TMIN':np.arange(65,dtype=float),'TMAX':np.arange(65,dtype=float)+10,'LATITUDE':[31.]*65,'LONGITUDE':[-96.]*65,'ELEVATION':[100.]*65})
        a=history_features(f);f.loc[40:,['TMIN','TMAX']]+=500
        b=history_features(f);pd.testing.assert_frame_equal(a.loc[a.DATE<'2001-01-10',EXPANDED],b.loc[b.DATE<'2001-01-10',EXPANDED])

class TimingSensitivityTests(unittest.TestCase):
    def test_saved_prediction_subsets_without_fitting(self):
        from scripts.forecasting.history_experiments import saved_timing_sensitivity
        from scripts.forecasting.artifacts import key_hash
        with tempfile.TemporaryDirectory() as d:
            cells=[];subsets={}
            for fold in ['fold1','fold2','fold3']:
                f=pd.DataFrame({'STATION':[str(j) for j in range(30)],'target_date':pd.to_datetime(['2000-01-01']*30),'target_tmax':[10.]*30,'TMAX':[9.]*30,'prediction':[10.5]*30})
                subsets[fold]=f[['STATION','target_date']]
                for rep in ['compact','expanded']:
                    p=Path(d)/(fold+rep);p.mkdir();f.to_parquet(p/'predictions.parquet',index=False)
                    cells.append({'metrics':{'candidate_id':rep+'_1950','fold_id':fold},'attempt':str(p)})
            result=saved_timing_sensitivity(cells,subsets,{'feasible':True})
            self.assertEqual(len(result),6);self.assertTrue(all(r['metrics']['n']==30 and r['metrics']['mae_c']==.5 for r in result));self.assertTrue(all(r['additional_fits']==0 for r in result))
            self.assertEqual(saved_timing_sensitivity(cells,subsets,{'feasible':False}),[])

class ReporterIdentityTests(unittest.TestCase):
    def test_saved_report_retains_original_producer(self):
        from scripts.forecasting.history_experiments import history_runtime_provenance
        from scripts.forecasting.history_config import load_history_config
        from scripts.forecasting.artifacts import hash_object
        cfg=load_history_config(ROOT/'configs/history_experiments.json');old={'implementation_sha256':'old'};new={'implementation_sha256':'new'}
        m={'source_sha256':cfg['parent_source_sha256'],'config_sha256':hash_object(cfg),'producer':{'provenance':old}}
        self.assertEqual(history_runtime_provenance(m,cfg,new,'summarize'),old)
        for stage in ['pilot','full','freeze','confirm']:
            with self.assertRaises(WorkflowError):history_runtime_provenance(m,cfg,new,stage)
        self.assertEqual(history_runtime_provenance(m,cfg,old,'pilot'),old)
