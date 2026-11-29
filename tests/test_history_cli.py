"""Feature002 identity/resource fixtures; real confirmation is never accessed."""
import copy,tempfile,unittest,sys,json
from pathlib import Path
from scripts.forecasting.artifacts import atomic_json,hash_object,publish_manifest,validate_manifest,WorkflowError,run_lock,supervise,ResourceFailure
from scripts.forecasting.history_config import load_history_config
ROOT=Path(__file__).resolve().parents[1]
class HistoryInfrastructureTests(unittest.TestCase):
    def test_publication_identity_and_owned_resources(self):
        cfg=load_history_config(ROOT/'configs/history_experiments.json')
        r=copy.deepcopy(cfg['resources']);r.update(min_available_memory_bytes=1,min_free_staging_bytes=1,max_cell_seconds=.05,rss_sample_seconds=.01)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);atomic_json(root/'value.json',{'n':1});publish_manifest(root,'completion.json','a',['value.json'])
            with self.assertRaises(WorkflowError):validate_manifest(root/'completion.json','b')
            atomic_json(root/'value.json',{'n':2})
            with self.assertRaises(WorkflowError):validate_manifest(root/'completion.json','a')
            with run_lock(root/'lock'):
                with self.assertRaises(WorkflowError):
                    with run_lock(root/'lock'):pass
            with self.assertRaises(ResourceFailure) as caught:supervise([sys.executable,'-c','import time;time.sleep(2)'],r,cwd=d)
            self.assertIsNotNone(caught.exception.record['preflight'])
            self.assertEqual(caught.exception.record['termination_reason'],'time_limit')

class PreparationEntryTests(unittest.TestCase):
    def test_help_and_argument_errors(self):
        import subprocess
        p=subprocess.run([sys.executable,str(ROOT/'scripts/prepare_history.py'),'--help'],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        p=subprocess.run([sys.executable,str(ROOT/'scripts/prepare_history.py')],capture_output=True,text=True)
        self.assertEqual(p.returncode,2)

def history_fixture(p,test):
    import subprocess
    from tests import test_cli
    from scripts.forecasting.splits import materialize_populations
    from scripts.forecasting.artifacts import read_json,file_hash
    from tests.test_data import fixture,row
    import pandas as pd
    from scripts.forecasting.artifacts import load_config
    rows=[]
    for sid,offset in [('A',0),('B',10)]:
        for year in [1950,1980,2000,2005,2010,2016,2021]:
            for day in range(40):
                date=(pd.Timestamp(year,1,1)+pd.Timedelta(days=day)).strftime('%Y-%m-%d')
                rows.append(row(sid,date,str(4+day),str(20+offset+day+(year-1950)//5)))
    source=p/'source.csv';fixture(source,rows)
    oldcfg=load_config(ROOT/'configs/model_comparison.json');oldcfg['source']['expected_sha256']=file_hash(source)
    oldcfg['resources'].update(min_available_memory_bytes=1,min_free_staging_bytes=1)
    oldcfg['reference_baseline']['scored_rows']=[78]*3;oldcfg['reference_baseline']['mae_c_rounded_5']=[1.]*3
    conf=p/'config.json';atomic_json(conf,oldcfg);prepared=p/'prepared'
    run=subprocess.run([sys.executable,str(ROOT/'scripts/prepare_forecasts.py'),str(source),'--config',str(conf),'--output',str(prepared)],capture_output=True,text=True,cwd=ROOT)
    test.assertEqual(run.returncode,0,run.stderr)
    reference=p/'reference';reference.mkdir()
    pops=materialize_populations(prepared/'forecast_examples.parquet',oldcfg,reference/'population')
    files=[q.name for q in (reference/'population').iterdir()]
    publish_manifest(reference/'population','completion.json','fixture-reference',files)
    parent=read_json(prepared/'preparation_manifest.json')
    atomic_json(reference/'experiment.json',{'identity':'fixture-reference','preparation_identity':parent['identity'],'prepared_sha256':parent['artifacts']['forecast_examples.parquet']})
    publish_manifest(reference,'completion.json','fixture-reference',['experiment.json','population/completion.json'])
    cfg=load_history_config(ROOT/'configs/history_experiments.json');cfg['parent_source_sha256']=oldcfg['source']['expected_sha256'];cfg['resources'].update(min_available_memory_bytes=1,min_free_staging_bytes=1)
    config=p/'history_config.json';atomic_json(config,cfg)
    output=p/'history'
    cmd=[sys.executable,str(ROOT/'scripts/prepare_history.py'),'--preparation-manifest',str(prepared/'preparation_manifest.json'),'--reference-run',str(reference),'--config',str(config),'--output',str(output)]
    run=subprocess.run(cmd,capture_output=True,text=True,cwd=ROOT);test.assertEqual(run.returncode,0,run.stderr)
    return cfg,config,prepared,reference,output,cmd

class HistoryPipelineTests(unittest.TestCase):
    def test_prepare_resume_and_three_fold_compact_expanded(self):
        import subprocess
        import pandas as pd,numpy as np
        from scripts.forecasting.history_splits import materialize_history_populations,history_paths
        from scripts.forecasting.history_experiments import fit_history_cell
        from scripts.forecasting.artifacts import read_json,file_hash
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);cfg,config,prepared,reference,history,cmd=history_fixture(p,self)
            before=file_hash(prepared/'preparation_manifest.json')
            reused=subprocess.run([*cmd,'--resume'],capture_output=True,text=True);self.assertEqual(reused.returncode,0,reused.stderr);self.assertTrue(json.loads(reused.stdout)['reused'])
            occupied=subprocess.run(cmd,capture_output=True,text=True);self.assertEqual(occupied.returncode,2)
            populations=materialize_history_populations(history/'history_manifest.json',reference,cfg,p/'pop',histories=['1950-01-01'])
            _,paths=history_paths(history/'history_manifest.json')
            for pop in populations:
                for representation in ['compact','expanded']:
                    attempt=p/(representation+pop['fold']['id']);attempt.mkdir()
                    fit_history_cell({'config':cfg,'fold':pop['fold'],'representation':representation,'candidate_id':representation+'_1950','table':str(paths['history_table']),'keys':str(p/'pop'/(pop['fold']['id']+'_1950.parquet')),'attempt':str(attempt)})
                    metrics=read_json(attempt/'metrics.json');pred=pd.read_parquet(attempt/'predictions.parquet')
                    self.assertEqual(metrics['n'],78);self.assertEqual(metrics['key_sha256'],pop['key_sha256'])
                    self.assertLess(metrics['actual_training_max'],pop['fold']['first_issue_day'])
                    self.assertAlmostEqual(metrics['mae_c'],float(np.abs(pred.prediction-pred.target_tmax).mean()))
                    self.assertEqual(metrics['raw_feature_count'],13 if representation=='compact' else 88)
            self.assertEqual(file_hash(prepared/'preparation_manifest.json'),before)

class HistoryRunnerTests(unittest.TestCase):
    def runner(self,config,history,reference,output,stage,resume=False):
        import subprocess
        cmd=[sys.executable,str(ROOT/'scripts/run_history_experiments.py'),'--config',str(config),'--history-manifest',str(history/'history_manifest.json'),'--reference-run',str(reference),'--output',str(output),'--reports-output',str(output.parent/'reports'),'--stage',stage]
        if resume:cmd.append('--resume')
        return subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    def test_matrix_and_ranking(self):
        from scripts.forecasting.history_experiments import matrix,pilot_cells,rank_completed
        cfg=load_history_config(ROOT/'configs/history_experiments.json');cells=matrix(cfg)
        self.assertEqual(len(cells),33);self.assertEqual(len(pilot_cells(cfg)),9)
        self.assertEqual(len({(c['candidate_id'],c['fold']['id']) for c in cells}),33)
        records=[{'candidate_id':'b','status':'completed','metrics':{'mae_c':1.},'fit_seconds':2.},{'candidate_id':'a','status':'completed','metrics':{'mae_c':1.},'fit_seconds':2.},{'candidate_id':'c','status':'partial','metrics':{'mae_c':0.},'fit_seconds':0.}]
        self.assertEqual(rank_completed(records),['a','b'])
    def test_full_matrix_resume_and_corruption(self):
        from scripts.forecasting.artifacts import read_json,file_hash
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);cfg,config,_,reference,history,_=history_fixture(p,self)
            blocked=self.runner(config,history,reference,p/'runs','full');self.assertEqual(blocked.returncode,4,blocked.stderr)
            pilot=self.runner(config,history,reference,p/'runs','pilot',True);self.assertEqual(pilot.returncode,0,pilot.stderr)
            info=json.loads(pilot.stdout);run=Path(info['run_directory']);self.assertEqual(read_json(run/'pilot.json')['measured_cells'],9)
            import subprocess,signal,time,psutil
            retained={str(q):file_hash(q) for q in run.glob('cells/*/*/attempts/*/completion.json')}
            for signum,exit_code in [(signal.SIGINT,130),(signal.SIGTERM,143)]:
                cmd=[sys.executable,str(ROOT/'scripts/run_history_experiments.py'),'--config',str(config),'--history-manifest',str(history/'history_manifest.json'),'--reference-run',str(reference),'--output',str(p/'runs'),'--stage','full','--resume']
                proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                deadline=time.monotonic()+20;started=False
                while proc.poll() is None and time.monotonic()<deadline:
                    if any(read_json(q).get('status')=='running' and read_json(q).get('owner',{}).get('pid')==proc.pid for q in run.glob('cells/*/*/attempts/*/status.json')) and psutil.Process(proc.pid).children():started=True;break
                    time.sleep(.02)
                self.assertTrue(started);proc.send_signal(signum);stdout,stderr=proc.communicate(timeout=15);self.assertEqual(proc.returncode,exit_code,stderr)
                self.assertEqual(read_json(run/'run_status.json')['status'],'interrupted')
                self.assertEqual(retained,{str(q):file_hash(q) for q in run.glob('cells/*/*/attempts/*/completion.json')})
                interrupted=[q for q in run.glob('cells/*/*/attempts/*') if read_json(q/'status.json')['status']=='interrupted']
                self.assertTrue(interrupted);self.assertTrue(all((q/'resources.json').exists() for q in interrupted))
            full=self.runner(config,history,reference,p/'runs','full',True);self.assertEqual(full.returncode,0,full.stderr)
            self.assertEqual(json.loads(full.stdout)['completed_cells'],33)
            markers=list(run.glob('cells/*/*/attempts/*/completion.json'));before={str(q):file_hash(q) for q in markers}
            again=self.runner(config,history,reference,p/'runs','full',True);self.assertEqual(again.returncode,0,again.stderr)
            self.assertEqual(before,{str(q):file_hash(q) for q in markers})
            ablation=read_json(p/'reports'/info['experiment_id']/'ablation.json');self.assertEqual(len(ablation['ranking']),10)
            self.assertTrue(all(r['eligible_for_selection'] for r in ablation['candidates'] if r['candidate_id']!='persistence'))
            import os
            if os.environ.get('HISTORY_FIXTURE_RECEIPT'):
                atomic_json(Path(os.environ['HISTORY_FIXTURE_RECEIPT']),{'fixture_only':True,'ablation':ablation,'interruptions_tested':['SIGINT','SIGTERM'],'immutable_resume_verified':True,'tests_passed_before_deliberate_corruption':True})
            metric=next(run.glob('cells/*/*/attempts/*/metrics.json'));metric.write_text('{}')
            bad=self.runner(config,history,reference,p/'runs','summarize',True);self.assertEqual(bad.returncode,3,bad.stderr)

class ExposureTests(unittest.TestCase):
    def test_journal_order_and_retry(self):
        from scripts.forecasting.history_experiments import reserve_exposure,bind_exposure,append_exposure,require_bound_exposure,read_exposures
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);freeze={'experiment_id':'e','source_sha256':'s','history_identity':'h','confirmation':{'evaluation_end':'2020-12-31'}};atomic_json(p/'frozen_selection.json',freeze)
            eid=reserve_exposure(p,freeze);journal=read_exposures(p)
            self.assertEqual(journal[0]['state'],'reserved');self.assertIsNone(journal[0]['population_hash']);self.assertEqual(journal[0]['population_status'],'pending')
            with self.assertRaises(WorkflowError):require_bound_exposure(p,eid,hash_object(freeze))
            with self.assertRaises(WorkflowError):append_exposure(p,eid,'running')
            bind_exposure(p,eid,{'key_sha256':'abc','scored_rows':7})
            require_bound_exposure(p,eid,hash_object(freeze));append_exposure(p,eid,'running');append_exposure(p,eid,'interrupted')
            self.assertEqual(reserve_exposure(p,freeze),eid);self.assertEqual(len(read_exposures(p)),5)
            changed={**freeze,'history_identity':'other'};atomic_json(p/'frozen_selection.json',changed)
            with self.assertRaises(WorkflowError):reserve_exposure(p,changed)
    def test_confirmation_after_freeze_and_idempotent_resume(self):
        from scripts.forecasting.artifacts import read_json,file_hash
        helper=HistoryRunnerTests()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);cfg,config,_,reference,history,_=history_fixture(p,self)
            early=helper.runner(config,history,reference,p/'runs','confirm');self.assertEqual(early.returncode,3,early.stderr)
            run=next((p/'runs').iterdir());self.assertFalse((run/'exposures.jsonl').exists())
            for stage in ['pilot','full','freeze','confirm']:
                result=helper.runner(config,history,reference,p/'runs',stage,True);self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(read_json(p/'reports'/run.name/'acceptance.json')['status'],'passed')
            exposures=(run/'exposures.jsonl').read_bytes();confirmation=list(run.glob('cells/*/confirmation/attempts/*/completion.json'));self.assertEqual(len(confirmation),2)
            report=read_json(p/'reports'/run.name/'confirmation.json');self.assertFalse(report['final_test_scored']);self.assertEqual(report['population']['fold']['evaluation_end'],'2020-12-31')
            hashes={str(q):file_hash(q) for q in confirmation}
            again=helper.runner(config,history,reference,p/'runs','confirm',True);self.assertEqual(again.returncode,0,again.stderr)
            self.assertEqual((run/'exposures.jsonl').read_bytes(),exposures);self.assertEqual(hashes,{str(q):file_hash(q) for q in confirmation})
