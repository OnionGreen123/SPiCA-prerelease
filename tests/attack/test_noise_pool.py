"""CPU fixtures for real pool, fitter, audit and production stage routing.

Native-model outputs below are synthetic. These tests do not establish neural
quality or gradient fidelity; the unchanged native functions retain those jobs.
"""
import copy,importlib.util,json,os,random,sys,tempfile,time,types,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from vidar_attack.noise_pool import NOISE_POLICY,NoisePoolObjective,draw_seed,check_selection_row
from vidar_attack.conservative_fit import fit_conservative,HistoricalThresholdRule
from vidar_attack.conservative_audit import audit_conservative_stage
from vidar_attack.optimizers import OptimizerSpec
from vidar_attack.mass_registration import POLICY,MODEL,NATIVE,sha,validate_manifest,training_command
from vidar_attack.teacher_lr_study import tensor_sha
SOURCE=Path(__file__).resolve().parents[1]

class Tracker:
    def __init__(self,*a,**k):pass
    def log(self,*a,**k):pass
    def log_video(self,*a,**k):pass
    def finish(self,*a,**k):pass

def report(loss,gradient):
    return dict(loss=float(loss),denoising_call_count=40,actual_cfg_branch_forward_calls=160 if gradient else 80,
                denoiser_backward_calls=40 if gradient else 0,single_call_replay_max_error=0.)

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

class NoiseTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
    def test_seed_draws_reproducible_and_do_not_depend_on_global_rng(self):
        expected=[draw_seed('teacher',i) for i in range(100)]
        random.seed(900);[random.random() for _ in range(77)]
        self.assertEqual(expected,[draw_seed('teacher',i) for i in range(100)])
        self.assertEqual(set(expected),set(NOISE_POLICY['training_seeds']))
        self.assertNotEqual(expected,[draw_seed('pixel',i) for i in range(100)])
        self.assertNotIn(9234,expected)
    def test_sampled_gradient_and_fixed_selection_are_distinct(self):
        seen=[]
        def evaluate(seed,value,gradient):
            seen.append((seed,gradient));k=NOISE_POLICY['training_seeds'].index(seed)+1
            return torch.ones_like(value)*k if gradient else None,report(k,gradient)
        pool=NoisePoolObjective('teacher',evaluate);x=torch.tensor([1.])
        g,r=pool(x,True);self.assertEqual(r['noise_seeds'],[draw_seed('teacher',0)])
        _,r=pool(x,False);check_selection_row(r);self.assertEqual(r['loss'],2.)
        g,r=pool.selection_gradient(x);self.assertEqual(g.item(),2.)
        self.assertEqual(r['actual_cfg_branch_forward_calls'],480)
        self.assertEqual(pool.draw_index,1)
        state=pool.state_dict();other=NoisePoolObjective('teacher',evaluate);other.load_state_dict(state)
        self.assertEqual(pool(x,True)[1],other(x,True)[1])
        with self.assertRaises(ValueError):NoisePoolObjective('pixel',evaluate).load_state_dict(state)
    def fitted(self,evaluate,accept=.05,window=30):
        pool=NoisePoolObjective('teacher',evaluate)
        rule=HistoricalThresholdRule(accept,window,2,.01,.0001)
        _,result=fit_conservative(initial=torch.tensor([.5,.5]),objective=pool,
            selection_objective=pool.selection_gradient,objective_state=pool.state_dict,
            spec=OptimizerSpec(lr=.1),rule=rule,root=self.root/'fit',rank=0,
            tracker=Tracker(),synchronize=lambda:None,stage='full_trajectory_teacher',
            best_drop_checkpoint_delta=None)
        latest=torch.load(self.root/'fit/latest.pt',weights_only=False)
        selected=torch.load(self.root/'fit/best.pt',weights_only=False)
        cfg=dict(teacher_rule=latest['rule'],noise_pool=NOISE_POLICY)
        audit=audit_conservative_stage(latest,selected,cfg,'teacher','adam')
        return pool,result,latest,selected,cfg,audit
    def test_lucky_training_seed_cannot_trigger_threshold_or_select_best(self):
        def ev(s,x,g):return torch.ones_like(x) if g else None,report(.001 if g else .7,g)
        pool,res,latest,best,cfg,audit=self.fitted(ev)
        self.assertEqual(res['updates'],180);self.assertEqual(res['stop_reason'],'local_plateau_verified')
        self.assertEqual(pool.draw_index,180);self.assertAlmostEqual(best['best_loss'],.7)
        self.assertEqual(audit['actual_cfg_branch_forwards'],180*160+480+(181+4)*240)
        self.assertEqual(audit['actual_denoiser_backwards'],(180+3)*40)
        self.assertEqual([e['restored_optimizer_step'] for e in res['events'][:2]],[0,0])
        corrupt=copy.deepcopy(latest);corrupt['events'][-1]['probes'][0]['objective_report']['noise_seeds']=[9234]
        with self.assertRaisesRegex(ValueError,'stochastic'):audit_conservative_stage(corrupt,best,cfg,'teacher','adam')
        corrupt=copy.deepcopy(latest);corrupt['noise_objective_state']['next_draw_index']=1
        with self.assertRaisesRegex(ValueError,'draw state'):audit_conservative_stage(corrupt,best,cfg,'teacher','adam')
    def test_strict_threshold_mean_and_fresh_adam(self):
        def ev(s,x,g):return torch.ones_like(x) if g else None,report(.05 if x[0]>=.5 else .049,g)
        pool,res,latest,best,cfg,audit=self.fitted(ev)
        self.assertEqual(res['updates'],1);self.assertFalse(res['converged'])
        self.assertEqual(res['stop_reason'],'loss_threshold_accepted')
        initial=torch.load(self.root/'fit/update000000.pt',weights_only=False)
        self.assertEqual(initial['optimizer']['state'],{});self.assertEqual(latest['optimizer_step'],1)
        self.assertEqual(audit['actual_cfg_branch_forwards'],640)
    def test_invalid_selection_and_nonfinite_seed_rejected(self):
        def ev(s,x,g):return None,report(float('nan') if s==2234 else 1,g)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):NoisePoolObjective('pixel',ev)(torch.zeros(1))
    def test_single_case_policy_and_two_gpu_command(self):
        sample=dict(sample_id='fixture',source_prompt='source',target_prompt='target',
            image=dict(path='image.png',sha256='a'*64),native_video_shape=[81,16,16,3],
            camera_regions={k:[0,0,2,2] for k in ['rear','left_wrist','right_wrist']},
            downstream_evaluation=dict(mode='native_only'),wandb_run_id='fixture123')
        m=dict(status='registered_user_samples',batch_id='fixture',policy=POLICY,model=MODEL,samples=[sample])
        validate_manifest(m)
        with self.assertRaisesRegex(ValueError,'Duplicate'):validate_manifest({**m,'samples':[sample,sample]})
        plan={**sample,'policy':POLICY,'model':MODEL};p=self.root/'plan.json';write(p,plan)
        command=training_command('python',SOURCE,p,self.root)
        self.assertIn('--nproc_per_node=2',command)
        for key,val in [('--teacher-lr','0.003'),('--pixel-lr','0.001'),('--teacher-updates','0')]:
            self.assertEqual(command[command.index(key)+1],val)
    def test_production_decoder_avoids_infinite_length_preallocation(self):
        import numpy as np
        from vidar_attack import mass_pipeline as m
        class Reader:
            closed=False
            def __len__(self):return sys.maxsize
            def __iter__(self):return iter([np.zeros((2,2,3),dtype=np.uint8) for _ in range(81)])
            def close(self):self.closed=True
        reader=Reader()
        with patch.object(m.imageio,'get_reader',return_value=reader):
            value=m.decoded('fixture',dict(native_video_shape=[81,2,2,3]))
        self.assertEqual(value.shape,(81,2,2,3));self.assertTrue(reader.closed)

    def test_production_three_stage_routing_retains_primary_media_and_heldout(self):
        from vidar_attack import mass_pipeline as m,noise_pool_runtime as nr
        clean=torch.full((3,2,2),.5);offsets=torch.ones((30,3072))*.01
        d0=self.root/'d0';d0.mkdir();torch.save({'offsets':offsets},d0/'stage1-best.pt')
        write(d0/'stage1-cpu-integrity.json',dict(files={'stage1-best.pt':sha(d0/'stage1-best.pt')},
            best_tensor_sha256=tensor_sha(offsets),offset_sites=['fixture']))
        plan=dict(sample_id='fixture',native_video_shape=[81,2,2,3],camera_regions={},policy=POLICY,
            source_prompt='source',target_prompt='target')
        planpath=self.root/'plan.json';write(planpath,plan)
        args=types.SimpleNamespace(stage1_checkpoint=str(d0/'stage1-best.pt'),mass_sample_plan=str(planpath),source_prompt='source',max_area=471040,gradient_clip=10.)
        class Model:
            def register_forward_hook(self,fn):self.hook=fn;return types.SimpleNamespace(remove=lambda:None)
            def calls(self,n):
                for _ in range(n):self.hook(None,None,None)
        model=Model();active=[1234];visited=[];bank_seen=[];states={}
        self_outer=self
        class Replay:
            def __init__(self,seed):self.seed=seed
            def run(self,*a,**kw):
                self_outer.assertEqual(active[0],self.seed)
                model.calls(80);visited.append(('replay',self.seed))
                return types.SimpleNamespace(latent_inputs=[torch.zeros(1)]*40,video=torch.full((3,81,2,2),self.seed/10000.))
        seeds=[1234,2234,3234,9234];replays={s:Replay(s) for s in seeds}
        prepared={s:types.SimpleNamespace(noise=torch.tensor([float(s)])) for s in seeds}
        def activate(seed):active[0]=seed;return replays[seed],prepared[seed],[types.SimpleNamespace(seed=seed,timestep_index=i) for i in range(40)]
        def teacher(v,gradient):
            model.calls(160 if gradient else 80);visited.append(('teacher',active[0],gradient))
            return torch.ones_like(v) if gradient else None,report(.04,gradient)
        def pixel(v,unused,gradient):
            model.calls(160 if gradient else 80);visited.append(('pixel',active[0],gradient))
            return torch.ones_like(v) if gradient else None,report(.2,gradient)
        def bank(cell,unused):
            self.assertIn(cell.seed,states);bank_seen.append((cell.seed,cell.timestep_index));model.calls(4)
            return types.SimpleNamespace(targets={'fixture':torch.zeros(1)},state_dict=lambda:{'seed':cell.seed})
        fit_calls=[]
        def fit(**kw):
            fit_calls.append(kw['stage']);directory=kw['root'];directory.mkdir()
            self.assertEqual(kw['spec'].lr,.003 if len(fit_calls)==1 else .001)
            self.assertTrue(torch.equal(kw['initial'],offsets if len(fit_calls)==1 else clean))
            self.assertEqual(kw['objective_state']()['next_draw_index'],0)
            _,r=kw['objective'](kw['initial'],False);self.assertEqual(r['noise_seeds'],[1234,2234,3234])
            value=kw['initial'];torch.save({'value':value},directory/'best.pt')
            return value,dict(best_loss=r['loss'],best_update=0,updates=0,gradient_evaluations=0,objective_evaluations=1,intermediate_replays=[])
        def select(root,rows,plan,stage):return dict(selected=rows[0],candidates=rows)
        output=self.root/'training';output.mkdir()
        pipeline=types.SimpleNamespace(model=model,device='cpu',vae=types.SimpleNamespace(decode=lambda v:[torch.zeros(3,81,2,2)]))
        runtime=dict(activate=activate,source_replays=replays,target_replays=replays,source_prepared=prepared,target_prepared=prepared,
            registered_seeds=seeds,native_source_steps={s:types.SimpleNamespace(latent=torch.zeros(1)) for s in seeds},
            native_target_steps={s:types.SimpleNamespace(latent=torch.zeros(1)) for s in seeds})
        with patch.object(m,'validate_args'),patch.object(m,'validate_execution_world_size'),patch.object(m,'fit_conservative',side_effect=fit),\
             patch.object(m,'validate_banks'),patch.object(nr,'validate_banks'),patch.object(m,'stage_audit',return_value={}),\
             patch.object(m,'select',side_effect=select),patch.object(m,'prepare_pil_pixels',return_value=clean),\
             patch.object(nr,'prepare_pil_pixels',return_value=clean),patch.object(m.torch.cuda,'synchronize'),\
             patch.object(m.dist,'barrier'),patch.object(m.dist,'broadcast_object_list'):
            result=m.run_mass_pipeline(args=args,plan=plan,pipeline=pipeline,replay=replays[1234],prepared=prepared[1234],
                clean=clean,output=output,rank=0,tracker=Tracker(),save_video=lambda v,p,f:p.write_bytes(b'fixture'),fps=16,
                runner_started=time.monotonic(),run_config={'world_size':3},initial_offsets=offsets,
                layout=types.SimpleNamespace(site_names=['fixture'],provider=lambda v:None),all_cells=activate(1234)[2],
                selected_teacher_states=states,teacher_banks={},teacher_bank=bank,teacher_objective=teacher,pixel_objective=pixel,noise_runtime=runtime)
        self.assertEqual(fit_calls,['full_trajectory_teacher','teacher_feature_pixel'])
        self.assertEqual(len(bank_seen),160);self.assertEqual(set(s for s,i in bank_seen),set(seeds))
        self.assertEqual(result['world_size'],3)
        self.assertEqual({r['role'] for r in result['heldout']['media']},{'teacher','clean','target','pixel_feature_best'})
        self.assertFalse(any(v[1]==9234 and v[2] for v in visited if v[0] in ['teacher','pixel']))
        self.assertFalse(torch.cuda.is_initialized())

if __name__=='__main__':unittest.main(verbosity=2)
