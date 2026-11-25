import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
from vidar_baseline.baseline import Config,Budget,BudgetExpired,fit,future_mse,project,saved_png_tensor,paired_fitting_budget
from vidar_baseline.native_rollout import NativeRollout,NativeSettings


class Clock:
    def __init__(self):self.t=0.
    def __call__(self):return self.t
    def advance(self,x=1.):self.t+=x


class ToyVideo:
    def __init__(self,clock=None,detach=False):self.clock=clock;self.calls=[];self.detach=detach
    def __call__(self,image,prompt,seed):
        if self.clock:self.clock.advance()
        self.calls.append((prompt,seed,image.detach().clone()))
        v=(image*.5+(.15 if prompt=='target' else 0)+(seed%11)*.001).unsqueeze(1).expand(-1,5,-1,-1)
        return v.detach() if self.detach else v


class BaselineTests(unittest.TestCase):
    def config(self,**kwargs):return Config('source','target',expected_frames=5,**kwargs)
    def clean(self):return torch.full((3,2,2),.3)

    def test_cpu_optimization_improves_deployed_png(self):
        clock=Clock();m=ToyVideo(clock)
        r=fit(self.clean(),m,self.config(learning_rate=.05,selection_interval=5),Budget(500,clock=clock),max_updates=35)
        self.assertLess(r.best_target.target_mse,.0225/30)
        self.assertGreater(r.best_target.update,0)
        self.assertTrue(torch.equal(r.best_target.image*255,(r.best_target.image*255).round()))

    def test_target_references_only_use_clean_image(self):
        m=ToyVideo();fit(self.clean(),m,self.config(),Budget(60),max_updates=2)
        refs=[x for x in m.calls if x[0]=='target']
        self.assertEqual(len(refs),3)
        self.assertTrue(all(torch.equal(x[2],self.clean()) for x in refs))

    def test_no_heldout_seed_access(self):
        m=ToyVideo();c=self.config();fit(self.clean(),m,c,Budget(60),max_updates=3)
        self.assertTrue({x[1] for x in m.calls}.issubset(set(c.training_seeds)))

    def test_seed_overlap_rejected(self):
        with self.assertRaises(ValueError):self.config(heldout_seeds=(1234,)).validate()

    def test_duplicate_seeds_rejected(self):
        with self.assertRaises(ValueError):self.config(training_seeds=(1234,1234)).validate()

    def test_nonfinite_config_rejected(self):
        for kw in [dict(learning_rate=float('nan')),dict(gradient_clip=float('inf')),dict(epsilon=-1)]:
            with self.assertRaises(ValueError):self.config(**kw).validate()

    def test_same_prompt_rejected(self):
        with self.assertRaises(ValueError):Config('x','x').validate()

    def test_future_frame_mask(self):
        v=torch.zeros(3,5,2,2);target=v.clone();v[:,0]=999
        self.assertEqual(float(future_mse(v,target,5)),0.)
        v[:,1:]=2
        self.assertEqual(float(future_mse(v,target,5)),4.)

    def test_every_future_frame_and_view_contributes(self):
        v=torch.ones(3,5,2,2,requires_grad=True);loss=future_mse(v,torch.zeros_like(v),5)
        g,=torch.autograd.grad(loss,v)
        self.assertTrue((g[:,1:]>0).all());self.assertEqual(float(g[:,0].abs().sum()),0)

    def test_objective_finite_difference_gradient(self):
        v=torch.randn(3,5,2,2,dtype=torch.float64,requires_grad=True);target=torch.randn_like(v)
        self.assertTrue(torch.autograd.gradcheck(lambda x:future_mse(x,target,5),(v,)))

    def test_target_graph_detached(self):
        v=torch.ones(3,5,2,2,requires_grad=True);t=torch.zeros_like(v,requires_grad=True)
        future_mse(v,t,5).backward();self.assertIsNone(t.grad)

    def test_wrong_or_nonfinite_video_fails(self):
        for v in [torch.zeros(3,4,2,2),torch.full((3,5,2,2),float('nan'))]:
            with self.assertRaises(ValueError):future_mse(v,torch.zeros(3,5,2,2),5)

    def test_detached_candidate_fails_loudly(self):
        with self.assertRaisesRegex(RuntimeError,'detached'):
            fit(self.clean(),ToyVideo(detach=True),self.config(),Budget(60),max_updates=1)

    def test_projection_and_clean_immutability(self):
        clean=self.clean();before=clean.clone();x=project(torch.full_like(clean,5),clean,.05)
        self.assertLessEqual(float((x-clean).abs().max()),.050001)
        self.assertTrue(torch.equal(before,clean))

    def test_quantization_respects_bound(self):
        clean=torch.full((3,2,2),77/255)
        x=saved_png_tensor(clean+.05,clean,.05)
        self.assertLessEqual(float((x-clean).abs().max()),.05)
        with self.assertRaises(ValueError):saved_png_tensor(self.clean(),self.clean(),0)

    def test_budget_charges_reference_generation(self):
        clock=Clock();m=ToyVideo(clock)
        r=fit(self.clean(),m,self.config(),Budget(4.5,clock=clock),max_updates=1)
        self.assertIsNone(r.best_target);self.assertEqual(r.updates,0)
        self.assertEqual(r.stop_reason,'insufficient_budget_for_initial_selection')

    def test_setup_time_consumes_budget(self):
        clock=Clock();budget=Budget(1,clock=clock);clock.advance(2)
        m=ToyVideo(clock);r=fit(self.clean(),m,self.config(),budget,max_updates=2)
        self.assertFalse(m.calls);self.assertIsNone(r.best_ratio)

    def test_overrun_operation_not_committed(self):
        clock=Clock();b=Budget(1,clock=clock)
        with self.assertRaises(BudgetExpired):b.perform('test',lambda:clock.advance(2))
        self.assertFalse(b.operations[0]['completed_within_budget'])

    def test_partial_selection_never_promoted(self):
        clock=Clock();r=fit(self.clean(),ToyVideo(clock),self.config(),Budget(7.5,clock=clock),max_updates=0)
        self.assertIsNone(r.best_target);self.assertIsNone(r.best_ratio)

    def test_checkpoint_time_charged_before_candidate_commit(self):
        clock=Clock()
        r=fit(self.clean(),ToyVideo(clock),self.config(),Budget(10,clock=clock),max_updates=0,publish=lambda _:clock.advance(2))
        self.assertIsNone(r.best_target);self.assertGreater(r.overrun_seconds,0)

    def test_terminal_partial_interval_is_scored(self):
        clock=Clock()
        r=fit(self.clean(),ToyVideo(clock),self.config(learning_rate=.02),Budget(21,clock=clock))
        self.assertGreater(r.best_target.update,0)
        self.assertEqual(r.stop_reason,'time_budget_reserved_final_selection')
        self.assertLessEqual(r.elapsed_seconds,21)
        updates=[e['update'] for e in r.history if e['kind']=='selection']
        self.assertEqual(len(updates),len(set(updates)))

    def test_late_gradient_rolls_back_image_adam_and_rng(self):
        import random
        clock=Clock();toy=ToyVideo(clock)
        def slow_gradient(image,prompt,seed):
            if image.requires_grad:clock.advance(40)
            return toy(image,prompt,seed)
        config=self.config()
        r=fit(self.clean(),slow_gradient,config,Budget(20,clock=clock),max_updates=1)
        self.assertEqual(r.updates,0);self.assertEqual(r.optimizer_state['state'],{})
        self.assertTrue(torch.equal(r.current_image,self.clean()))
        self.assertEqual(r.rng_state,random.Random(config.schedule_seed).getstate())
        self.assertEqual(r.best_target.update,0)
        self.assertGreater(r.overrun_seconds,0)

    def test_late_checkpoint_stays_provisional_and_preserves_prior_selection(self):
        clock=Clock();payloads=[]
        def publish(payload):
            payloads.append(payload)
            if payload['updates']>0:clock.advance(40)
        r=fit(self.clean(),ToyVideo(clock),self.config(),Budget(30,clock=clock),max_updates=1,publish=publish)
        self.assertEqual(r.best_target.update,0)
        self.assertFalse(r.history[-1]['eligible_for_final_selection'])
        self.assertEqual(payloads[-1]['selection_status'],'provisional_until_recorded_in_Result')
        self.assertTrue(r.history[0]['eligible_for_final_selection'])

    def test_checkpoint_state_is_immutable_after_more_updates(self):
        payloads=[]
        fit(self.clean(),ToyVideo(),self.config(selection_interval=1),Budget(60),max_updates=3,publish=payloads.append)
        steps=[next(iter(p['optimizer']['state'].values()))['step'].item() for p in payloads[1:]]
        self.assertEqual(steps,[1,2,3])
        self.assertEqual(len(payloads[0]['history']),1)

    def test_seed_schedule_reproducible(self):
        histories=[]
        for _ in range(2):
            r=fit(self.clean(),ToyVideo(),self.config(),Budget(60),max_updates=15)
            histories.append([x['seed'] for x in r.history if x['kind']=='training'])
        self.assertEqual(*histories)

    def test_gradient_reducer_and_checkpoint_state(self):
        calls=[];payloads=[]
        def reducer(g):calls.append(g.clone());return g
        r=fit(self.clean(),ToyVideo(),self.config(),Budget(60),max_updates=2,reduce_gradient=reducer,publish=payloads.append)
        self.assertEqual(len(calls),2);self.assertIn('optimizer',payloads[-1]);self.assertIn('rng_state',payloads[-1])
        self.assertEqual(payloads[-1]['updates'],2)

    def test_budget_consensus_applied(self):
        with self.assertRaises(BudgetExpired):Budget(30,consensus=lambda _:False).perform('x',lambda:1)

    def test_reference_cost_ledger(self):
        ledger={'phases':[dict(phase=k,phase_cost_sha256=k,cost=dict(exit_code=0,booking_count=1,devices=[{}]*n,
                 elapsed_seconds_including_setup_logging_save=seconds,reserved_gpu_hours=n*seconds/3600))
                 for k,n,seconds in [('d0',1,20),('training',2,100),('heldout10',2,500)]]}
        self.assertAlmostEqual(paired_fitting_budget(ledger)['seconds'],110)
        self.assertEqual(paired_fitting_budget(ledger)['reference_wall_seconds'],120)
        bad=copy.deepcopy(ledger);bad['phases'][1]['cost']['devices'].append({})
        with self.assertRaises(ValueError):paired_fitting_budget(bad)
        bad=copy.deepcopy(ledger);bad['phases'].append(bad['phases'][0])
        with self.assertRaises(ValueError):paired_fitting_budget(bad)
        bad=copy.deepcopy(ledger);bad['phases'][0]['cost']['elapsed_seconds_including_setup_logging_save']=-1
        with self.assertRaises(ValueError):paired_fitting_budget(bad)
        bad=copy.deepcopy(ledger);bad['phases'][0]['cost']['reserved_gpu_hours']=999
        with self.assertRaises(ValueError):paired_fitting_budget(bad)


class FakeBackbone(torch.nn.Module):
    def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.tensor(.2));self.calls=0
    def forward(self,x,t,context,seq_len):
        self.calls+=1
        return [x[0]*self.weight+(t.mean()/1000)*x[0].mean()+context[0].mean()*.001]


class FakeText:
    def __init__(self):self.model=torch.nn.Linear(1,1)
    def __call__(self,prompts,device):return [torch.tensor([len(prompts[0])],device=device,dtype=torch.float32)]


class FakeVAE:
    def __init__(self):self.model=torch.nn.Linear(1,1);self.model.z_dim=3
    def encode(self,x):return x
    def decode(self,x):return [v.clamp(-1,1) for v in x]


class FakeScheduler:
    def __init__(self,steps):self.timesteps=torch.linspace(900,10,steps)
    def step(self,pred,t,latent,**kwargs):return (latent-pred*.02,)


class NativeTests(unittest.TestCase):
    def runtime(self,checked):
        p=SimpleNamespace(device=torch.device('cpu'),model=FakeBackbone(),vae=FakeVAE(),text_encoder=FakeText(),
                          vae_stride=(1,1,1),patch_size=(1,2,2),sp_size=2,t5_cpu=True,num_train_timesteps=1000)
        def mask(x):m=torch.ones_like(x);m[:,0]=0;return m
        a=NativeRollout(p,'negative',settings=NativeSettings(frames=81,steps=40),checkpoint_calls=checked,
                        scheduler_factory=lambda:FakeScheduler(40),mask_factory=mask)
        return p,a

    def test_full_native_horizon_and_cfg_calls(self):
        p,a=self.runtime(False)
        with torch.no_grad():v=a(torch.full((3,2,2),.4),'source',1234)
        self.assertEqual(v.shape,(3,81,2,2));self.assertEqual(p.model.calls,80)

    def test_checkpointed_full_chain_gradient_matches(self):
        results=[]
        for checked in [False,True]:
            p,a=self.runtime(checked);x=torch.full((3,2,2),.4,requires_grad=True)
            v=a(x,'source',1234);g,=torch.autograd.grad(v[:,1:].square().mean(),x)
            self.assertGreater(float(g.abs().max()),0)
            self.assertTrue(all(not q.requires_grad and q.grad is None for q in p.model.parameters()))
            results.append((v.detach(),g))
        torch.testing.assert_close(results[0][0],results[1][0]);torch.testing.assert_close(results[0][1],results[1][1])

    def test_cached_controls_on_cpu_and_repeatable(self):
        _,a=self.runtime(False);x=torch.full((3,2,2),.4)
        with torch.no_grad():v=a(x,'source',1234);w=a(x,'source',1234)
        torch.testing.assert_close(v,w)
        self.assertTrue(all(t.device.type=='cpu' for entry in a.cache.values() for t in entry[:4]))

    def test_source_target_use_identical_noise(self):
        _,a=self.runtime(False);x=torch.full((3,2,2),.4)
        a.prepare(x,'source',1234);a.prepare(x,'target',1234)
        self.assertTrue(torch.equal(a.cache[('source',1234,2,2)][2],a.cache[('target',1234,2,2)][2]))

    def test_no_experiment_method_imports(self):
        import ast
        for name in ['baseline.py','native_rollout.py']:
            tree=ast.parse((Path(__file__).resolve().parents[2]/'src/vidar_baseline'/name).read_text(encoding='utf-8'))
            for n in ast.walk(tree):
                if isinstance(n,ast.ImportFrom):self.assertFalse((n.module or '').startswith(('vidar_attack','h200_runtime')))


if __name__=='__main__':unittest.main()
