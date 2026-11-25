from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
from vidar_release.native import NativeRollout, NativeSettings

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


if __name__=='__main__': unittest.main()
