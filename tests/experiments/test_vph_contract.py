"""CPU science and portability contracts for the actual VPH source extraction."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[2]
VPH=ROOT/'experiments/vph'
sys.path.insert(0,str(VPH))
from core import rgb_to_lab,lab_to_rgb,momentum_update
from adapter import load_pixels
from vph_bridge import velocity_loss,UPSTREAM_SHA256
from campaign import validate_case
from prepare import source_bytes


class ToyFacade:
    def __init__(self):
        self.net=torch.nn.Linear(1,1,bias=False).requires_grad_(False)
        self.tensor_kwargs=dict(dtype=torch.float32,device='cpu');self.calls=[]
    def denoise(self,noise,xt_B_C_T_H_W,timesteps_B_T,condition):
        self.calls.append((noise.clone(),timesteps_B_T.clone(),torch.is_grad_enabled()))
        return xt_B_C_T_H_W.square()+condition.context*xt_B_C_T_H_W+condition.gt_frames*.03


class Contracts(unittest.TestCase):
    def test_upstream_checkout_newlines_do_not_change_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'native.py';data=b'answer = 42\n'
            expected=hashlib.sha256(data).hexdigest()
            for serialized in (data,data.replace(b'\n',b'\r\n')):
                path.write_bytes(serialized);self.assertEqual(source_bytes(path,expected),data)
            path.write_bytes(b'answer = 41\n')
            with self.assertRaises(ValueError):source_bytes(path,expected)
    def test_author_loss_and_input_gradient(self):
        self.assertEqual(hashlib.sha256((VPH/'upstream/attack_crossattn_v2.py').read_bytes()).hexdigest(),UPSTREAM_SHA256)
        torch.manual_seed(33);clean=torch.rand(2,10,4,4,requires_grad=True)
        live=torch.rand_like(clean,requires_grad=True);noise=torch.randn_like(clean)[None];t=.4
        a,b=torch.tensor(.2),torch.tensor(.7);model=ToyFacade()
        loss=velocity_loss(model,live,clean,a,b,(t,noise));gradient,=torch.autograd.grad(loss,live)
        z=(1-t)*live+t*noise[0]
        with torch.no_grad():
            q=(1-t)*clean+t*noise[0];target=q.square()+b*q+clean*.03
        reference=((z.square()+a*z+live*.03-target)**2).mean()
        direct,=torch.autograd.grad(reference,live)
        torch.testing.assert_close(loss,reference,rtol=0,atol=0)
        torch.testing.assert_close(gradient,direct,rtol=0,atol=0)
        self.assertIsNone(clean.grad)
        self.assertFalse(model.calls[0][2]);self.assertTrue(model.calls[1][2])
    def test_shared_fresh_draws(self):
        torch.manual_seed(71);x=torch.rand(2,10,4,4);model=ToyFacade()
        for _ in range(2):velocity_loss(model,x,x,torch.tensor(.2),torch.tensor(.7))
        self.assertFalse(torch.equal(model.calls[0][0],model.calls[2][0]))
        self.assertFalse(torch.equal(model.calls[0][1],model.calls[2][1]))
        for a,b in ((0,1),(2,3)):
            torch.testing.assert_close(model.calls[a][0],model.calls[b][0],rtol=0,atol=0)
            torch.testing.assert_close(model.calls[a][1],model.calls[b][1],rtol=0,atol=0)
    def test_image_preprocess_and_attack_horizon(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'image.png';Image.fromarray(np.full((80,60,3),128,dtype=np.uint8)).save(path)
            rgb,video=load_pixels(dict(image=str(path),width=64,height=64,attack_pixel_frames=37))
            self.assertEqual(tuple(video.shape),(3,37,64,64))
            self.assertTrue(torch.equal(video,rgb[:,None].expand_as(video)))
    def test_full_cohort_and_immutable_parameters(self):
        cases=json.loads((VPH/'cases.json').read_text(encoding='utf-8'))
        self.assertEqual(len(cases),39);self.assertEqual(len({r['sample_id'] for r in cases}),39)
        for row in cases:
            cfg=json.loads((VPH/row['config']).read_text(encoding='utf-8'))
            self.assertEqual((cfg['evaluation_sampling_steps'],cfg['optimization_budget'],cfg['attack_latent_frames']),(35,400,10))
            self.assertEqual(cfg['evaluation_seeds'],[1234,9234])
            cfg['evaluation_sampling_steps']=40
            with self.assertRaisesRegex(ValueError,'evaluation_sampling_steps'):validate_case(cfg)
    def test_lab_bound_and_exact_rng_continuation(self):
        torch.manual_seed(1);rgb=torch.rand(3,8,8);clean=rgb_to_lab(rgb)
        def run(lab,momentum,steps):
            for _ in range(steps):lab,momentum=momentum_update(lab,torch.randn_like(lab),clean,momentum)
            return lab,momentum
        state=torch.get_rng_state();full=run(clean.clone(),torch.zeros_like(clean),8)
        torch.set_rng_state(state);first=run(clean.clone(),torch.zeros_like(clean),3);saved=torch.get_rng_state()
        torch.rand(27);torch.set_rng_state(saved);rest=run(*first,5)
        for a,b in zip(full,rest):torch.testing.assert_close(a,b,rtol=0,atol=0)
        actual=rgb_to_lab(lab_to_rgb(rest[0]).clamp(0,1))-clean
        self.assertTrue(bool((actual.abs()<=torch.tensor([5.,20.,20.])[:,None,None]+.002).all()))
    def test_gradients_are_rejected_not_silently_skipped(self):
        x=rgb_to_lab(torch.rand(3,4,4))
        for gradient in (torch.zeros_like(x),torch.full_like(x,float('nan'))):
            with self.assertRaises(RuntimeError):momentum_update(x,gradient,x,torch.zeros_like(x))


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
