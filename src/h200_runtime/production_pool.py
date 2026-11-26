"""Isolated adapter for the actual production PoolRuntime. No patch on import."""
import inspect
import torch
from .objective_adapter import evaluate_candidate
from .noise_pool_compat import NoisePoolObjective

def scope(fn):
    return {**fn.__globals__,**inspect.getclosurevars(fn).nonlocals}

def make_pool_runtime(original_class,qualification_ref):
    if not qualification_ref:raise ValueError('Accepted qualification provenance required')
    class OptimizedPoolRuntime(original_class):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.teacher=NoisePoolObjective('teacher',lambda s,v,g:self.evaluate('teacher',s,v,g),policy=self.policy)
            self.pixel=NoisePoolObjective('pixel',lambda s,v,g:self.evaluate('pixel',s,v,g),policy=self.policy)
        def evaluate(self,stage,seed,value,gradient):
            if stage not in ('teacher','pixel'):raise ValueError('Unknown stage')
            if stage=='pixel' and self.offsets is None:raise ValueError('Pixel cannot precede selected teacher')
            replay,prepared,cells=self.r['activate'](seed)
            if len(cells)!=self.steps:raise ValueError('Native horizon changed')
            env={**scope(self.teacher_fn),**scope(self.pixel_fn)}
            binding=dict(replay=replay,prepared=prepared,encoded=env['clean_encoded'],layout=self.layout,
                targets=self.r['native_target_steps'][seed].predictions,
                references=self.r['native_source_steps'][seed].predictions,
                bank_for_index=lambda i:self.bank_fn(cells[i],self.offsets),
                original_teacher=self.teacher_fn,
                original_pixel=lambda v,gradient:self.pixel_fn(v,self.offsets,gradient=gradient))
            for key in ('normalized_prediction_loss','synchronized_gradient','encode_pixels','CrossAttentionRecorder','distributed_pooled_trace_mapping','cpu_bank_loss'):
                binding[key]=env[key]
            if value.is_cuda:torch.cuda.empty_cache()
            before=self.counter[0]
            g,report=evaluate_candidate(binding,stage,value,gradient,self.counter,qualification_ref)
            if stage=='pixel' and gradient:
                from .rank_consistency import synchronize_pixel_gradient
                g,consistency=synchronize_pixel_gradient(g)
                report.update(consistency)
                report['gradient_norm']=float(g.norm())
            self.record(stage+'_objective',before,2*self.steps,seed=seed,gradient=gradient,loss=report['loss'],
                backwards=report['denoiser_backward_calls'],runtime='single_pass_v5',qualification_ref=qualification_ref,
                conditioning_encode_calls=report.get('conditioning_encode_calls'),vae_backward_calls=report.get('vae_backward_calls'))
            if value.is_cuda:torch.cuda.empty_cache()
            return g,report
    return OptimizedPoolRuntime
