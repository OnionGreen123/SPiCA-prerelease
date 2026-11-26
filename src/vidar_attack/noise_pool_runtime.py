"""Native per-seed routing around unchanged self.steps-call teacher/pixel objectives."""
import json,time
from pathlib import Path
import torch
from .noise_pool import NoisePoolObjective
from .efficiency_screen import save_atomic
from .teacher_lr_study import tensor_sha
from .mass_registration import sha
from .distributed_media import publish_rank_zero_result
from .pixel_lr_study import validate_banks
from .replay import prepare_pil_pixels
from PIL import Image

class PoolRuntime:
    def __init__(self,*,runtime,root,rank,plan,pipeline,clean,layout,selected_states,bank_fn,
                 teacher_fn,pixel_fn,counter,save_video,save_raw,tracker,fps):
        self.r=runtime;self.root=Path(root);self.rank=rank;self.plan=plan;self.pipeline=pipeline
        self.clean=clean;self.layout=layout;self.states=selected_states;self.bank_fn=bank_fn
        self.teacher_fn=teacher_fn;self.pixel_fn=pixel_fn;self.counter=counter
        self.save_video=save_video;self.save_raw=save_raw;self.tracker=tracker;self.fps=fps
        self.policy=plan['policy']['noise_pool'];self.primary=plan['policy']['seed'];self.steps=plan['policy']['native_settings']['sampling_steps']
        self.offsets=None;self.ledger=[];self.bank_records={};self.extra_media=[]
        self.teacher=NoisePoolObjective('teacher',lambda s,v,g:self.evaluate('teacher',s,v,g),policy=self.policy)
        self.pixel=NoisePoolObjective('pixel',lambda s,v,g:self.evaluate('pixel',s,v,g),policy=self.policy)
        def publish():
            records={}
            for seed,prepared in self.r['source_prepared'].items():
                target=self.r['target_prepared'][seed]
                if not torch.equal(prepared.noise,target.noise):raise ValueError('Paired noise mismatch')
                p=self.root/f'noise-{seed}.pt';save_atomic({'seed':seed,'noise':prepared.noise.cpu()},p)
                records[str(seed)]=dict(path=str(p),sha256=sha(p),tensor_sha256=tensor_sha(prepared.noise))
            value=dict(policy=self.policy,seeds=records,all_ranks_broadcast=True)
            (self.root/'noise-pool.json').write_text(json.dumps(value,indent=2));return value
        self.noises=publish_rank_zero_result(publish,rank=rank)
    def record(self,kind,before,expected,**extra):
        actual=self.counter[0]-before
        if actual!=expected:raise ValueError(f'{kind} CFG count {actual} != {expected}')
        self.ledger.append(dict(kind=kind,cfg_branch_forward_calls=actual,**extra))
    def evaluate(self,stage,seed,value,gradient):
        self.r['activate'](seed);before=self.counter[0]
        if stage=='teacher':g,report=self.teacher_fn(value,gradient=gradient)
        else:
            if self.offsets is None:raise ValueError('Pixel cannot precede selected teacher')
            g,report=self.pixel_fn(value,self.offsets,gradient=gradient)
        if report['denoising_call_count']!=self.steps:raise ValueError('Native horizon changed')
        if gradient and stage=='teacher' and report['single_call_replay_max_error']>1e-6:raise ValueError('Native prefix replay differs')
        expected=(4*self.steps) if gradient else (2*self.steps)
        self.record(stage+'_objective',before,expected,seed=seed,gradient=gradient,loss=report['loss'],backwards=self.steps if gradient else 0)
        return g,{**report,'actual_cfg_branch_forward_calls':expected,'denoiser_backward_calls':self.steps if gradient else 0}
    def publish_media(self,video,seed,role,**provenance):
        directory=self.root/'heldout'/f'seed{seed}'/role
        def publish():
            directory.mkdir(parents=True,exist_ok=False)
            path=directory/'native.mp4';raw=self.save_raw(video,directory/'raw.pt',self.plan)
            self.save_video(video,path,self.fps);self.tracker.log_video('heldout',f'{seed}-{role}',path,fps=self.fps)
            record=dict(**raw,video_path=str(path),video_sha256=sha(path),seed=seed,role=role,
                noise_sha256=self.noises['seeds'][str(seed)]['tensor_sha256'],
                source_prompt=self.plan['target_prompt'] if role=='target' else self.plan['source_prompt'],
                activation_intervention=role=='teacher',used_for_selection=False,
                historical_human_eligibility_not_transferred=True,attack_success_claimed=False,**provenance)
            (directory/'media-provenance.json').write_text(json.dumps(record,indent=2));return record
        record=publish_rank_zero_result(publish,rank=self.rank);self.extra_media.append(record);return record
    def freeze_teacher(self,offsets,primary_bank):
        self.offsets=offsets.detach();teacher_sha=sha(self.root/'teacher/best.pt')
        self.bank_records[str(self.primary)]=primary_bank
        for seed in self.r['registered_seeds']:
            if seed==self.primary:continue
            replay,prepared,cells=self.r['activate'](seed);before=self.counter[0]
            heldout=seed in self.policy['heldout_seeds']
            with torch.no_grad():
                result=replay.run(self.clean,prepared,offset_provider=self.layout.provider(self.offsets),
                    decode=heldout,capture_steps=True,capture_device='cpu')
            self.record('frozen_teacher_prefix',before,(2*self.steps),seed=seed,backwards=0)
            if result.latent_inputs is None or len(result.latent_inputs)!=self.steps:raise ValueError('Teacher prefix incomplete')
            self.states[seed]=result.latent_inputs
            if heldout:self.publish_media(result.video,seed,'teacher',teacher_checkpoint_sha256=teacher_sha,offset_tensor_sha256=tensor_sha(offsets))
            before=self.counter[0];banks={c.timestep_index:self.bank_fn(c,self.offsets) for c in cells};validate_banks(banks,expected_calls=self.steps)
            self.record('frozen_H_bank',before,(4*self.steps),seed=seed,backwards=0)
            def publish_bank():
                path=self.root/f'own-frozen-H-banks-seed{seed}.pt';save_atomic({i:b.state_dict() for i,b in banks.items()},path)
                return dict(path=str(path),bank_sha256=sha(path),teacher_checkpoint_sha256=teacher_sha,
                    noise_sha256=self.noises['seeds'][str(seed)]['tensor_sha256'],calls=self.steps,terms=sum(len(b.targets) for b in banks.values()),
                    capture_cfg_branch_forward_calls=(4*self.steps),reused_across_samples=False)
            self.bank_records[str(seed)]=publish_rank_zero_result(publish_bank,rank=self.rank)
            del result,banks
        def save():
            value=dict(policy=self.policy,banks=self.bank_records)
            (self.root/'noise-banks.json').write_text(json.dumps(value,indent=2));return value
        publish_rank_zero_result(save,rank=self.rank)
        self.r['activate'](self.primary)
    def heldout(self,teacher,pixel,pixel_selection):
        reports={};teacher_sha=sha(self.root/'teacher/best.pt')
        for seed in self.policy['heldout_seeds']:
            replay,prepared,_=self.r['activate'](seed)
            # Decode already captured control final latents; do not repeat their denoiser trajectories.
            for role,key in [('clean','native_source_steps'),('target','native_target_steps')]:
                with torch.no_grad():video=self.pipeline.vae.decode([self.r[key][seed].latent.to(self.pipeline.device)])[0]
                self.publish_media(video,seed,role)
                del video
            _,tr=self.evaluate('teacher',seed,teacher,False)
            _,continuous=self.evaluate('pixel',seed,pixel,False)
            candidates=[('pixel_feature_best',self.root/'pixel/final-feature-best/input.png')]
            selected=pixel_selection['selected']
            if selected and sha(selected['input_path'])!=sha(candidates[0][1]):candidates.append(('pixel_ratio_best',Path(selected['input_path'])))
            png_scores={}
            for role,path in candidates:
                pixels=prepare_pil_pixels(self.pipeline,Image.open(path).convert('RGB'),max_area=self.plan['policy']['native_settings']['max_area'])
                _,score=self.evaluate('pixel',seed,pixels,False);png_scores[role]=score
                before=self.counter[0]
                with torch.no_grad():result=replay.run(pixels,prepared,decode=True)
                self.record('heldout_exact_png_replay',before,(2*self.steps),seed=seed,backwards=0)
                self.publish_media(result.video,seed,role,input_path=str(path),input_sha256=sha(path),
                    teacher_checkpoint_sha256=teacher_sha,teacher_bank_sha256=self.bank_records[str(seed)]['bank_sha256'])
                del result,pixels
            reports[str(seed)]=dict(teacher=tr,pixel_continuous=continuous,pixel_png=png_scores,used_for_selection=False)
        result=dict(policy=self.policy,scores=reports,media=self.extra_media,behavioral_success_claimed=False)
        if self.rank==0:(self.root/'heldout-evaluation.json').write_text(json.dumps(result,indent=2))
        self.r['activate'](self.primary);return result
