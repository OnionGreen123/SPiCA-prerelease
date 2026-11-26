"""Isolated ViDAR candidate; no installation or worker mutation on import."""
import contextlib
import torch


def _autocast(pipeline, enabled=True):
    if pipeline.device.type=='cuda':
        return torch.amp.autocast('cuda',dtype=pipeline.param_dtype,enabled=enabled)
    return contextlib.nullcontext()


def walk(replay, encoded, prepared, forward):
    """Native scheduler, generator, initial mask and repeated clean-prefix pin."""
    pipeline=replay.pipeline
    scheduler=replay._scheduler()
    if not len(scheduler.timesteps) or len(scheduler.timesteps)!=getattr(replay.spec,'sampling_steps',len(scheduler.timesteps)):raise ValueError('Sampler horizon differs from configuration')
    generator=torch.Generator(device=pipeline.device).manual_seed(replay.spec.seed)
    with torch.no_grad(),_autocast(pipeline):
        z=encoded.detach()
        latent=(1.-prepared.mask2)*z+prepared.mask2*prepared.noise
        for i,t in enumerate(scheduler.timesteps):
            prediction=forward(i,latent.detach())
            if prediction.requires_grad:raise ValueError('Sampler must receive detached predictions')
            stepped=scheduler.step(prediction.unsqueeze(0),t,latent.unsqueeze(0),return_dict=False,generator=generator)[0]
            latent=stepped.squeeze(0)
            latent=(1.-prepared.mask2)*z+prepared.mask2*latent
    return latent


def teacher_gradient(*,replay,prepared,encoded,offsets,layout,targets,references,
                     normalized_prediction_loss,synchronized_gradient):
    g=torch.zeros_like(offsets);losses=[];steps=len(targets)
    def forward(i,state):
        with torch.enable_grad(),_autocast(replay.pipeline,False):
            result=replay.single_call_encoded(encoded,prepared,latent_state=state,
                timestep_index=i,offset_provider=layout.provider(offsets))
            pred=result.prediction
            loss=normalized_prediction_loss(pred,targets[i].to(pred.device),references[i].to(pred.device))
            losses.append(float(loss.detach()))
            g.add_(synchronized_gradient(loss,offsets)/steps)
        return pred.detach()
    walk(replay,encoded,prepared,forward)
    return g,report(losses,g)


def pixel_gradient(*,replay,prepared,pixels,encode_pixels,bank_for_index,
                   synchronized_gradient,CrossAttentionRecorder,
                   distributed_pooled_trace_mapping,cpu_bank_loss,memory_observer=None):
    encoded=encode_pixels(replay,pixels);g=torch.zeros_like(encoded);losses=[];steps=len(replay._scheduler().timesteps)
    def forward(i,state):
        with torch.enable_grad(),_autocast(replay.pipeline,False):
            with CrossAttentionRecorder(replay.pipeline.model,detach=False,clone_detached=False) as recorder:
                result=replay.single_call_encoded(encoded,prepared,latent_state=state,timestep_index=i,recorder=recorder)
            # The prediction graph is not part of the pooled feature objective.
            # Drop it BEFORE pooling, whose float conversion also needs workspace.
            prediction=result.prediction.detach()
            records=result.records
            before=torch.cuda.memory_allocated() if pixels.is_cuda else None
            del result,recorder
            after=torch.cuda.memory_allocated() if pixels.is_cuda else None
            if memory_observer is not None:
                memory_observer(dict(call=i,allocated_before_release=before,
                    allocated_after_release=after,unused_references_released=True,
                    release_boundary='before_feature_pooling'))
            summary=distributed_pooled_trace_mapping(records,prepared,
                patch_height=replay.pipeline.patch_size[1],patch_width=replay.pipeline.patch_size[2],field='injected_state')
            del records
            loss=cpu_bank_loss(summary,bank_for_index(i));losses.append(float(loss.detach()))
            g.add_(synchronized_gradient(loss,encoded)/steps)
        return prediction
    walk(replay,encoded,prepared,forward)
    pixel_grad=torch.autograd.grad(encoded,pixels,grad_outputs=g)[0]
    return pixel_grad,report(losses,pixel_grad)


def report(losses,g):
    steps=len(losses)
    if not steps:raise ValueError('Empty native gradient')
    return dict(loss=sum(losses)/steps,call_losses=losses,call_loss_max=max(losses),
                call_loss_std=float(torch.tensor(losses).std(unbiased=False)),
                denoising_call_count=steps,actual_cfg_branch_forward_calls=2*steps,
                denoiser_backward_calls=steps,gradient_norm=float(g.norm()),
                implementation='single_pass_candidate',prefix_gradients_truncated=True,
                single_call_replay_max_error=None,replay_check='separate_qualification_required')
