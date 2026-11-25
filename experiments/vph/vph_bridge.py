"""Unmodified public VPH-v2 loss with a small native ViDAR denoise facade.

Only the published function definition is loaded, avoiding unavailable imports
of the authors' dataset and external attack package. The definition is not edited.
"""
import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn.functional as F

UPSTREAM_SHA256 = '9b8650eb77a4d6c0417a0c463eb2b82d9bd624723bf1778fbe07954f9c1f4100'
_path = Path(__file__).parent/'upstream/attack_crossattn_v2.py'
_source = _path.read_bytes()
assert hashlib.sha256(_source).hexdigest() == UPSTREAM_SHA256
_tree = ast.parse(_source, filename=str(_path))
_node, = [n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name == 'compute_attack_loss']
_namespace = {'torch': torch, 'F': F}
exec(compile(ast.Module(body=[_node], type_ignores=[]), str(_path), 'exec'), _namespace)
author_velocity_loss = _namespace['compute_attack_loss']


@dataclass
class PromptCondition:
    context: torch.Tensor
    gt_frames: torch.Tensor

    def to_dict(self, skip_underscore=False):
        return dict(context=self.context, gt_frames=self.gt_frames)


class VidarFacade:
    """Native input conditioning plus Cosmos' default conditional output rule.

Native ViDAR requires timestep zero at the first conditioning frame. This is
the explicit model-specific difference from the configurable Cosmos timestep.
"""
    def __init__(self, model):
        self.net = model
        self.tensor_kwargs = dict(device=next(model.parameters()).device, dtype=torch.bfloat16)
        self.last_t = None

    def denoise(self, noise, xt_B_C_T_H_W, timesteps_B_T, condition):
        assert xt_B_C_T_H_W.shape[0] == 1
        xt = xt_B_C_T_H_W[0]
        gt = condition.gt_frames[0].type_as(xt)
        xt = torch.cat((gt[:, :1], xt[:, 1:]), dim=1)
        tokens_per_frame = xt.shape[-2]*xt.shape[-1]//4
        times = timesteps_B_T.float().repeat_interleave(tokens_per_frame, dim=1)
        self.last_t = float(timesteps_B_T[0, -1])/1000
        times = torch.cat((torch.zeros_like(times[:, :tokens_per_frame]), times[:, tokens_per_frame:]), 1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            value = self.net([xt], t=times, context=[condition.context], seq_len=times.shape[1])[0].float()
        # Match default public Cosmos denoise_replace_gt_frames=True.
        condition_velocity = noise[0, :, :1].float()-condition.gt_frames[0, :, :1].float()
        return torch.cat((condition_velocity, value[:, 1:]), 1).unsqueeze(0)


def velocity_loss(facade, latent, clean, source_context, target_context, probe_state=None):
    """The author function owns fresh noise/timestep sampling when probe=None."""
    batch = latent.unsqueeze(0)
    target = clean.unsqueeze(0)
    loss, cleanup = author_velocity_loss(
        facade, batch, PromptCondition(source_context, batch), batch.shape[2],
        target, PromptCondition(target_context, target), skip_latent=True,
        num_latent_conditional_frames=1, loss_type='velocity',
        probe_state=probe_state, target_ref='clean')
    cleanup()
    return loss
