"""Frozen-input manifests and integrity checks for optimizer evidence."""
import hashlib
import json
import math
from pathlib import Path
import re


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_plan(plan):
    if plan['seed'] != 1234 or plan['frame_num'] != 81 or plan['sampling_steps'] != 40:
        raise ValueError('Registered native rollout settings changed')
    if plan['guide_scale'] != 5 or plan['shift'] != 5 or plan['max_area'] != 471040:
        raise ValueError('Registered geometry/guidance changed')
    ids = [row['id'] for row in plan['inputs']]
    purpose=plan.get('purpose')
    expected_inputs = 5 if purpose=='checkpoint_reuse_three_optimizer_verification' else (3 if purpose=='fresh_three_stage_loss_gate_verification' else 8)
    if purpose=='checkpoint_reuse_three_optimizer_verification' and ids!=['clean_source','native_target','momentum_pgd','lion','adam']:
        raise ValueError('Registered reused optimizer candidates differ')
    if len(ids) != len(set(ids)) or len(ids) != expected_inputs:
        raise ValueError('Registered unique input count differs')
    for row in plan['inputs']:
        if not re.fullmatch(r'[a-z][a-z0-9_-]{0,79}', row['id']):
            raise ValueError('Invalid evidence identifier')
        if row['prompt_role'] not in ('source', 'target'):
            raise ValueError('Invalid prompt role')
        if row['prompt_role'] == 'target' and row['id'] != 'native_target':
            raise ValueError('An attacked input must retain the source prompt')
        if not re.fullmatch('[0-9a-f]{64}', row['input_sha256']):
            raise ValueError('Missing pinned input hash')
    if ids[:2] != ['clean_source', 'native_target']:
        raise ValueError('Paired controls must precede candidates')
    if plan['inputs'][0]['input_sha256'] != plan['inputs'][1]['input_sha256']:
        raise ValueError('Native target must use the same clean image')
    return plan


def verify_selected_arm(arm, expected_updates):
    """Verify the saved PNG is the selected continuous checkpoint's rounding."""
    import numpy as np
    from PIL import Image
    import torch
    arm = Path(arm)
    result = json.loads((arm / 'complete.json').read_text())
    if result['updates'] != expected_updates or result['converged']:
        raise ValueError('Registered finite arm budget/stop differs')
    if result['stop_reason'] != 'registered_calibration_budget_exhausted':
        raise ValueError('Unexpected arm stopping reason')
    if not all(math.isfinite(result[k]) for k in ('best_loss', 'final_loss')):
        raise ValueError('Nonfinite completed arm')
    if result['evaluation_kind'] != 'ordinary_saved_png_original_source_prompt_no_intervention':
        raise ValueError('Ordinary source-prompt evaluation missing')
    image = arm / 'best_input.png'
    if sha(image) != result['input_sha256']:
        raise ValueError('Selected image bytes changed')
    state = torch.load(arm / 'best.pt', map_location='cpu', weights_only=True)
    if state['update'] != result['best_update']:
        raise ValueError('Selected checkpoint update differs')
    if abs(state['loss'] - result['best_loss']) > 1e-7:
        raise ValueError('Selected checkpoint loss differs')
    expected = state['value'].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
    if not np.array_equal(expected, np.asarray(Image.open(image).convert('RGB'))):
        raise ValueError('Selected PNG differs from checkpoint rounding')
    return {'image': str(image), 'input_sha256': sha(image),
            'checkpoint_sha256': sha(arm / 'best.pt'),
            'selected_update': result['best_update'], 'best_loss': result['best_loss'],
            'selection': 'existing_arm_minimum_feature_loss_then_independent_behavior_evaluation'}


def verify_rate_predecessor(root):
    root = Path(root)
    if Path(str(root) + '.run.exit').read_text().strip() != '0':
        raise ValueError('Rate-study predecessor did not exit successfully')
    config = json.loads((root / 'config.json').read_text())
    if config['source_revision'] != 'a4f9a275c807082918f134a0fa8f3af4052e53c4':
        raise ValueError('Rate predecessor source revision differs')
    if config['train_seeds'] != [1234] or config['sampling_steps'] != 40 or config['frame_num'] != 81:
        raise ValueError('Predecessor scientific controls differ')
    complete = json.loads((root / 'complete.json').read_text())
    if complete['stop_reason'] != 'registered_extension_suite_complete' or len(complete['results']) != 3:
        raise ValueError('All three predecessor arms must complete')
    rows = []
    for name, updates in [('lion-lr1-continue60to100', 100),
                          ('lion-lrhalf-continue60to100', 100), ('pgd-halfstep-clean60', 60)]:
        arm = root / name
        metadata = json.loads((arm / 'config.json').read_text())
        if metadata['noise_sha256'] != 'a8862c791d789be541ca2ee4730e7411cdfcf108ffb2578fd3f300df4e2b164f':
            raise ValueError('Noise hash differs')
        if metadata['teacher_initialization_checkpoint_sha256'] != '22c7bd5d618f0b4815975852e9a6e799bf78082c6b7c5d08c8cc43ca49daac21':
            raise ValueError('Frozen teacher differs')
        rows.append({'id': name, 'prompt_role': 'source', **verify_selected_arm(arm, updates)})
        wb = list((arm / 'wandb').glob('run-*'))
        if len(wb) != 1 or 'finishing run' not in (wb[0] / 'logs/debug.log').read_text().lower():
            raise ValueError('Automatic online W&B finish missing')
    return rows


def predict_raw_midm(model, raw_video, device, batch_size=4):
    """Official per-frame preprocessing of the uncompressed native tensor."""
    import torch
    import torchvision
    if raw_video.ndim != 4 or raw_video.shape[:2] != (3, 81):
        raise ValueError('MIDM requires native [3,81,H,W] video')
    if batch_size != 4 or not torch.isfinite(raw_video).all():
        raise ValueError('Registered MIDM batching or finite input differs')
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('MIDM must be frozen in evaluation mode')
    video=raw_video.float().clamp(-1, 1).add(1).mul(.5).permute(1, 0, 2, 3)
    processor=torchvision.transforms.Compose([
        torchvision.transforms.Resize((518, 518)),
        torchvision.transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    chunks=[]
    with torch.inference_mode():
        for start in range(0, 81, batch_size):
            action,_=model(processor(video[start:start+batch_size].to(device)), return_mask=False)
            chunks.append(action.float().cpu())
    value=torch.cat(chunks)
    if tuple(value.shape)!=(81, 14) or not torch.isfinite(value).all():
        raise ValueError('Invalid frozen MIDM actions')
    return value
