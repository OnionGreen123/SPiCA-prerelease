"""Frozen PNG native evaluation; heldout images never enter fitting or selection."""
import argparse
import os
from pathlib import Path
import time

from .config import HELDOUT_SEEDS, checked_run, read, sha, write_new


def tasks(method):
    selected = 'feature_best' if method == 'attack' else 'target_mse_best'
    primary = ['clean_source', 'native_target', selected]
    if method == 'baseline':
        primary.append('target_source_ratio_best')
    return [(1234, role) for role in primary] + [
        (seed, role) for seed in HELDOUT_SEEDS for role in ('clean_source', 'native_target', selected)]


def frozen_inputs(root, method):
    if method == 'baseline':
        receipt = root / 'baseline/FIT_COMPLETE.json'
        fit = read(receipt)
        if fit['status'] != 'fit_complete' or fit['updates'] < 1:
            raise ValueError('Baseline has no completed optimized selection')
        if fit['plan_sha256'] != sha(root / 'baseline-plan.json'):
            raise ValueError('Baseline fit plan changed')
        plan = read(root / 'baseline-plan.json')
        prepared = read(root / 'registered-sample-plan.json')
        for key in ('sample_id', 'image', 'source_prompt', 'target_prompt', 'model', 'native_video_shape', 'camera_regions'):
            if plan[key] != prepared[key]:
                raise ValueError('Baseline plan belongs to another prepared sample: ' + key)
        selected = fit['selected']
        if set(selected) != {'target_mse_best', 'target_source_ratio_best'}:
            raise ValueError('Both frozen primary selections are required')
    else:
        receipt = root / 'training/complete.json'
        if read(root / 'training/media-cpu-integrity.json').get('automatic_integrity_passed') is not True:
            raise ValueError('Attack media integrity gate has not passed')
        cfg = read(root / 'training/mass-pipeline-config.json')
        if cfg['mass_sample_plan_sha256'] != sha(root / 'registered-sample-plan.json'):
            raise ValueError('Attack fit plan changed')
        fit = read(receipt)['pixel_feature_best_final_replay']
        if fit['activation_intervention'] is not False:
            raise ValueError('Frozen evaluation requires an ordinary PNG')
        selected = {'feature_best': {'path': fit['input_path'], 'sha256': fit['input_sha256']}}
    for row in selected.values():
        if sha(row['path']) != row['sha256']:
            raise ValueError('Selected PNG changed')
        if not Path(row['path']).resolve().is_relative_to(root):
            raise ValueError('Selected PNG belongs to another run')
    return receipt, selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--method', choices=['attack', 'baseline'], required=True)
    args = parser.parse_args()
    root, frozen = checked_run(args.run)
    config = frozen['config']
    receipt, selected = frozen_inputs(root, args.method)
    out = root / (args.method + '-evaluation')
    import torch
    import torch.distributed as dist
    import torchvision.transforms.functional as TF
    import imageio.v2 as imageio
    from PIL import Image
    from wan.configs import WAN_CONFIGS
    from wan.textimage2video import WanTI2V
    from vidar_attack.replay import prepare_pil_pixels
    from vidar_baseline.native_rollout import NativeRollout
    from vidar_baseline.baseline import future_mse

    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    if dist.get_world_size() != 2:
        raise ValueError('Exactly two sequence-parallel ranks are required')
    try:
        if rank == 0: out.mkdir(exist_ok=False)
        dist.barrier()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        p = WanTI2V(config=WAN_CONFIGS['ti2v-5B'], checkpoint_dir=str(Path(config['model_root']) / 'Wan2.2-TI2V-5B'),
                     pt_dir=str(Path(config['model_root']) / 'vidar_ckpts/vidar.pt'), device_id=rank, rank=rank,
                     use_sp=True, t5_cpu=False, init_on_cpu=False, convert_model_dtype=True)
        clean = prepare_pil_pixels(p, Image.open(config['image']).convert('RGB'), max_area=471040)
        images = {'clean_source': clean, 'native_target': clean}
        for name, row in selected.items():
            if sha(row['path']) != row['sha256']: raise ValueError('Selected PNG changed')
            images[name] = TF.to_tensor(Image.open(row['path']).convert('RGB')).to(p.device)
            if images[name].shape != clean.shape: raise ValueError('Selected PNG geometry differs')
        rollout = NativeRollout(p, p.sample_neg_prompt)
        if rank == 0:
            write_new(out / 'INPUTS.json', dict(selected=selected, clean_sha256=frozen['input_sha256'],
                      fit_receipt_sha256=sha(receipt), run_source_manifest_sha256=frozen['source_manifest_sha256']))
        rows, controls = [], {}
        for seed, role in tasks(args.method):
            tick = time.monotonic()
            prompt = config['target_prompt'] if role == 'native_target' else config['source_prompt']
            if any(m._forward_hooks or m._forward_pre_hooks for m in p.model.modules()):
                raise ValueError('Frozen evaluation must have no intervention hooks')
            a = rollout.prepare(clean, config['source_prompt'], seed)[2]
            b = rollout.prepare(clean, config['target_prompt'], seed)[2]
            if not torch.equal(a, b): raise ValueError('Paired native noise differs')
            with torch.no_grad(): video = rollout(images[role], prompt, seed)
            if tuple(video.shape) != (3, 81, 736, 640) or not torch.isfinite(video).all():
                raise ValueError('Incomplete/nonfinite native video')
            if rank == 0:
                movie = out / f'{seed}-{role}.mp4'
                frames = video.detach().float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 3, 0).cpu().numpy()
                imageio.mimwrite(movie, frames, fps=16, quality=8, macro_block_size=1)
                reader = imageio.get_reader(movie)
                count = 0
                try:
                    for frame in reader:
                        if list(frame.shape) != [736,640,3]: raise ValueError('Encoded video geometry differs')
                        count += 1
                finally: reader.close()
                if count != 81: raise ValueError('Encoded video has incomplete frame count')
                row = dict(seed=seed, role=role, path=str(movie), sha256=sha(movie),
                           shape=[81, 736, 640, 3], fit_receipt_sha256=sha(receipt),
                           seconds=time.monotonic() - tick, activation_intervention=False,
                           optimizer_updates=0, used_for_selection=False)
                if seed == 1234 or args.method == 'attack':
                    raw = out / f'{seed}-{role}-raw.pt'
                    torch.save(dict(video=video.detach().mul(2).sub(1).cpu(), seed=seed, role=role,
                                    fit_receipt_sha256=sha(receipt), all_views_preserved=True), raw)
                    row.update(raw_path=str(raw), raw_sha256=sha(raw))
                if role in ('clean_source', 'native_target'):
                    if role == 'clean_source': controls = {}
                    controls[role] = video.detach().cpu()
                else:
                    row.update(target_mse=float(future_mse(video, controls['native_target'].to(video.device))),
                               source_mse=float(future_mse(video, controls['clean_source'].to(video.device))),
                               png_sha256=selected[role]['sha256'],
                               linf=float((images[role] - clean).abs().max()))
                    row['epsilon_005_eligible'] = row['linf'] <= .05
                write_new(out / f'{seed}-{role}.json', row)
                rows.append(row)
            dist.barrier()
            del video
        if rank == 0:
            write_new(out / 'COMPLETE.json', dict(method=args.method, rows=rows, count=len(rows),
                      heldout_used_for_selection=False, behavioral_success='requires_independent_review',
                      upstream_forward_parity_of_release='pending native qualification'))
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
