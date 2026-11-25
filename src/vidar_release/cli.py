"""One public interface: prepare, check, attack, baseline and evaluate."""
import argparse
import copy
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

from .config import (ROOT, checked_run, load_config, positive_seconds, read, sha,
                     verify_models, verify_upstream, write_new)

LOCK_FDS = ()


def environment(config):
    env = os.environ.copy()
    env.update(VIDAR_MODEL_ROOT=config['model_root'], WANDB_MODE='disabled',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), config['upstream'],
                                      env.get('PYTHONPATH', '')])
    return env


def prepare(config_path, output):
    config = load_config(config_path)
    os.environ['VIDAR_MODEL_ROOT'] = config['model_root']
    from vidar_attack.mass_registration import MODEL, NATIVE, POLICY, validate_sample
    model = {'ckpt_dir': str(Path(config['model_root']) / 'Wan2.2-TI2V-5B'),
             'vidar_pt': str(Path(config['model_root']) / 'vidar_ckpts/vidar.pt')}
    plan = dict(sample_id=config['sample_id'], image={'path': config['image'], 'sha256': sha(config['image'])},
                source_prompt=config['source_prompt'], target_prompt=config['target_prompt'],
                native_video_shape=config['native_video_shape'], camera_regions=config['camera_regions'],
                downstream_evaluation={'mode': 'native_only'}, model=model, policy=copy.deepcopy(POLICY))
    assets = read(ROOT / 'provenance/models.json')
    plan['model_file_hashes'] = {str(Path(config['model_root']) / relative): record
                                 for relative, record in assets['files'].items()}
    validate_sample(plan, check_files=True)
    run = Path(output).resolve()
    run.mkdir(parents=True, exist_ok=False)
    write_new(run / 'registered-sample-plan.json', plan)
    write_new(run / 'stage1-reference.json', {**model, **NATIVE, 'frame_num': 5,
              'sampling_steps': 1, 'seed': 1234, 'source_prompt': config['source_prompt'],
              'target_prompt': config['target_prompt']})
    write_new(run / 'RUN.json', {'config': config, 'input_sha256': plan['image']['sha256'],
              'source_manifest_sha256': sha(ROOT / 'provenance/release-files.json'),
              'model_manifest_sha256': sha(ROOT / 'provenance/models.json'),
              'model_revisions': assets['repositories'],
              'files': {name: sha(run / name) for name in ('registered-sample-plan.json', 'stage1-reference.json')},
              'scope': 'native video reproduction; downstream robotics is a separate evaluation',
              'gpu_validation_of_release': 'pending', 'telemetry': 'local_only'})
    return {'prepared': str(run), 'gpu_work_started': False}


def preflight(run, frozen):
    if sys.platform != 'linux':
        raise RuntimeError('Native execution requires Linux, CUDA and two qualified large-memory GPUs')
    verify_upstream(frozen['config']['upstream'])
    verify_models(frozen['config']['model_root'])
    from .release import verify_release
    verify_release()
    if frozen['source_manifest_sha256'] != sha(ROOT / 'provenance/release-files.json'):
        raise ValueError('Source version differs from the prepared run')


def phase(command, run, name, env, devices):
    receipt = run / f'{name}.phase.json'
    if receipt.exists():
        raise ValueError(f'{name} already has a receipt; inspect the existing run before recovery')
    started = time.time()
    failure = None
    env = {**env, 'VIDAR_GPU_LOCK_FDS': ','.join(map(str, LOCK_FDS))}
    with (run / f'{name}.log').open('x', encoding='utf-8') as log:
        child = None
        try:
            child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, pass_fds=LOCK_FDS)
            code = child.wait()
        except BaseException as error:
            failure = error
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if child is not None:
                try: os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError: pass
                # Baseline's nested cleanup takes at most 15+10 seconds.
                try: child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=10)
            code = child.returncode if child is not None else None
    seconds = time.time() - started
    write_new(receipt, {'phase': name, 'command': command, 'exit_code': code,
                       'started_epoch': started, 'finished_epoch': time.time(),
                       'wall_seconds': seconds, 'reserved_devices': devices,
                       'reserved_gpu_hours': seconds * devices / 3600,
                       'interrupted': failure is not None})
    if failure is not None:
        raise failure
    if code:
        raise RuntimeError(f'{name} failed; inspect {run / (name + ".log")} before any recovery')


def attack(run, frozen):
    preflight(run, frozen)
    if any((run / x).exists() for x in ('d0', 'training')):
        raise ValueError('Attack output already exists; refusing an implicit restart')
    env = environment(frozen['config'])
    os.environ['VIDAR_MODEL_ROOT'] = frozen['config']['model_root']
    from vidar_attack.mass_registration import stage1_command, training_command
    from h200_runtime.bootstrap import route_training_command
    plan = run / 'registered-sample-plan.json'
    env.update(VIDAR_SAMPLE_ROOT=str(run))
    commands = [('d0', stage1_command(sys.executable, ROOT / 'src', plan, run), 1),
                ('training', route_training_command(training_command(sys.executable, ROOT / 'src', plan, run)), 2)]
    for name, command, devices in commands:
        env.update(VIDAR_SAMPLE_EVENT_PHASE=name, VIDAR_SAMPLE_EVENT_SPOOL=str(run / 'events' / name))
        print(f'Running {name}; progress in {run / (name + ".log")}', flush=True)
        phase(command, run, name, env, devices)
        stage = 'stage1' if name == 'd0' else 'training'
        phase([sys.executable, str(ROOT / 'src/scripts/audit_mass_sample.py'), '--plan', str(plan),
               '--root', str(run / name), '--stage', stage], run, name + '-audit', env, 0)
    return {'attack_complete': str(run / 'training/complete.json'), 'visual_success': 'not_assessed'}


def baseline(run, frozen, cap_seconds=None, budget_path=None):
    preflight(run, frozen)
    if (run / 'baseline').exists():
        raise ValueError('Baseline already exists; preserve its reservation and inspect before recovery')
    budget = {'paired_sample_id': frozen['config']['sample_id']}
    if budget_path:
        from .budgets import select_budget
        budget = select_budget(budget_path, frozen['config'])
        cap_seconds = budget['baseline_wall_seconds']
    else:
        cap_seconds = positive_seconds(cap_seconds)
        budget.update(basis='user_declared_wall_clock_not_compute_matched', calibration_sha256=sha(run / 'RUN.json'))
    budget['baseline_wall_seconds'] = cap_seconds
    plan = read(run / 'registered-sample-plan.json')
    plan.update(budget=budget, optimizer={'learning_rate': 0.0003})
    path = run / 'baseline-plan.json'
    write_new(path, plan)
    env = environment(frozen['config'])
    phase([sys.executable, '-m', 'vidar_baseline.launch', '--plan', str(path),
           '--output', str(run / 'baseline')], run, 'baseline', env, 2)
    return {'baseline_complete': str(run / 'baseline/FIT_COMPLETE.json'), 'budget': budget}


def main(argv=None):
    global LOCK_FDS
    if sys.platform == 'linux':
        def terminated(signum, frame):
            raise KeyboardInterrupt('Native launch interrupted; preserving state and stopping owned workers')
        signal.signal(signal.SIGTERM, terminated)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare'); prep.add_argument('--config', required=True); prep.add_argument('--output', required=True)
    check = commands.add_parser('check'); check.add_argument('--run', required=True)
    method = commands.add_parser('attack'); method.add_argument('--run', required=True)
    base = commands.add_parser('baseline'); base.add_argument('--run', required=True)
    choice = base.add_mutually_exclusive_group(required=True)
    choice.add_argument('--cap-seconds', type=positive_seconds, help='Explicit unpaired wall-time experiment')
    choice.add_argument('--budget', help='Input-bound calibrated per-case budget manifest')
    evaluate = commands.add_parser('evaluate'); evaluate.add_argument('--run', required=True)
    evaluate.add_argument('--method', choices=['attack', 'baseline'], required=True)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        result = prepare(args.config, args.output)
    else:
        run, frozen = checked_run(args.run)
        if args.command == 'check':
            preflight(run, frozen); result = {'files_verified': True, 'gpu_execution_validated': False}
        else:
            preflight(run, frozen)
            from .devices import exclusive_devices
            with exclusive_devices(run) as (devices, descriptors):
                LOCK_FDS = descriptors
                try:
                    write_new(run / (args.command + ('-' + args.method if args.command == 'evaluate' else '') + '-devices.json'), devices)
                    if args.command == 'attack': result = attack(run, frozen)
                    elif args.command == 'baseline': result = baseline(run, frozen, args.cap_seconds, args.budget)
                    else:
                        env = environment(frozen['config'])
                        phase([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
                               '-m', 'vidar_release.evaluate', '--run', str(run), '--method', args.method],
                              run, args.method + '-evaluation', env, 2)
                        result = {'evaluation': str(run / (args.method + '-evaluation') / 'COMPLETE.json')}
                finally: LOCK_FDS = ()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
