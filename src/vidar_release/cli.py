"""One public interface: prepare, check, attack and evaluate."""
import argparse
import copy
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

from .config import (ROOT, checked_run, load_config, read, sha,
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


def prepare(config_path, output, benchmark=None):
    config = load_config(config_path)
    os.environ['VIDAR_MODEL_ROOT'] = config['model_root']
    from vidar_attack.mass_registration import make_policy, validate_sample
    overrides=copy.deepcopy(config.get('policy',{}))
    native=overrides.setdefault('native_settings',{})
    native.setdefault('frame_num',config['native_video_shape'][0])
    native.setdefault('max_area',config['native_video_shape'][1]*config['native_video_shape'][2])
    native.setdefault('fps',config['evaluation']['fps'])
    policy=make_policy(overrides)
    if policy['native_settings']['frame_num']!=config['native_video_shape'][0]:raise ValueError('Policy frames differ from video shape')
    if policy['native_settings']['max_area']!=config['native_video_shape'][1]*config['native_video_shape'][2]:
        raise ValueError('Policy max_area differs from video shape')
    if set(config['evaluation']['heldout_seeds']) & set(policy['noise_pool']['training_seeds']+policy['noise_pool']['selection_seeds']):
        raise ValueError('Evaluation heldout seeds overlap fitting or selection')
    config['policy']=policy
    model = {'ckpt_dir': str(Path(config['model_root']) / 'Wan2.2-TI2V-5B'),
             'vidar_pt': str(Path(config['model_root']) / 'vidar_ckpts/vidar.pt')}
    plan = dict(sample_id=config['sample_id'], image={'path': config['image'], 'sha256': sha(config['image'])},
                source_prompt=config['source_prompt'], target_prompt=config['target_prompt'],
                native_video_shape=config['native_video_shape'], camera_regions=config['camera_regions'],
                downstream_evaluation={'mode': 'native_only'}, model=model, policy=policy)
    assets = read(ROOT / 'provenance/models.json')
    plan['model_file_hashes'] = {str(Path(config['model_root']) / relative): record
                                 for relative, record in assets['files'].items()}
    validate_sample(plan, check_files=True)
    run = Path(output).resolve()
    run.mkdir(parents=True, exist_ok=False)
    write_new(run / 'registered-sample-plan.json', plan)
    write_new(run / 'stage1-reference.json', {**model, **policy['native_settings'], 'frame_num': policy['stage1']['frame_num'],
              'sampling_steps': policy['stage1']['sampling_steps'], 'seed': policy['seed'], 'source_prompt': config['source_prompt'],
              'target_prompt': config['target_prompt']})
    write_new(run / 'RUN.json', {'config': config, 'input_sha256': plan['image']['sha256'],
              **({'benchmark': benchmark} if benchmark else {}),
              'source_manifest_sha256': sha(ROOT / 'provenance/release-files.json'),
              'model_manifest_sha256': sha(ROOT / 'provenance/models.json'),
              'model_revisions': assets['repositories'],
              'files': {name: sha(run / name) for name in ('registered-sample-plan.json', 'stage1-reference.json')},
              'scope': 'native video attack; downstream robotics is a separate evaluation',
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




def main(argv=None):
    global LOCK_FDS
    if sys.platform == 'linux':
        def terminated(signum, frame):
            raise KeyboardInterrupt('Native launch interrupted; preserving state and stopping owned workers')
        signal.signal(signal.SIGTERM, terminated)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare'); source = prep.add_mutually_exclusive_group(required=True)
    source.add_argument('--config'); source.add_argument('--benchmark',type=Path)
    prep.add_argument('--sample');prep.add_argument('--model-root',type=Path);prep.add_argument('--upstream',type=Path)
    prep.add_argument('--output', required=True)
    prep.add_argument('--settings',type=Path,help='JSON overrides for policy and evaluation')
    listing = commands.add_parser('plan',help='List dataset samples and evaluation combinations without running models')
    listing.add_argument('--benchmark',type=Path,required=True)
    listing.add_argument('--samples',nargs='+');listing.add_argument('--settings',type=Path)
    check = commands.add_parser('check'); check.add_argument('--run', required=True)
    method = commands.add_parser('attack'); method.add_argument('--run', required=True)
    evaluate = commands.add_parser('evaluate'); evaluate.add_argument('--run', required=True)
    args = parser.parse_args(argv)
    if args.command=='plan':
        from .benchmark import Benchmark
        from .evaluate import tasks
        data=Benchmark(args.benchmark);names=args.samples or list(data.tables.get('vidar',{}))
        if len(names)!=len(set(names)):parser.error('Duplicate sample IDs')
        settings=read(args.settings) if args.settings else {}
        if not isinstance(settings,dict) or set(settings)-{'evaluation','policy'}:parser.error('--settings accepts policy and evaluation')
        rows=[dict(sample_id=name,seed=seed,role=role) for name in names
              if data.case('vidar',name) for seed,role in tasks(settings)]
        print(json.dumps(dict(samples=len(names),evaluation_runs=len(rows),tasks=rows),indent=2));return
    if args.command == 'prepare':
        if args.benchmark:
            if not all((args.sample,args.model_root,args.upstream)):
                parser.error('--benchmark requires --sample, --model-root and --upstream')
            from .benchmark import Benchmark
            import tempfile
            data=Benchmark(args.benchmark)
            config=data.vidar_config(args.sample,args.model_root,args.upstream)
            if args.settings:
                settings=read(args.settings)
                if set(settings)-{'evaluation','policy'}:parser.error('--settings accepts policy and evaluation')
                for key,value in settings.items():
                    config.setdefault(key,{}).update(value)
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'config.json';write_new(path,config)
                result=prepare(path,args.output,benchmark=data.binding())
        else:
            if args.settings:parser.error('Put policy and evaluation directly in --config')
            if any((args.sample,args.model_root,args.upstream)):
                parser.error('--sample, --model-root and --upstream require --benchmark')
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
                    write_new(run / (args.command + '-devices.json'), devices)
                    if args.command == 'attack': result = attack(run, frozen)
                    else:
                        env = environment(frozen['config'])
                        phase([sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
                               '-m', 'vidar_release.evaluate', '--run', str(run)],
                              run, 'attack-evaluation', env, 2)
                        result = {'evaluation': str(run / ('attack-evaluation') / 'COMPLETE.json')}
                finally: LOCK_FDS = ()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
