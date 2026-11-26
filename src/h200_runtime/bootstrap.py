"""Install the recorded production objective adapter in this isolated runtime."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

SOURCE = Path(__file__).resolve().parents[1]
PACKAGE = SOURCE.parent


def validate_rank_environment(env):
    world = int(env.get('WORLD_SIZE', '0'))
    local_world = int(env.get('LOCAL_WORLD_SIZE', '0'))
    rank = int(env.get('RANK', '-1'))
    local_rank = int(env.get('LOCAL_RANK', '-1'))
    if world != 2 or local_world != 2 or rank not in (0, 1) or local_rank != rank:
        raise ValueError('Expected exactly two local sequence-parallel ranks on one host')
    return rank


def route_training_command(command, source=SOURCE):
    target = str(Path(source) / 'scripts/run_vidar_onpolicy_fulltrajectory_sp.py')
    cmd = list(command)
    if cmd.count(target) != 1 or '--nproc_per_node=2' not in cmd:
        raise ValueError('Unexpected two-rank training command')
    index = cmd.index(target)
    cmd[index:index+1] = [str(Path(source) / 'scripts/h200_rank_bootstrap.py'), target]
    return cmd


def install_audit():
    import vidar_attack
    name = 'vidar_attack.conservative_audit'
    path = SOURCE / 'h200_runtime/optimized_conservative_audit.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    vidar_attack.conservative_audit = module


def install():
    install_audit()
    import vidar_attack.noise_pool_runtime as native
    from .production_pool import make_pool_runtime
    profile = PACKAGE / 'EXECUTION_PROFILE.json'
    digest = hashlib.sha256(profile.read_bytes()).hexdigest()
    ref = str(profile) + '#sha256=' + digest
    native.PoolRuntime = make_pool_runtime(native.PoolRuntime, ref)
    return ref


def main():
    rank = validate_rank_environment(os.environ)
    target = Path(sys.argv[1]).resolve()
    if target != SOURCE / 'scripts/run_vidar_onpolicy_fulltrajectory_sp.py':
        raise ValueError('Unexpected rank entry point')
    ref = install()
    root = Path(os.environ['VIDAR_SAMPLE_ROOT'])
    receipt = dict(pid=os.getpid(), rank=rank, world_size=2,
                   execution_profile=ref, hardware_target='two sequence-parallel NVIDIA GPUs',
                   deterministic_backward=False,
                   hardware_parity_requires_separate_GPU_receipt=True)
    with (root / f'h200-runtime-rank{rank}.json').open('x', encoding='utf-8') as f:
        json.dump(receipt, f, indent=2)
    sys.argv = sys.argv[1:]
    runpy.run_path(str(target), run_name='__main__')
