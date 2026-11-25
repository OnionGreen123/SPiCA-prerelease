"""Launch one frozen VPH case on a single unoccupied physical GPU (Linux)."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from campaign import HERE, REPO, read, sha, verify_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--case', choices=[f'{i:02}' for i in range(1,40)], required=True)
    parser.add_argument('--gpu', required=True, help='Physical GPU UUID from nvidia-smi -L')
    parser.add_argument('--resume', action='store_true', help='Explicitly resume an incomplete case, never auto-retry')
    parser.add_argument('--qualification', action='store_true', help='Two updates/two videos in a separate output')
    parser.add_argument('--timeout-seconds', type=int, default=21600)
    args = parser.parse_args()
    if sys.platform != 'linux': raise RuntimeError('Native execution requires Linux/CUDA')
    root = args.workspace.resolve()
    if read(root/'BINDINGS.json')['source_seal'] != verify_source():
        raise ValueError('Workspace belongs to a different source seal')
    env = dict(os.environ, SPICA_WORKSPACE=str(root), CUDA_VISIBLE_DEVICES=args.gpu,
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled')
    output = root/('qualification-vph' if args.qualification else 'vph')/args.case
    command = [sys.executable, '-u', '-B', str(HERE/'run_case.py'), '--config', str(root/'configs'/f'{args.case}.json'), '--output', str(output)]
    if args.resume: command.append('--resume')
    if args.qualification: command.append('--qualification')
    sys.path.insert(0,str(REPO/'src'))
    from vidar_release.processes import interrupt_on_termination, stop_owned_group
    with interrupt_on_termination():
        subprocess.run([sys.executable, str(HERE/'preflight.py'), '--workspace', str(root)],
                       env=env, check=True, timeout=600)
        child = subprocess.Popen(command,env=env,start_new_session=True)
        try:
            code = child.wait(timeout=args.timeout_seconds)
            if code: raise RuntimeError(f'Case failed ({code}); evidence preserved in {output}')
            receipt = output/('QUALIFICATION_PASS.json' if args.qualification else 'COMPLETE.json')
            if not receipt.exists(): raise RuntimeError('Worker exited without a completion receipt')
        finally:
            stop_owned_group(child)


if __name__ == '__main__': main()
