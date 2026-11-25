"""Isolated CPU suites for the additional protocols; never launches inference."""
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','WANDB_MODE':'disabled','PYTHONDONTWRITEBYTECODE':'1'}
for relative in ('experiments/forge/package/code/test_port.py',
                 'tests/experiments/test_forge_contract.py',
                 'tests/experiments/test_robustness_contract.py',
                 'tests/experiments/test_ablation_contract.py',
                 'tests/experiments/test_vph_contract.py',
                 'tests/experiments/test_idm_contract.py'):
    subprocess.run([sys.executable,'-B',str(ROOT/relative)],env=env,check=True)
