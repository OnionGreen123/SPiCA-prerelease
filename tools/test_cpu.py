"""Run deterministic CPU tests without model downloads, network or CUDA."""
import os
from pathlib import Path
import socket
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['WANDB_MODE'] = 'disabled'
sys.path.insert(0, str(ROOT / 'src'))
import torch


def forbidden(*args, **kwargs):
    raise AssertionError('CPU tests must not initialize CUDA or open network connections')


torch.cuda._lazy_init = forbidden
socket.create_connection = forbidden
torch.set_num_threads(2)
suite = unittest.TestSuite()
for folder in ('attack', 'baseline', 'release'):
    directory = ROOT / 'tests' / folder
    if directory.is_dir():
        sys.path.insert(0, str(directory))
        suite.addTests(unittest.TestLoader().discover(str(directory), pattern='test_*.py'))
result = unittest.TextTestRunner(verbosity=2).run(suite)
if torch.cuda.is_initialized():
    raise AssertionError('Unexpected CUDA initialization')
sys.exit(0 if result.wasSuccessful() else 1)
