#!/usr/bin/env python3
"""Run regression suites and archive component errors and payload measurements."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    suite = unittest.defaultTestLoader.discover(str(ROOT/'tests/local_tests/heterosp'))
    with (args.output/'tests.txt').open('w') as stream:
        result = unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    module = sys.modules['test_sparse_execution']
    records = module.SparseExecutionTests.records
    (args.output/'attention.json').write_text(json.dumps(records,indent=2))
    source_paths = list((ROOT/'fastvideo/attention/heterosp').glob('*.py')) + [
        ROOT/'fastvideo/models/dits/minimax_h3.py', ROOT/'fastvideo/attention/ring_attention.py']
    info = dict(passed=result.wasSuccessful(), tests=result.testsRun, skipped=len(result.skipped),
                torch=torch.__version__, device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
                gpu_count=torch.cuda.device_count(),
                git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                worktree=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                evidence_scope='component correctness; no multi-GPU performance or generated-video quality claims')
    (args.output/'environment.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,output=str(args.output)),indent=2))
    if not result.wasSuccessful():
        print((args.output/'tests.txt').read_text())
        raise SystemExit(1)


if __name__ == '__main__':
    main()
