#!/usr/bin/env python3
"""Import/source provenance check; optional short GPU backward pass or NCCL check."""
import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--distributed', action='store_true')
    args = parser.parse_args()
    names = {
        'torch': 'torch', 'torchvision': 'torchvision', 'transformers': 'transformers',
        'peft': 'peft', 'accelerate': 'accelerate', 'trl': 'trl', 'deepspeed': 'deepspeed',
        'datasets': 'datasets', 'pyarrow': 'pyarrow', 'av': 'av', 'decord': 'decord',
        'qwen-vl-utils': 'qwen_vl_utils', 'h5py': 'h5py', 'ms-swift': 'swift',
    }
    versions = {}
    for package, module in names.items():
        print(f'Checking {package} ...', file=sys.stderr, flush=True)
        importlib.import_module(module)
        versions[package] = importlib.metadata.version(package)
    import swift
    import torch
    from transformers import Qwen3_5ForConditionalGeneration  # noqa: F401
    from swift.pipelines import sft_main  # noqa: F401

    assert Path(sys.prefix).resolve() == Path(os.environ['WM_VENV']).resolve()
    expected = Path(os.environ['SWIFT_DIR']).resolve() if os.environ.get('SWIFT_DIR') else Path(sys.prefix).resolve()
    source = Path(swift.__file__).resolve()
    assert source.is_relative_to(expected), f'Wrong Swift import: {source} (expected under {expected})'
    report = {'python': sys.version, 'executable': sys.executable, 'swift_source': str(source),
              'versions': versions, 'cuda_runtime': torch.version.cuda,
              'visible_gpus': torch.cuda.device_count()}
    if args.gpu or args.distributed:
        print('Checking CUDA BF16 backward ...', file=sys.stderr, flush=True)
        assert torch.cuda.is_available(), 'CUDA unavailable in this container'
        local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        torch.cuda.set_device(local_rank)
        x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        loss = (x @ x.T).float().square().mean()
        loss.backward()
        assert torch.isfinite(x.grad).all()
        report['bf16_backward'] = 'passed'
        if args.distributed:
            print('Checking NCCL all-reduce ...', file=sys.stderr, flush=True)
            import datetime
            import torch.distributed as dist
            dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=90))
            value = torch.tensor([float(dist.get_rank() + 1)], device='cuda')
            dist.all_reduce(value)
            count = dist.get_world_size()
            assert value.item() == count * (count + 1) / 2
            report['nccl_world_size'] = count
            dist.destroy_process_group()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
