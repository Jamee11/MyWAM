#!/usr/bin/env python3
"""Run the original Piper baseline inside a Slurm allocation with existing metrics."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

if __name__ == '__main__':
    from openwam.dataloader.piper_archive import PiperArchiveDataset
    from openwam.dataloader.registry import register_dataset
    from train_maniskill_baseline import main

    register_dataset('piper_archive')(PiperArchiveDataset)
    main()
