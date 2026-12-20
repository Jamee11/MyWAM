"""Reuse the original baseline trainer inside an already exclusive Slurm step."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from openwam.dataloader.maniskill_archive import ManiSkillArchiveDataset
    from openwam.dataloader.registry import register_dataset
    from train_maniskill_baseline import main as train

    register_dataset('maniskill_archive')(ManiSkillArchiveDataset)
    train()


if __name__ == '__main__':
    main()
