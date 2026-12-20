"""Run the two-phase warmup ablation, then the Motion loss control."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from aloha10_component_sequence import ROOT, arguments
from aloha10_stage_sequence import validate_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    opts = parser.parse_args()

    outputs = ROOT / "outputs/aloha10_component_ablation"
    report = outputs / f"job{os.environ['SLURM_JOB_ID']}"
    launcher = Path(__file__).with_name("launch_aloha10_component.sh")
    env = dict(os.environ, OPENWAM_PROJECT=str(ROOT),
               ALOHA10_COMPONENT_CODE=str(Path(__file__).resolve().parents[2]),
               CHECK_ONLY="1" if opts.check_only else "0")
    all_stages = {0, 1, 2}

    def train(variant, overrides, *, updates=2995, final_epoch=4):
        command = ["bash", str(launcher), variant, *overrides]
        if opts.check_only:
            subprocess.run(command, env=env, check=True)
            return None
        (report / "current_variant.txt").write_text(variant + "\n")
        with (report / f"{variant}.log").open("a") as log:
            subprocess.run(command, env=env, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        proof = validate_run(report, variant, updates, all_stages, final_epoch)
        (report / f"{variant}_complete.json").write_text(json.dumps(proof, indent=2) + "\n")
        return Path(proof["weight"])

    if not opts.check_only:
        report.mkdir(parents=True, exist_ok=True)

    guide = arguments("guide_on")
    warmup = train("guide_warmup100", guide + [
        "model.architecture.relational_sidecar.backbone_warmup_updates=100",
        "training.stop_after_optimizer_updates=100",
    ], updates=100, final_epoch=0)
    if warmup is None:
        warmup = report / "guide_warmup100/runs/preflight/checkpoint_step_100.safetensors"
    final = train("guide_full_after_warmup100", guide + [
        f"training.finetune_ckpt_path={warmup}",
    ])
    if final is not None:
        train("no_plan_loss", arguments("no_plan_loss"))
        (report / "current_variant.txt").write_text("complete\n")


if __name__ == "__main__":
    main()
