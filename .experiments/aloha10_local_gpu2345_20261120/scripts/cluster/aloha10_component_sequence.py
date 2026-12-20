"""Run matched component ablations in an existing fixed-duration allocation."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from aloha10_stage_sequence import validate_run

ROOT = Path(__file__).resolve().parents[2]
if ROOT.parent.name == ".experiments":
    ROOT = ROOT.parent.parent
PREFIX = "model.architecture.relational_sidecar."
OVERRIDES = {
    "guide_on": [
        "grounding_guided_read.enabled=true",
        "grounding_guided_read.strength=0.5",
        "grounding_guided_read.ramp_updates=1000",
    ],
    "backbone_aux_only": ["+backbone_aux_only=true"],
    "no_write": ["action_conditioning=false"],
    "no_refine": ["+refine_attention=false"],
}
for group in ("ground", "relation", "plan"):
    OVERRIDES[f"no_{group}_loss"] = [f"{group}_weight=0.0"]
    OVERRIDES[f"no_{group}_tokens"] = [
        f"{group}_weight=0.0", f"+disabled_token_group={group}",
    ]


def arguments(variant):
    return [f"+{PREFIX}{arg[1:]}" if arg.startswith("+") else PREFIX + arg
            for arg in OVERRIDES[variant]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="+", choices=tuple(OVERRIDES))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ.get("OPENWAM_PROJECT", ROOT))
    launcher = Path(__file__).with_name("launch_aloha10_component.sh")
    env = dict(os.environ, OPENWAM_PROJECT=str(root), ALOHA10_COMPONENT_CODE=str(Path(__file__).resolve().parents[2]))
    outputs = root / "outputs/aloha10_component_ablation"
    if args.check_only:
        for variant in args.variants:
            subprocess.run(["bash", str(launcher), variant, *arguments(variant)],
                           env=dict(env, CHECK_ONLY="1"), check=True)
        return
    report = outputs / f"job{os.environ['SLURM_JOB_ID']}"
    report.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        if not (report / "preflight" / f"{variant}_loaded.yaml").is_file():
            raise RuntimeError(f"CPU weight preflight is incomplete for {variant}")
        (report / "current_variant.txt").write_text(variant + "\n")
        with (report / f"{variant}.log").open("a") as log:
            subprocess.run(["bash", str(launcher), variant, *arguments(variant)],
                           env=dict(env, CHECK_ONLY="0"),
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
        expected_stages = set() if variant == "backbone_aux_only" else {0, 1, 2}
        proof = validate_run(report, variant, expected_stages=expected_stages)
        (report / f"{variant}_complete.json").write_text(json.dumps(proof, indent=2) + "\n")
    (report / "current_variant.txt").write_text("complete\n")


if __name__ == "__main__":
    main()
