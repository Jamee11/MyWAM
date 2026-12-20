"""Four-GPU ZeRO2 probe before production: fixed batches, actual pre-clip gradients, no engine.forward."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CASES = {"acc1": (1, False), "acc2_old": (2, False), "acc2_fixed": (2, True), "acc4_fixed": (4, True)}


def verify(directory):
    from openwam.train.utils.grad_accumulation import deepspeed_backward_scales_gas

    rows = {name: json.loads((Path(directory) / f"{name}.json").read_text()) for name in CASES}
    reference = rows["acc1"]["gradient"]
    norm = math.sqrt(sum(x * x for x in reference))
    assert norm > 0 and math.isfinite(norm)
    ratios = {}
    for name, row in rows.items():
        assert row["world_size"] == 4 and row["engine_forward_calls"] == 0
        assert row["deepspeed"] == rows["acc1"]["deepspeed"]
        scale = 2 if name == "acc2_old" and not deepspeed_backward_scales_gas(row["deepspeed"]) else 1
        error = math.sqrt(sum((a / scale - b) ** 2 for a, b in zip(row["gradient"], reference))) / norm
        assert len(row["gradient"]) == len(reference) and error < .03, (name, error)
        ratios[name] = math.sqrt(sum(x * x for x in row["gradient"])) / norm
        if name in ("acc2_fixed", "acc4_fixed"):
            delta = max(abs(a - b) for a, b in zip(row["parameters_after"], rows["acc1"]["parameters_after"]))
            assert delta < 1e-4, (name, delta)
    return dict(passed=True, gradient_norm_ratios=ratios, tolerance_relative_l2=.03,
                scope="tiny real DeepSpeed/ZeRO2/BF16, no policy-quality claim")


def worker(name, directory):
    from importlib.metadata import version
    import torch
    from accelerate import Accelerator, DeepSpeedPlugin
    from deepspeed.utils import safe_get_full_grad
    from openwam.train.utils.grad_accumulation import scale_loss_for_backward

    gas, fixed = CASES[name]
    torch.set_num_threads(2)
    torch.manual_seed(917)
    plugin = DeepSpeedPlugin(zero_stage=2, gradient_accumulation_steps=gas, gradient_clipping=1.0)
    plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = 64 // gas
    plugin.deepspeed_config["train_batch_size"] = 256
    plugin.deepspeed_config["zero_optimization"].update(
        reduce_bucket_size=1024, allgather_bucket_size=1024, overlap_comm=False
    )
    accelerator = Accelerator(gradient_accumulation_steps=gas, deepspeed_plugin=plugin, mixed_precision="bf16")
    assert accelerator.num_processes == 4
    model = torch.nn.Linear(8, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(.9, .95), fused=True)
    engine, optimizer = accelerator.prepare(model, optimizer)
    raw = accelerator.unwrap_model(engine)
    calls = [0]

    def count_forward(*args):
        calls[0] += 1

    engine.register_forward_pre_hook(count_forward)
    original_step = engine.step
    captured = []

    def capture_step(*args, **kwargs):
        gradients = [safe_get_full_grad(p) for p in raw.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        captured.append(torch.cat([g.detach().float().flatten() for g in gradients]).cpu().tolist())
        return original_step(*args, **kwargs)

    engine.step = capture_step
    generator = torch.Generator().manual_seed(631)
    inputs = torch.randn(256, 8, generator=generator) / 4
    targets = inputs @ (torch.arange(32).reshape(8, 4) / 40) + .1
    start = accelerator.process_index * 64
    inputs = inputs[start:start + 64].to(accelerator.device, dtype=torch.bfloat16)
    targets = targets[start:start + 64].to(accelerator.device, dtype=torch.bfloat16)
    for x, y in zip(inputs.chunk(gas), targets.chunk(gas)):
        with accelerator.accumulate(engine):
            # The production trainer calls module-owned methods and bypasses engine.forward.
            loss = torch.nn.functional.mse_loss(raw(x).float(), y.float())
            accelerator.backward(scale_loss_for_backward(accelerator, loss) if fixed else loss)
    assert len(captured) == 1
    result = dict(case=name, gas=gas, fixed=fixed, world_size=accelerator.num_processes,
                  engine_forward_calls=calls[0], deepspeed=version("deepspeed"),
                  accelerate=version("accelerate"), gradient=captured[0],
                  parameters_after=torch.cat([p.detach().float().flatten() for p in raw.parameters()]).cpu().tolist())
    if accelerator.is_main_process:
        (directory / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    accelerator.wait_for_everyone()
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.case:
        worker(args.case, args.output)
        return
    for name in CASES:
        with (args.output / f"{name}.log").open("w") as log:
            subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr=127.0.0.1",
                            "--nnodes=1", "--nproc_per_node=4", str(Path(__file__).resolve()),
                            str(args.output), "--case", name], stdout=log, stderr=subprocess.STDOUT, check=True)
    report = verify(args.output)
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
