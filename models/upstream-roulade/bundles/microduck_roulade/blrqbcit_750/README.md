# microduck_roulade/blrqbcit_750

Training checkpoint `model_750.pt` of `Mjlab-Roulade-Flat-MicroDuck` (experiment `microduck_roulade`), from [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl).

| | |
|---|---|
| code | `?` (not on a remote branch of the code repo) |
| wandb run | `pollen-robotics/mjlab_microduck/blrqbcit` (2026-08-18_12-54-40_microduck_roulade) |
| exported to | `pollen-robotics/microduck-policies/roulade.onnx` (sha256 `3d60da08fc13…`, actor weights bit-exact) |

## Use it

```bash
git clone https://github.com/pollen-robotics/microduck_rl && cd microduck_rl && git checkout <commit>

# resume (same task: iteration and curricula continue where this checkpoint left them)
uv run train Mjlab-Roulade-Flat-MicroDuck --env.scene.num-envs 4096 --init-checkpoint hf://pollen-robotics/microduck-training/bundles/microduck_roulade/blrqbcit_750 --agent.max-iterations 1000

# warm start (another task: weights/normalizer/optimizer kept, curricula restart at 0)
MICRODUCK_WARM_START=1 uv run train <other-task> --init-checkpoint hf://pollen-robotics/microduck-training/bundles/microduck_roulade/blrqbcit_750

# ONNX for the robot (normalizer baked in)
uv run scripts/export.py Mjlab-Roulade-Flat-MicroDuck --checkpoint-file hf://pollen-robotics/microduck-training/bundles/microduck_roulade/blrqbcit_750
```

The command that trained it:

```bash
uv run train Mjlab-Roulade-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max_iterations 10000
```

`bundle.json` holds the same provenance, machine-readable.
