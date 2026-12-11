"""CPU smoke entry for the v1.9.5 prototype on built-in synthetic RF."""

import argparse
import json
from pathlib import Path

import torch

from a3_ultrasound.models.prafe_v194 import Learning
from a3_ultrasound.models.prafe_v195 import ARMS, ObservationFusion
from a3_ultrasound.prafe_run import setup, smoke_batch


@torch.no_grad()
def run_smoke(config: Path, output: Path) -> None:
    settings = json.loads(config.read_text(encoding="utf-8"))
    setup(settings["seed"])
    batch, anchors = smoke_batch()
    base = Learning(settings["model"]).eval()
    expected = base(batch)
    results = {}
    for arm in ARMS:
        model = ObservationFusion(base, arm).eval()
        result = model(batch, anchors)
        torch.testing.assert_close(result.logit, expected, rtol=0, atol=0)
        results[arm] = {
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "matches_b32_at_initialization": True,
            "residual_available": result.residual_available.tolist(),
            "eligible_references": (
                result.references.eligible.tolist() if result.references is not None else None
            ),
        }
    receipt = {
        "scope": "synthetic_cpu_smoke",
        "trained": False,
        "weights_are_random": True,
        "seed": settings["seed"],
        "interface_mask": batch.interface_mask.tolist(),
        "arms": results,
    }
    with output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", required=True)
    parser.add_argument("--config", type=Path, required=True, help="Existing B32 model and seed config")
    parser.add_argument("--output", type=Path, required=True, help="New synthetic smoke receipt")
    args = parser.parse_args()
    run_smoke(args.config, args.output)


if __name__ == "__main__":
    main()
