"""PRAFE engineering smoke, read-only O1 audit, and fixed-epoch development."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from a3_ultrasound.data.epoch_sampling import use_epoch
from a3_ultrasound.models.prafe import ARMS, PrafeModel, prafe_loss, supervision_mask
from a3_ultrasound.prafe_o1 import O1Manifest, audit_panel, boards_for
from a3_ultrasound.schema import InterfaceBatch
from a3_ultrasound.speed import dataset_from_config
from a3_ultrasound.stream_training import catalog_signature, validate_fold
from a3_ultrasound.training import ModelConfig, _code_version, build_model
from a3_ultrasound.v171_protocol import load_config


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def model_for(model_config: dict, arm: str, **kwargs) -> PrafeModel:
    config = ModelConfig(**model_config)
    if (config.backbone != "resnet1d" or config.input_channels != 1
            or config.backbone_stage != "final_pre_pool" or config.stage1_donor != "none"):
        raise ValueError("Use the registered single-RF B0 ResNet1D frontend.")
    frontend = build_model(config)
    # The PRAFE scorer replaces the unused B0 scorer in the owned model only.
    frontend.pcc = nn.Identity()
    return PrafeModel(frontend, arm=arm, **kwargs)


def smoke_batch() -> tuple[InterfaceBatch, torch.Tensor]:
    lengths = torch.tensor([405, 560])
    interface = torch.tensor([[True, True, False], [True, True, True]])
    anchors = torch.tensor([[100.0, 285.25, 0.0], [100.25, 260.0, 425.5]], dtype=torch.float64)
    order = torch.arange(1, 4).float().expand(2, -1)
    count = interface.sum(-1, keepdim=True)
    meta = torch.stack((order / count, anchors.float() / lengths[:, None],
                        order / (count + 1), (80 / lengths[:, None]).expand_as(order),
                        (80 / lengths[:, None]).expand_as(order)), dim=-1)
    meta = meta.masked_fill(~interface[..., None], 0)
    length_mask = torch.arange(560) < lengths[:, None]
    x = torch.randn(2, 560, generator=torch.Generator().manual_seed(23)).masked_fill(~length_mask, 0)
    y = torch.tensor([[0, 1, -1], [1, 0, 1]])
    return InterfaceBatch(x, length_mask, meta, interface, interface.clone(), y), anchors


def setup(seed: int):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def run_smoke(config: dict, output: Path, arm: str) -> dict:
    setup(config["seed"])
    model = model_for(config["model"], arm)
    batch, anchors = smoke_batch()
    result = model(batch, anchors)
    torch.testing.assert_close(result.gains, torch.ones_like(result.gains))
    loss = prafe_loss(result, batch)
    if loss is None or not torch.isfinite(loss):
        raise RuntimeError("PRAFE smoke yielded invalid BCE.")
    loss.backward()
    if not any(p.grad is not None for p in model.frontend.backbone.parameters()):
        raise RuntimeError("PRAFE smoke did not backpropagate to the existing Backbone.")
    values = dict(scope="synthetic_cpu", arm=arm, seed=config["seed"], logits=list(result.logits.shape),
                  global_width=result.global_token.shape[-1], local_width=result.local_token.shape[-1],
                  head_width=model.head.network[0].in_features, loss=float(loss.detach()),
                  first_layer_weights=model.head.network[0].weight.numel(),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "SMOKE.json", values)
    return values


def fingerprint(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def anchors_for(dataset, indices, batch: InterfaceBatch) -> torch.Tensor:
    """Recover frozen native coordinates directly, avoiding float32 inverse normalization."""
    anchors = np.zeros(batch.interface_mask.shape, dtype=np.float64)
    counts = batch.valid_interface_counts.cpu().tolist()
    for row, board in enumerate(boards_for(dataset, indices)):
        centers = dataset.timebase_rows[board]["selected_tau"]
        if len(centers) != counts[row]:
            raise ValueError("Frozen anchor count differs from the observed interface count.")
        anchors[row, :len(centers)] = centers
    return torch.as_tensor(anchors, device=batch.x_raw.device)


def load_panels(config_path: Path, fold_name: str, seed: int):
    frozen = load_config(config_path)
    if frozen.get("protocol") != "A3-v1.8.6-no-thin" or frozen.get("outer_evaluation_permitted"):
        raise ValueError("Use the frozen v1.8.6 no-thin development input config with outer closed.")
    if frozen.get("input_window_policy") != {
        "name": "board_timebase", "halfwidth_samples": 80
    }:
        raise ValueError("PRAFE requires the frozen board anchors and +/-80 input windows.")
    if fold_name not in {fold["fold"] for fold in frozen["folds"]} or seed not in frozen["seeds"]:
        raise ValueError("Unregistered development fold or seed.")
    if frozen.get("m1_fold", fold_name) != fold_name:
        raise ValueError("The frozen input file is for another fold.")
    catalog = read_json(Path(frozen["catalog"]))
    fold = next(item for item in frozen["folds"] if item["fold"] == fold_name)
    validate_fold(fold, catalog)
    development_entities = set(fold["train"]) | set(fold["validation"])
    if any(row["K"] not in (2, 3) for row in catalog["entities"]
           if row["entity"] in development_entities):
        raise ValueError("The PRAFE development panels must contain only K=2 or K=3 records.")
    signature = catalog_signature(catalog)
    if frozen["catalog_signature"] != signature:
        raise ValueError("Frozen catalog signature mismatch.")
    for key, expected in (("epoch", frozen["epoch_manifest_sha256"]),
                          ("validation", frozen["validation_manifest_sha256"])):
        if fingerprint(Path(frozen[f"{key}_selection_root"]) / "manifest.json") != expected:
            raise ValueError(f"Frozen {key} manifest hash mismatch.")
    speed = dict(frozen.get("speed", {}), length_buckets=False, tf32=False,
                 bf16_autocast=False, cudnn_benchmark=False)
    opts = dict(frozen, fold_name=fold_name, seed=seed, window_jitter=None, speed=speed)
    return opts, fold, signature, dataset_from_config(opts, "train"), dataset_from_config(opts, "validation")


def predict(model, batch, dataset, ids, o1, mask_only):
    anchors = anchors_for(dataset, ids, batch)
    geometry = None if o1 is None else o1.geometry(boards_for(dataset, ids), batch)
    return model(batch, anchors, geometry, mask_only=mask_only)


def save_predictions(model, dataset, device, size, path, o1=None, mask_only=False):
    model.eval()
    with path.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for batch, ids in dataset.batches(size, device):
            prediction = predict(model, batch, dataset, ids, o1, mask_only)
            logits = prediction.logits.cpu().tolist()
            o_support = prediction.support[..., 2:].cpu().tolist() if o1 is not None else None
            if batch.y is None:
                raise ValueError("Development validation requires reference labels.")
            labels = batch.y.cpu().tolist()
            label_mask = supervision_mask(batch).cpu().tolist()
            interface_mask = batch.interface_mask.cpu().tolist()
            for offset, (index, z, y, label, interface) in enumerate(
                    zip(ids, logits, labels, label_mask, interface_mask, strict=True)):
                point, board = dataset.identity(int(index))
                row = dict(sample_id=point, specimen_id=board, logits=z, y=y,
                           label_mask=label, interface_mask=interface,
                           sample_weight=dataset.evaluation_weights[int(index)].item())
                if o_support is not None:
                    row["o1_support"] = o_support[offset]
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def run_o1_audit(config, inputs, fold_name, output, device, o1: O1Manifest):
    seed = config["seed"]
    setup(seed)
    frozen, _, signature, training, validation = load_panels(inputs, fold_name, seed)
    o1.bind(fold_name, training, validation)
    selection = use_epoch(training, frozen["epoch_selection_root"], 1,
                          seed=seed, catalog_signature=signature)
    panels = {}
    for role, dataset in (("train_epoch_1", training), ("validation", validation)):
        panels[role] = dict(records=len(dataset),
                            support=audit_panel(o1, dataset, anchors_for, 128, device))
    output.mkdir(parents=True, exist_ok=False)
    result = dict(scope="read_only_overlap_support", fold=fold_name, purpose=o1.purpose,
                  device=device, seed=seed, test_opened=False, code_version=_code_version(),
                  frozen_inputs_sha256=fingerprint(inputs), catalog_signature=signature,
                  epoch_1_selection_sha256=selection,
                  validation_manifest_sha256=frozen["validation_manifest_sha256"],
                  o1_manifest_sha256=o1.sha256, timebase_calibration_sha256=o1.timebase_sha256,
                  settings=vars(o1.settings), panels=panels)
    write_json(output / "O1_AUDIT.json", result)
    return dict(scope=result["scope"], fold=fold_name, report=str(output / "O1_AUDIT.json"))


def run_development(config: dict, inputs: Path, fold_name: str, output: Path,
                    arm: str, device: str, *, o1: O1Manifest | None = None, mask_only=False) -> dict:
    """Train one explicitly launched development cell, with a fixed final epoch."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    if o1 is not None and (o1.purpose != "reviewed" or arm == "global"):
        raise ValueError("O1 development requires reviewed geometry and a local readout.")
    if o1 is None and mask_only:
        raise ValueError("The mask-only comparison requires O1 geometry.")
    seed = config["seed"]
    setup(seed)
    frozen, fold, signature, training, validation = load_panels(inputs, fold_name, seed)
    if o1 is not None:
        o1.bind(fold_name, training, validation)
        config = dict(config, overlap_slots=o1.slots, o1_settings=vars(o1.settings))
    o1_mode = "off" if o1 is None else ("mask-only" if mask_only else "score")
    o1_manifest_sha256 = None if o1 is None else o1.sha256
    model = model_for(config["model"], arm, overlap_slots=config["overlap_slots"],
                      overlap_settings=None if o1 is None else o1.settings).to(device)
    optimization = config["optimization"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=optimization["learning_rate"],
                                  weight_decay=optimization["weight_decay"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "RESOLVED.json", dict(config=config, fold=fold, arm=arm, device=device,
               frozen_inputs_sha256=fingerprint(inputs), catalog_signature=signature,
               test_opened=False, window_jitter=None, speed=frozen.get("speed"),
               code_version=_code_version(), validation_selection=validation.validation_sampling,
               o1_mode=o1_mode, o1_manifest_sha256=o1_manifest_sha256))
    with (output / "EPOCHS.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, optimization["epochs"] + 1):
            model.train()
            selection_sha = use_epoch(training, frozen["epoch_selection_root"], epoch,
                                      seed=seed, catalog_signature=signature)
            loss_total, records = 0.0, 0
            # The frozen epoch manifest already specifies the full batch order.
            for batch, ids in training.batches(optimization["batch_size"], device):
                optimizer.zero_grad(set_to_none=True)
                prediction = predict(model, batch, training, ids, o1, mask_only)
                loss = prafe_loss(prediction, batch)
                if loss is None:
                    continue
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PRAFE BCE.")
                loss.backward()
                optimizer.step()
                count = int(supervision_mask(batch).any(-1).sum())
                loss_total += float(loss.detach()) * count
                records += count
            if not records:
                raise RuntimeError("A frozen development epoch has zero supervised records.")
            log.write(json.dumps(dict(epoch=epoch, selection_sha256=selection_sha,
                                      supervised_records=records, bce=loss_total / records)) + "\n")
            log.flush()
    torch.save(dict(epoch=optimization["epochs"], model=model.state_dict(), arm=arm, config=config,
                    o1_mode=o1_mode, o1_manifest_sha256=o1_manifest_sha256),
               output / "FINAL.pt")
    save_predictions(model, validation, device, optimization["evaluation_batch_size"],
                     output / "VALIDATION.jsonl", o1, mask_only)
    result = dict(status="completed", fold=fold_name, arm=arm, validation_records=len(validation))
    write_json(output / "RESULT.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, default="t1")
    parser.add_argument("--frozen-inputs", type=Path)
    parser.add_argument("--fold", choices=("F1", "F2", "F3", "F4", "F5"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--o1-manifest", type=Path)
    parser.add_argument("--o1-mode", choices=("score", "mask-only"))
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--audit-o1", action="store_true")
    run.add_argument("--run-development", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    if config.get("version") != "a3-v1.9-prafe-dev16" or config.get("overlap_slots") != 0:
        parser.error("Use the frozen base config and supply O1 slots in a separate manifest.")
    if args.o1_mode and (not args.run_development or not args.o1_manifest):
        parser.error("--o1-mode requires --run-development and --o1-manifest.")
    if args.smoke:
        if args.o1_manifest:
            parser.error("--smoke uses synthetic inputs without a real O1 manifest.")
        result = run_smoke(config, args.out, args.arm)
    else:
        if args.frozen_inputs is None or args.fold is None:
            parser.error("Real development requires --frozen-inputs and --fold.")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable. Select --device cpu for a CPU audit.")
        if args.audit_o1 and args.o1_manifest is None:
            parser.error("--audit-o1 requires --o1-manifest.")
        o1 = O1Manifest(args.o1_manifest) if args.o1_manifest else None
        if args.audit_o1:
            result = run_o1_audit(config, args.frozen_inputs, args.fold, args.out, args.device, o1)
        else:
            result = run_development(config, args.frozen_inputs, args.fold, args.out, args.arm,
                                     args.device, o1=o1, mask_only=args.o1_mode == "mask-only")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
