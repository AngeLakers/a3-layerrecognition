"""PRAFE engineering checks, RF audits, and fixed-epoch development."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
import random

import numpy as np
import torch
from torch import nn

from a3_ultrasound.data.epoch_sampling import use_epoch
from a3_ultrasound.models.prafe import (
    ARMS, ENERGY_ARMS, EnergySettings, PrafeModel, prafe_loss, supervision_mask,
)
from a3_ultrasound.prafe_backwall_view import DEVELOPMENT_PROTOCOL, BackwallRFView
from a3_ultrasound.prafe_energy import EnergyCalibration, audit_energy
from a3_ultrasound.prafe_front_alignment import FrontAlignment
from a3_ultrasound.prafe_o1 import O1Manifest, audit_panel, boards_for
from a3_ultrasound.schema import InterfaceBatch
from a3_ultrasound.speed import dataset_from_config
from a3_ultrasound.stream_training import catalog_signature, validate_fold
from a3_ultrasound.training import ModelConfig, _code_version, build_model
from a3_ultrasound.v171_protocol import load_config


ENERGY_VERSION = "a3-v1.9-prafe-energy20"
VERSIONS = ("a3-v1.9-prafe-dev16", ENERGY_VERSION)
ENERGY_OPTIMIZATION = dict(epochs=20, batch_size=16, evaluation_batch_size=32,
                           learning_rate=0.001, weight_decay=0)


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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def run_smoke(config: dict, output: Path, arm: str) -> dict:
    setup(config["seed"])
    energy = EnergySettings(9, 5, 0.02) if arm in ENERGY_ARMS else None
    model = model_for(config["model"], arm, energy_settings=energy)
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


def load_panels(config_path: Path, fold_name: str, seed: int, *, front_alignment=False):
    frozen = load_config(config_path)
    protocol = frozen.get("protocol")
    if protocol not in ("A3-v1.8.6-no-thin", DEVELOPMENT_PROTOCOL) or frozen.get("outer_evaluation_permitted"):
        raise ValueError("Use a registered development input config with outer closed.")
    if (protocol == DEVELOPMENT_PROTOCOL) != ("required_backwall_rf_view" in frozen):
        raise ValueError("The versioned RF view and development protocol must agree.")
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
    if front_alignment:
        # The cached CPU structure describes the original, uncropped batch.
        speed["cpu_structure"] = False
    opts = dict(frozen, fold_name=fold_name, seed=seed, window_jitter=None, speed=speed)
    return opts, fold, signature, dataset_from_config(opts, "train"), dataset_from_config(opts, "validation")


def predict(model, batch, dataset, ids, o1, mask_only, front_alignment=None):
    anchors = anchors_for(dataset, ids, batch)
    if front_alignment is not None:
        if o1 is not None:
            raise ValueError("Front alignment has not been registered with O1 support geometry.")
        batch, anchors = front_alignment.apply(dataset, ids, batch, anchors)
    geometry = None if o1 is None else o1.geometry(boards_for(dataset, ids), batch)
    return model(batch, anchors, geometry, mask_only=mask_only)


def save_predictions(model, dataset, device, size, path, o1=None, mask_only=False, front_alignment=None):
    model.eval()
    assignments = getattr(dataset, "label_assignments", {})
    with path.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for batch, ids in dataset.batches(size, device):
            prediction = predict(model, batch, dataset, ids, o1, mask_only, front_alignment)
            logits = prediction.logits.cpu().tolist()
            o_support = prediction.support[..., 2:].cpu().tolist() if o1 is not None else None
            energy_support = None if prediction.energy_support is None else prediction.energy_support.cpu().tolist()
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
                if "confidence" in assignments.get(board, {}):
                    row["label_confidence"] = assignments[board]["confidence"]
                if o_support is not None:
                    row["o1_support"] = o_support[offset]
                if energy_support is not None:
                    row["energy_support"] = energy_support[offset]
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


def run_energy_audit(config, inputs, fold_name, output, calibration: EnergyCalibration):
    setup(config["seed"])
    frozen, _, signature, train, _ = load_panels(inputs, fold_name, config["seed"])
    calibration.bind(fold_name, train)
    selection = use_epoch(train, frozen["epoch_selection_root"], 1, seed=config["seed"], catalog_signature=signature)
    boards = audit_energy(train, anchors_for, calibration.settings)
    output.mkdir(parents=True, exist_ok=False)
    result = dict(scope="source_rf_information", fold=fold_name, purpose=calibration.purpose,
                  seed=config["seed"], code_version=_code_version(), test_opened=False,
                  frozen_inputs_sha256=fingerprint(inputs), epoch_1_selection_sha256=selection,
                  settings=vars(calibration.settings), calibration_sha256=calibration.sha256,
                  timebase_calibration_sha256=calibration.timebase_sha256, boards=boards)
    write_json(output / "ENERGY_AUDIT.json", result)
    return dict(scope=result["scope"], fold=fold_name, report=str(output / "ENERGY_AUDIT.json"))


def validate_budget(config):
    optimization = config["optimization"]
    epochs = optimization["epochs"]
    if type(epochs) is not int or epochs < 1:
        raise ValueError("PRAFE epochs must be a positive integer.")
    if config["version"] == ENERGY_VERSION and (
            optimization != ENERGY_OPTIMIZATION
            or any(type(optimization[key]) is not int for key in ("batch_size", "evaluation_batch_size"))
            or any(type(optimization[key]) not in (int, float) for key in ("learning_rate", "weight_decay"))):
        raise ValueError("The energy20 configuration requires the registered fixed 20-epoch optimization budget.")
    return optimization


def check_epochs(train, frozen, config, signature):
    """Verify every scheduled selection and its order using the real sampler."""
    epochs = validate_budget(config)["epochs"]
    root = frozen["epoch_selection_root"]
    manifest = read_json(Path(root) / "manifest.json")
    if any(str(epoch) not in manifest["files"] for epoch in range(1, epochs + 1)):
        raise ValueError(f"Frozen epoch manifest does not cover epochs 1–{epochs}.")
    rows = []
    for epoch in range(1, epochs + 1):
        digest = use_epoch(train, root, epoch, seed=config["seed"], catalog_signature=signature)
        rows.append(dict(epoch=epoch, selection_sha256=digest, records=len(train)))
    return rows


def checkpoint_rng(device):
    kind, state, pos, has_gauss, cached_gaussian = np.random.get_state()
    return dict(python=random.getstate(),
                numpy=(kind, state.tolist(), pos, has_gauss, cached_gaussian),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if device == "cuda" else [])


def restore_rng(state, device):
    random.setstate(state["python"])
    kind, values, pos, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((kind, np.asarray(values, dtype=np.uint32), pos, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch"])
    if device == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])


def execution_identity(device):
    package = Path(__file__).resolve().parent
    source = {path.relative_to(package).as_posix(): fingerprint(path)
              for path in sorted(package.rglob("*.py"))}
    result = dict(package_sha256=sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
                  python=platform.python_version(), os=platform.system(), machine=platform.machine(),
                  torch=str(torch.__version__), numpy=np.__version__, tsai=version("tsai"))
    if device == "cuda":
        result["cuda"] = dict(build=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                              current=torch.cuda.current_device(), devices=[
                                  (torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
                                  for i in range(torch.cuda.device_count())
                              ])
    return result


def bind_registered_front_alignment(inputs: Path, supplied: FrontAlignment | None = None):
    """Apply the R1 table required by a versioned development input, when declared."""
    configuration = read_json(inputs)
    spec = configuration.get("required_front_alignment")
    rf_view = configuration.get("required_backwall_rf_view")
    if spec is None:
        if rf_view is not None:
            raise ValueError("A v1.9.3 RF view requires the registered R1 source offsets.")
        return supplied
    mode = spec.get("mode", "aligned")
    alignment = supplied if supplied is not None else FrontAlignment(Path(spec["manifest"]), mode)
    if alignment.mode != mode or alignment.sha256 != spec["sha256"]:
        raise ValueError("This development input requires its registered R1 front alignment.")
    if rf_view is not None:
        return BackwallRFView(Path(rf_view["manifest"]), rf_view["sha256"], rf_view["variant"], alignment)
    return alignment


def run_development(config: dict, inputs: Path, fold_name: str, output: Path,
                    arm: str, device: str, *, o1: O1Manifest | None = None, mask_only=False,
                    calibration: EnergyCalibration | None = None, resume: Path | None = None,
                    front_alignment: FrontAlignment | None = None) -> dict:
    """Train one explicitly launched development cell, with a fixed final epoch."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    if o1 is not None and (o1.purpose != "reviewed" or arm == "global"):
        raise ValueError("O1 development requires reviewed geometry and a local readout.")
    if o1 is None and mask_only:
        raise ValueError("The mask-only comparison requires O1 geometry.")
    if (arm in ENERGY_ARMS) != (calibration is not None) or (
            calibration is not None and calibration.purpose != "reviewed"):
        raise ValueError("The energy comparison requires reviewed, explicit T-Energy calibration.")
    optimization = validate_budget(config)
    front_alignment = bind_registered_front_alignment(inputs, front_alignment)
    if front_alignment is not None:
        if arm not in ("global", "local", "energy-target-only", "te-a") or o1 is not None:
            raise ValueError("R1 front alignment requires a registered arm without O1.")
        if front_alignment.mode == "common-crop" and arm != "local":
            raise ValueError("R1 common-crop is registered for the Local zero-shift comparison.")
    seed = config["seed"]
    setup(seed)
    panel_options = {"front_alignment": True} if front_alignment is not None else {}
    frozen, fold, signature, training, validation = load_panels(inputs, fold_name, seed, **panel_options)
    alignment_contract = {}
    if front_alignment is not None:
        front_alignment.bind(signature, training, validation)
        alignment_contract["front_alignment"] = front_alignment.contract()
    assignment = training.catalog.get("label_assignment") if hasattr(training, "catalog") else None
    if assignment is not None:
        alignment_contract["label_assignment"] = dict(
            sha256=assignment["sha256"],
            confidence={board: tag["confidence"] for board, tag in training.label_assignments.items()
                        if "confidence" in tag},
        )
    if o1 is not None:
        o1.bind(fold_name, training, validation)
        config = dict(config, overlap_slots=o1.slots, o1_settings=vars(o1.settings))
    if calibration is not None:
        calibration.bind(fold_name, training, validation)
    o1_mode = "off" if o1 is None else ("mask-only" if mask_only else "score")
    o1_manifest_sha256 = None if o1 is None else o1.sha256
    energy_sha256 = None if calibration is None else calibration.sha256
    if config["version"] == ENERGY_VERSION:
        check_epochs(training, frozen, config, signature)
    model = model_for(config["model"], arm, overlap_slots=config["overlap_slots"],
                      overlap_settings=None if o1 is None else o1.settings,
                      energy_settings=None if calibration is None else calibration.settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=optimization["learning_rate"],
                                  weight_decay=optimization["weight_decay"])
    contract = dict(config=config, fold=fold_name, arm=arm, device=device,
                    frozen_inputs_sha256=fingerprint(inputs), catalog_signature=signature,
                    o1_mode=o1_mode, o1_manifest_sha256=o1_manifest_sha256, energy_sha256=energy_sha256,
                    execution=execution_identity(device), **alignment_contract)
    start_epoch, resume_sha256 = 1, None
    if resume is not None:
        raw = resume.read_bytes()
        resume_sha256 = sha256(raw).hexdigest()
        checkpoint = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        if (checkpoint.get("run_contract") != contract
                or not 1 <= checkpoint["epoch"] < optimization["epochs"]):
            raise ValueError("Resume checkpoint differs from the cell contract or has already finished.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_rng(checkpoint["rng"], device)
        start_epoch = checkpoint["epoch"] + 1

    def save_checkpoint(epoch, name):
        path = output / name
        temporary = path.with_suffix(".tmp")
        torch.save(dict(epoch=epoch, model=model.state_dict(), arm=arm, config=config,
                        o1_mode=o1_mode, o1_manifest_sha256=o1_manifest_sha256, energy_sha256=energy_sha256,
                        optimizer=optimizer.state_dict(), rng=checkpoint_rng(device), run_contract=contract), temporary)
        temporary.replace(path)

    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "RESOLVED.json", dict(config=config, fold=fold, arm=arm, device=device,
               frozen_inputs_sha256=fingerprint(inputs), catalog_signature=signature,
               test_opened=False, window_jitter=None, speed=frozen.get("speed"),
               code_version=_code_version(), validation_selection=validation.validation_sampling,
               o1_mode=o1_mode, o1_manifest_sha256=o1_manifest_sha256,
               energy_calibration_sha256=energy_sha256,
               energy_settings=None if calibration is None else vars(calibration.settings),
               start_epoch=start_epoch, resume_checkpoint_sha256=resume_sha256,
               execution=contract["execution"], **alignment_contract))
    with (output / "EPOCHS.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(start_epoch, optimization["epochs"] + 1):
            model.train()
            selection_sha = use_epoch(training, frozen["epoch_selection_root"], epoch,
                                      seed=seed, catalog_signature=signature)
            loss_total, records, updates = 0.0, 0, 0
            # The frozen epoch manifest already specifies the full batch order.
            for batch, ids in training.batches(optimization["batch_size"], device):
                optimizer.zero_grad(set_to_none=True)
                prediction = predict(model, batch, training, ids, o1, mask_only, front_alignment)
                loss = prafe_loss(prediction, batch)
                if loss is None:
                    continue
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PRAFE BCE.")
                loss.backward()
                optimizer.step()
                updates += 1
                if updates % 512 == 0:
                    print(f"TRAIN_PROGRESS epoch={epoch} updates={updates}", flush=True)
                count = int(supervision_mask(batch).any(-1).sum())
                loss_total += float(loss.detach()) * count
                records += count
            if not records:
                raise RuntimeError("A frozen development epoch has zero supervised records.")
            log.write(json.dumps(dict(epoch=epoch, selection_sha256=selection_sha,
                                      supervised_records=records, bce=loss_total / records)) + "\n")
            log.flush()
            if epoch in (5, 10, 15) and epoch < optimization["epochs"]:
                save_checkpoint(epoch, f"EPOCH_{epoch:02d}.pt")
    save_checkpoint(optimization["epochs"], "FINAL.pt")
    save_predictions(model, validation, device, optimization["evaluation_batch_size"],
                     output / "VALIDATION.jsonl", o1, mask_only, front_alignment)
    result = dict(status="completed", fold=fold_name, arm=arm, validation_records=len(validation))
    write_json(output / "RESULT.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--frozen-inputs", type=Path)
    parser.add_argument("--fold", choices=("F1", "F2", "F3", "F4", "F5"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--o1-manifest", type=Path)
    parser.add_argument("--o1-mode", choices=("score", "mask-only"))
    parser.add_argument("--te-settings", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--front-alignment", type=Path)
    parser.add_argument("--front-alignment-mode", choices=("aligned", "common-crop"))
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--audit-o1", action="store_true")
    run.add_argument("--audit-energy", action="store_true")
    run.add_argument("--check-epochs", action="store_true")
    run.add_argument("--run-development", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    if config.get("version") not in VERSIONS or config.get("overlap_slots") != 0:
        parser.error("Use the frozen base config and supply O1 slots in a separate manifest.")
    arm = args.arm or ("local" if config["version"] == ENERGY_VERSION else "t1")
    if (arm in ENERGY_ARMS or args.audit_energy) and config["version"] != ENERGY_VERSION:
        parser.error("Use the energy20 config for T-Energy.")
    if args.te_settings and not (args.audit_energy or args.run_development):
        parser.error("--te-settings requires --audit-energy or --run-development.")
    if args.audit_energy and args.te_settings is None:
        parser.error("--audit-energy requires --te-settings.")
    if args.resume and not args.run_development:
        parser.error("--resume requires --run-development.")
    if bool(args.front_alignment) != bool(args.front_alignment_mode) or (
            args.front_alignment and not args.run_development):
        parser.error("--front-alignment and --front-alignment-mode require each other and --run-development.")
    if args.o1_mode and (not args.run_development or not args.o1_manifest):
        parser.error("--o1-mode requires --run-development and --o1-manifest.")
    if args.o1_manifest and not (args.audit_o1 or args.run_development):
        parser.error("--o1-manifest requires --audit-o1 or --run-development.")
    if args.smoke:
        result = run_smoke(config, args.out, arm)
    else:
        if args.frozen_inputs is None or args.fold is None:
            parser.error("Real development requires --frozen-inputs and --fold.")
        if (args.audit_o1 or args.run_development) and args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable. Select --device cpu for a CPU audit.")
        if args.audit_o1 and args.o1_manifest is None:
            parser.error("--audit-o1 requires --o1-manifest.")
        o1 = O1Manifest(args.o1_manifest) if args.o1_manifest else None
        calibration = EnergyCalibration(args.te_settings) if args.te_settings else None
        if args.audit_o1:
            result = run_o1_audit(config, args.frozen_inputs, args.fold, args.out, args.device, o1)
        elif args.audit_energy:
            result = run_energy_audit(config, args.frozen_inputs, args.fold, args.out, calibration)
        elif args.check_epochs:
            frozen, _, signature, train, _ = load_panels(args.frozen_inputs, args.fold, config["seed"])
            epochs = check_epochs(train, frozen, config, signature)
            args.out.mkdir(parents=True, exist_ok=False)
            write_json(args.out / "EPOCH_PREFLIGHT.json", dict(
                fold=args.fold, seed=config["seed"], test_opened=False,
                frozen_inputs_sha256=fingerprint(args.frozen_inputs), catalog_signature=signature,
                epoch_manifest_sha256=frozen["epoch_manifest_sha256"], epochs=epochs,
            ))
            result = dict(fold=args.fold, verified_epochs=len(epochs))
        else:
            alignment = (FrontAlignment(args.front_alignment, args.front_alignment_mode)
                         if args.front_alignment else None)
            result = run_development(config, args.frozen_inputs, args.fold, args.out, arm,
                                     args.device, o1=o1, mask_only=args.o1_mode == "mask-only",
                                     calibration=calibration, resume=args.resume, front_alignment=alignment)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
