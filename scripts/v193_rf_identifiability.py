"""Compare classical RF probes on the frozen v1.9.3 development boards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import itertools
import json
from pathlib import Path
import sys
import time
from math import gcd

import numpy as np
import pandas as pd
import scipy
from scipy.signal import resample_poly
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import xgboost
from xgboost import XGBClassifier


FOLDS = [f"F{i}" for i in range(1, 6)]
MODELS = ("LR", "SVM", "RF", "XGB")
VIEWS = ("target", "before", "after", "target_before", "target_after", "full",
         "abs", "spectrum", "spectrum_abs", "spectrum_signed")
BUDGETS = (.02, .05)
ARCHIVE_WAVE_MARGIN = 8


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def table(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def all_pairs():
    for k in (2, 3):
        for target in range(k):
            bit = 1 << (k - 1 - target)
            for low in range(2**k):
                if not low & bit:
                    yield k, target, low, low | bit


def grid(xy, bounds):
    result = np.full(len(xy), -1, dtype=np.int8)
    finite = np.isfinite(xy).all(1)
    lo, hi = bounds
    bins = np.clip(np.floor(4 * (xy[finite] - lo) / (hi - lo)), 0, 3).astype(int)
    result[finite] = bins[:, 0] + 4 * bins[:, 1]
    return result


def load_context(dataset):
    pointer = read(dataset / "INPUT.json")
    assert sha(pointer["rf_manifest"]) == pointer["rf_manifest_sha256"]
    manifest = read(pointer["rf_manifest"])
    config = read(pointer["configs"]["A"]["F1"])
    assert sha(config["timebase_calibration_path"]) == manifest["timebase_sha256"]
    assert sha(config["catalog"]) == manifest["source_catalog_sha256"]
    centers = {r["board"]: np.asarray(r["selected_tau"])
               for r in read(config["timebase_calibration_path"])["rows"]}
    boards = {}
    for entry in read(config["catalog"])["entities"]:
        name, root = entry["entity"], Path(entry["index_dir"])
        spec = manifest["boards"][name]
        path = dataset / spec["index"]
        assert sha(path) == spec["sha256"]
        spans = np.load(path, mmap_mode="r", allow_pickle=False)
        rows = np.load(root / "source_row.npy", mmap_mode="r")
        offsets = np.load(root / "offsets.npy", mmap_mode="r")
        lengths = np.load(root / "lengths.npy", mmap_mode="r")
        assert spec["records"] == len(rows) and np.array_equal(rows, spans["source_row"])
        left = manifest["policy"]["left_samples"]
        for arm, shifts in (("Z", 0), ("A", spans["lag"].astype(np.int64))):
            np.testing.assert_array_equal(spans[arm + "_start"], offsets + left + shifts)
            np.testing.assert_array_equal(spans[arm + "_length"],
                                          np.minimum(lengths - left - shifts, spec["nominal_model_length"]))
        xy = np.load(root / "xy.npy", mmap_mode="r")
        finite = xy[np.isfinite(xy).all(1)]
        bounds = np.stack((finite.min(0), finite.max(0)))
        assert np.all(bounds[1] > bounds[0])
        rf = np.load(spec["source_rf_path"], mmap_mode="r", allow_pickle=False)
        assert Path(entry["rf_path"]) == Path(spec["source_rf_path"])
        boards[name] = dict(spans=spans, rf=rf, centers=centers[name] - left, xy=xy,
                            bounds=bounds, length=spec["nominal_model_length"],
                            divisor=np.float32(manifest["divisor"]), fs=manifest["sampling_rate_hz"])
    return pointer, boards


def frozen_labels(path, boards, expected_by_role, split):
    with np.load(path, allow_pickle=False) as z:
        data = pd.DataFrame({key: z[key] for key in ("board", "K", "row_index", "source_row", "weight")})
        y, mask, xy = (z[key] for key in ("y", "mask", "xy"))
        # Source snapshot uses a zero-filled third slot for K2.
        complete = np.all(mask | (np.arange(3) >= data.K.to_numpy()[:, None]), axis=1)
        assert np.isin(y[mask], (0, 1)).all()
        state = y[:, 0] * 2 + y[:, 1]
        state = np.where(data.K == 3, state * 2 + y[:, 2], state)
        data["state"] = np.where(complete, state, -1)
        data["cell"] = -1
        data["full_span"] = False
        parity_records = 0
        for name, inds in data.groupby("board", sort=True).indices.items():
            b = boards[name]
            assert name in expected_by_role
            rows = data.row_index.to_numpy()[inds]
            spans = b["spans"][rows]
            np.testing.assert_array_equal(spans["source_row"], data.source_row.to_numpy()[inds])
            np.testing.assert_allclose(b["xy"][rows], xy[inds], rtol=0, atol=0, equal_nan=True)
            data.loc[inds, "cell"] = grid(xy[inds], b["bounds"])
            data.loc[inds, "full_span"] = (spans["Z_length"] == b["length"]) & (spans["A_length"] == b["length"])
        assert set(data.board) == set(expected_by_role)
        assert not data.duplicated(["board", "source_row"]).any()
        # Validate raw target sample extraction against the earlier Z target archive.
        if split == "dev":
            waves, common_mask = z["waves"], z["wave_mask"]
            for name, inds in data.groupby("board").indices.items():
                b = boards[name]
                chosen = inds[np.linspace(0, len(inds) - 1, 5, dtype=int)]
                starts = b["spans"]["Z_start"][data.row_index.to_numpy()[chosen]]
                for target, center in enumerate(b["centers"]):
                    first = int(np.ceil(center - 80))
                    got = b["rf"][starts[:, None] + first + np.arange(160)] / b["divisor"]
                    window = slice(ARCHIVE_WAVE_MARGIN, ARCHIVE_WAVE_MARGIN + 160)
                    archive = waves[chosen, target, window]
                    assert common_mask[chosen, target, window].all()
                    np.testing.assert_array_equal(got, archive)
                    parity_records += len(chosen)
        return data, parity_records


def balanced_indices(frame, cap, seed):
    """Draw each class and physical board equally, then round-robin spatial cells."""
    rng = np.random.default_rng(seed)
    selected = []
    for _, b in frame.groupby("board", sort=True):
        n = min(cap, *(sum(b.label == label) for label in (0, 1)))
        if not n:
            continue
        for _, group in b.groupby("label", sort=True):
            by_cell = [rng.permutation(cell.index) for _, cell in group.groupby("cell", sort=True)]
            selected.extend(itertools.islice(
                (idx for band in itertools.zip_longest(*by_cell) for idx in band if idx is not None), n))
    return np.asarray(selected, dtype=np.int64)


def resample_segment(x, width=256):
    if x.shape[1] == width:
        return x
    factor = gcd(width, x.shape[1])
    return resample_poly(x, width // factor, x.shape[1] // factor, axis=1, padtype="line")


def features(frame, boards, target, arm, view_names):
    pieces = {}
    for name, rows_in_frame in frame.groupby("board", sort=True).indices.items():
        b = boards[name]
        left = int(np.ceil(b["centers"][target] - 80))
        right = left + 160
        assert 0 < left < right < b["length"]
        win = np.arange(b["length"])
        for selected in np.array_split(rows_in_frame, max(1, (len(rows_in_frame) + 999) // 1000)):
            offsets = b["spans"][arm + "_start"][frame.row_index.to_numpy()[selected]]
            x = b["rf"][offsets[:, None] + win] / b["divisor"]
            assert np.isfinite(x).all()
            local = x[:, left:right]
            before = resample_segment(x[:, :left])
            after = resample_segment(x[:, right:])
            magnitude = np.abs(local)
            freq = np.fft.rfftfreq(local.shape[1], 1 / b["fs"])
            power = np.abs(np.fft.rfft(local, axis=1))**2 / local.shape[1]**2
            power[:, 1:-1] *= 2
            bands = ((0, 2.5e6), (2.5e6, 5e6), (5e6, 10e6), (10e6, 20e6), (20e6, np.inf))
            spectrum = .5 * np.log(np.maximum(np.column_stack([
                np.mean(local**2, axis=1),
                *[power[:, (freq >= lo) & (freq < hi)].sum(1) for lo, hi in bands]
            ]), 1e-16))
            values = dict(target=local, before=before, after=after, abs=magnitude, spectrum=spectrum,
                          target_before=np.column_stack((before, local)),
                          target_after=np.column_stack((local, after)),
                          full=np.column_stack((before, local, after)),
                          spectrum_abs=np.column_stack((spectrum, magnitude)),
                          spectrum_signed=np.column_stack((spectrum, local)))
            for key in view_names:
                value = values[key]
                if key not in pieces:
                    pieces[key] = np.empty((len(frame), value.shape[1]), dtype=np.float32)
                pieces[key][selected] = value
    return pieces


def fit(name, X, y):
    if name == "LR":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=500, random_state=23))
    elif name == "SVM":
        model = make_pipeline(StandardScaler(), SVC(C=1., gamma="scale", cache_size=128))
    elif name == "RF":
        model = RandomForestClassifier(n_estimators=32, max_depth=8, min_samples_leaf=5,
                                       random_state=23, n_jobs=1)
    else:
        model = XGBClassifier(n_estimators=48, max_depth=3, learning_rate=.1, tree_method="hist",
                              max_bin=32, subsample=1, colsample_bytree=.8, n_jobs=1, random_state=23)
    return model.fit(X, y)


def predict(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def panel_weights(panel, matched):
    base = panel.weight.to_numpy(dtype=np.float64)
    if not matched:
        return base, 0
    groups = panel[panel.cell >= 0].groupby(["cell", "label"]).size().unstack(fill_value=0)
    if groups.empty or set(groups.columns) != {0, 1}:
        return np.zeros(len(panel)), 0
    cells = groups.index[(groups >= 5).all(axis=1)]
    out = np.zeros(len(panel))
    for cell in cells:
        for label in (0, 1):
            take = (panel.cell == cell) & (panel.label == label)
            out[take] = base[take] / base[take].sum(dtype=np.float64)
    return out, len(cells)


def curve(y, score, weight):
    return roc_curve(y, score, sample_weight=weight, drop_intermediate=False)


def threshold_under(roc, budget):
    fpr, tpr, threshold = roc
    # The last index at a repeated FPR also has the highest attainable TPR.
    idx = np.flatnonzero(fpr <= budget + 1e-12)[-1]
    return fpr[idx], tpr[idx], threshold[idx]


def expected_tpr(roc, budget):
    fpr, tpr, _ = roc
    left = np.searchsorted(fpr, budget + 1e-12, side="right") - 1
    if abs(fpr[left] - budget) <= 1e-12:
        return tpr[left]
    return tpr[left] + (budget - fpr[left]) / (fpr[left + 1] - fpr[left]) * (tpr[left + 1] - tpr[left])


def measure(meta, panel, scores, weights, n_common, thresholds):
    use = weights > 0
    y, score, w = panel.label.to_numpy()[use], scores[use], weights[use]
    n_neg, n_pos = int(sum(y == 0)), int(sum(y == 1))
    w_neg, w_pos = w[y == 0].sum(), w[y == 1].sum()
    roc = curve(y, score, w) if n_neg and n_pos else None
    rows = []
    for budget in BUDGETS:
        locked = thresholds[budget]
        metrics = dict(auc=None, recall_matched=None, recall_deterministic=None, fpr_deterministic=None,
                       recall_train_locked=None, fpr_train_locked=None)
        if roc is not None:
            fpr, recall, _ = threshold_under(roc, budget)
            metrics.update(auc=auc(roc[0], roc[1]), recall_matched=expected_tpr(roc, budget),
                           recall_deterministic=recall, fpr_deterministic=fpr)
        if locked is not None:
            fp = w[(score >= locked) & (y == 0)].sum()
            tp = w[(score >= locked) & (y == 1)].sum()
            metrics.update(recall_train_locked=tp / w_pos if w_pos else None,
                           fpr_train_locked=fp / w_neg if w_neg else None)
        rows.append(dict(**meta, budget=budget, negative=n_neg, positive=n_pos,
                         weight_negative=w_neg, weight_positive=w_pos, common_cells=n_common, **metrics))
    return rows


def run_pair(fold, pair, train, dev, boards, output, mode):
    k, target, lo, hi = pair
    label = f"{lo:0{k}b}↔{hi:0{k}b}"
    key = f"K{k}_I{target + 1}_{lo:0{k}b}_{hi:0{k}b}"
    meta = dict(fold=fold, K=k, target=target + 1, pair=label)
    dev_boards = sorted(dev.loc[dev.K == k, "board"].unique())
    subsets = []
    for frame in (train, dev):
        selected = frame[(frame.K == k) & frame.state.isin((lo, hi)) & frame.full_span &
                         (frame.cell >= 0)].copy().reset_index(drop=True)
        selected["label"] = (selected.state == hi).astype(np.int8)
        subsets.append(selected)
    train, dev = subsets
    fit_ids = balanced_indices(train, 128, 23)
    cal_ids = balanced_indices(train, 512, 23)
    fit_board = train.board.to_numpy()[fit_ids]
    cal_board = train.board.to_numpy()[cal_ids]
    cal_y, fit_y = train.label.to_numpy()[cal_ids], train.label.to_numpy()[fit_ids]
    fit_boards = sorted(set(fit_board))
    cal_weight = np.ones(len(cal_ids))
    for b in fit_boards:
        for cls in (0, 1):
            inds = (cal_board == b) & (cal_y == cls)
            cal_weight[inds] /= inds.sum()
    grouped = {}
    support = []
    for b in dev_boards:
        d = dev[dev.board == b]
        all_weights, _ = panel_weights(d, False)
        matched_weights, cells = panel_weights(d, True)
        grouped[b] = (d, all_weights, matched_weights, cells)
        support.append(dict(**meta, role="dev", board=b, negative=int(sum(d.label == 0)),
                            positive=int(sum(d.label == 1)), common_cells=cells,
                            matched_negative=int(sum((d.label == 0) & (matched_weights > 0))),
                            matched_positive=int(sum((d.label == 1) & (matched_weights > 0)))))
    for b, source in train.groupby("board"):
        _, cells = panel_weights(source, True)
        support.append(dict(**meta, role="train", board=b, negative=int(sum(source.label==0)),
                            positive=int(sum(source.label==1)), common_cells=cells,
                            fit_negative=int(sum((fit_board==b)&(fit_y==0))),
                            fit_positive=int(sum((fit_board==b)&(fit_y==1)))))
    if not fit_boards or dev.empty:
        return [], support, [dict(**meta, status="no_fit_or_dev", fit_boards=len(fit_boards), dev_points=len(dev))]
    assert set(fit_board).isdisjoint(dev_boards)
    union, back = np.unique(np.r_[fit_ids, cal_ids], return_inverse=True)
    fi, ci = back[:len(fit_ids)], back[len(fit_ids):]
    metrics, receipts = [], []
    arrays = {key: dev[key].to_numpy(dtype=str if key == "board" else None)
              for key in ("board", "source_row", "label", "cell", "weight", "row_index")}
    arrays.update(cal_board=np.asarray(cal_board, dtype=str), cal_label=cal_y, cal_weight=cal_weight,
                  cal_source_row=train.source_row.to_numpy()[cal_ids],
                  fit_board=np.asarray(fit_board, dtype=str), fit_label=fit_y,
                  fit_source_row=train.source_row.to_numpy()[fit_ids])
    arms = ("A",) if mode == "smoke" else ("A", "Z")
    model_names = ("LR",) if mode == "smoke" else MODELS
    view_names = ("target", "spectrum", "full") if mode == "smoke" else VIEWS
    for arm in arms:
        source = features(train.iloc[union], boards, target, arm, view_names)
        heldout = features(dev, boards, target, arm, view_names)
        for view in view_names:
            X, D = source[view], heldout[view]
            for name in model_names:
                score = predict(fit(name, X[fi], fit_y), D).astype(np.float64)
                assert np.isfinite(score).all()
                arrays[f"{arm}__{view}__{name}"] = score
                thresholds = dict.fromkeys(BUDGETS)
                rates = dict.fromkeys(BUDGETS)
                if len(fit_boards) >= 2:
                    oof = np.full(len(ci), np.nan)
                    for b in fit_boards:
                        learn, apply = fit_board != b, cal_board == b
                        oof[apply] = predict(fit(name, X[fi[learn]], fit_y[learn]), X[ci[apply]])
                    assert np.isfinite(oof).all()
                    arrays[f"cal__{arm}__{view}__{name}"] = oof
                    roc = curve(cal_y, oof, cal_weight)
                    for budget in BUDGETS:
                        rates[budget], _, thresholds[budget] = threshold_under(roc, budget)
                model_meta = dict(**meta, arm=arm, view=view, model=name)
                for budget in BUDGETS:
                    receipts.append(dict(**model_meta, status="scored", fit_boards=len(fit_boards),
                                         fit_points=len(fi), dev_points=len(dev), budget=budget,
                                         calibration_points=len(ci) if len(fit_boards) >= 2 else 0,
                                         train_realized_fpr=rates[budget], threshold=thresholds[budget]))
                for b, (d, all_weights, matched_weights, cells) in grouped.items():
                    for scope, weights in (("board", all_weights), ("matched_4x4", matched_weights)):
                        metrics.extend(measure(dict(**model_meta, board=b, support=scope), d,
                                               score[d.index], weights, cells, thresholds))
    dest = output / (fold + "_" + key + ".npz")
    tmp = dest.with_suffix(".writing.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(dest)
    return metrics, support, receipts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--folds", nargs="+", choices=FOLDS)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    packet = args.root / "experiments/v193_dataalign_rf_20261207/dataset"
    archived = args.root / "experiments/v192_state_information_20261204/results"
    inputs, boards = load_context(packet)
    folds = args.folds or (FOLDS[:1] if args.smoke else FOLDS)
    mode = "smoke" if args.smoke else "full"
    readback = []
    for fold in folds:
        begin = time.monotonic()
        config_path = Path(inputs["configs"]["A"][fold])
        assert sha(config_path) == inputs["config_sha256"]["A"][fold]
        assert sha(inputs["configs"]["Z"][fold]) == inputs["config_sha256"]["Z"][fold]
        entry = read(config_path)
        split = entry["folds"][0]
        assert split["fold"] == fold and not entry["outer_evaluation_permitted"]
        assert set(split["train"]).isdisjoint(split["validation"])
        assert set(split["test"]).isdisjoint(split["train"] + split["validation"])
        train, t_parity = frozen_labels(archived / fold / "TRAIN_RF.npz", boards, split["train"], "train")
        dev, d_parity = frozen_labels(archived / fold / "DEV_RF.npz", boards, split["validation"], "dev")
        for role, df in (("train", train), ("dev", dev)):
            for (b, k, s), group in df.groupby(["board", "K", "state"]):
                readback.append(dict(fold=fold, role=role, board=b, K=k, state=f"{s:0{k}b}" if s >= 0 else "unknown",
                                     rows=len(group), complete_both=int(group.full_span.sum()),
                                     complete_with_xy=int((group.full_span & (group.cell >= 0)).sum()),
                                     target_Z_parity=d_parity+t_parity if role == "dev" else 0))
        pairs = list(all_pairs())
        if args.smoke:
            pairs = [(2, 1, 2, 3), (3, 2, 6, 7)]
        rows, support, receipts = [], [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = {pair: pool.submit(run_pair, fold, pair, train, dev, boards, args.output, mode) for pair in pairs}
            for pair, task in tasks.items():
                m, s, r = task.result()
                rows.extend(m)
                support.extend(s)
                receipts.extend(r)
                print(f"{fold} {pair} {len(m)} metric records", flush=True)
        table(args.output / f"{fold}_BOARD.csv", rows)
        table(args.output / f"{fold}_SUPPORT.csv", support)
        table(args.output / f"{fold}_FIT.csv", receipts)
        print(f"{fold}: {time.monotonic() - begin:.1f} seconds", flush=True)
    table(args.output / "INPUT_SUPPORT.csv", readback)
    write_json(args.output / "RUN.json", dict(mode=mode, folds=folds, workers=args.workers,
               source_sha256=sha(__file__), dataset_input_sha256=sha(packet / "INPUT.json"),
               rf_manifest_sha256=inputs["rf_manifest_sha256"],
               python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
               sklearn=sklearn.__version__, pandas=pd.__version__, xgboost=xgboost.__version__))


if __name__ == "__main__":
    main()
