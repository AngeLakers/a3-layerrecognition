"""Generated 48-cell receipts only. No real RF, checkpoint loads or training."""
from dataclasses import asdict
import json
import shutil

import numpy as np
import pytest

from a3_ultrasound import prafe_v197_compare as check
from a3_ultrasound import prafe_v197_run as run


def fake_scores(roles, arm):
    board, row, y, refs, scores, k = [], [], [], [], [], []
    for i, name in enumerate(roles["score"]):
        width = run.fit.data.PLATES[name]
        index = 0
        for code in range(2**width):
            if name == "TCL4-1" and code == 4:
                continue
            for n in range(64):
                bits = list(map(int, format(code, f"0{width}b"))) + [0]*(3-width)
                z = [2*v-1 for v in bits]
                # Gains fix half the 11 errors. Both interventions fix the rest.
                if width == 2 and code == 3:
                    limit = 12 if arm.endswith("NOGAIN") else 6 if arm.endswith("CNR") else 0
                    if n < limit:
                        z[1] = -1
                    if arm == "I_SHIFT" and n == 0:
                        z[0] = -1
                if arm == "I_AUX" and width == 3 and code == 1 and n == 0:
                    z[2] = -1
                board.append(name)
                row.append(10*index)
                refs.append((i, index))
                k.append(width)
                y.append(bits)
                scores.append(z)
                index += 1
    real = np.arange(3) < np.array(k)[:, None]
    weights = np.where(np.array(y).sum(1) == 0, 3., 1.)
    return dict(refs=np.array(refs), board=np.array(board), row=np.array(row), weight=weights,
                interface=real, reliable=real.copy(), y=np.array(y), score=np.array(scores, float),
                T0=np.array(scores, float))


def fake_inner(folder, roles):
    data = fake_scores({"score": roles["cal"]}, "I_CNR")
    mask = np.zeros(len(data["board"]), dtype=bool)
    for i, name in enumerate(roles["cal"]):
        board = data["board"] == name
        data["refs"][board, 0] = roles["fit6"].index(name)
        positive = data["y"].any(1)
        keep = board & positive & (data["refs"][:, 1] % 64 == 0)
        mask |= keep
        mask[np.flatnonzero(board & ~positive)[:3*keep.sum()]] = True
    data["weight"][:] = 1.
    rows = {k: data[k][mask] for k in (*run.META, "refs")}
    np.savez(folder/"inner_rows.npz", **rows)
    return rows


def fake_epochs(folder, epochs, shape):
    digests = {}
    for epoch in range(1, epochs+1):
        filename = f"e{epoch:02d}.pt"
        # Opaque non-executable fixture. The comparison must only hash these bytes.
        (folder/filename).write_bytes(f"synthetic checkpoint {epoch}".encode())
        digests[filename] = run.fingerprint(folder/filename)
        np.save(folder/f"inner_ema_{epoch:02d}.npy", np.zeros(shape), allow_pickle=False)
    return digests


def save_scores(folder, data):
    np.savez(folder/"ema.npz", **data)
    np.savez(folder/"raw.npz", **data)
    report = run.board_report(data, data["score"], data["interface"])
    run.publish(folder/"reports.json", {"ema": report, "raw": report})


def seal(folder, done):
    done["outputs"] = {p.name: run.fingerprint(p) for p in folder.iterdir()
                       if p.name != "DONE.json" and p.suffix != ".pt"}
    run.publish(folder/"DONE.json", done)


def fake_cell(root, spec, digest, group, arm):
    roles = spec["groups"][group]
    folder = root/f"{group}-{arm}-s23"
    folder.mkdir()
    inner = fake_inner(folder, roles)
    key = dict(run_id=folder.name, group=group, arm=spec["arms"][arm],
               mode=spec["mode"], version=spec["version"], seed=23, config_sha256=digest,
               roles=roles, protocol=run.fit.PROTOCOL, archive=run.fit.ARCHIVE,
               r6_design=run.old.DIGEST, pointer="0"*64, private_design="1"*64,
               lock="2"*64, inner_refs_sha256=run.refs_digest(inner["refs"]), execution=dict(package_sha256="4"*64))
    run.publish(folder/"run.json", {"config": spec, "key": key})
    selector, history = run.Selector(), []
    for e in range(1, 13):
        selector.observe(e, .75, .01, .02)
        history.append(dict(epoch=e, inner=dict(i2=.875, i3=.625, score=.75, fpr2=.01, fpr3=.02),
                            selector=asdict(selector), by_board=dict.fromkeys(roles["fit4"]),
                            refs_sha256=f"{e:064x}", steps=1, jitter={"-1": 2, "1": 2, "0": 12}))
    ck = fake_epochs(folder, 12, inner["y"].shape)
    run.publish(folder/"history.json", history)
    selection = dict(key=key, status="SELECTED", epochs=12, selector=asdict(selector),
                     history_sha256=run.fingerprint(folder/"history.json"), checkpoints=ck)
    run.publish(folder/"selection.json", selection)
    save_scores(folder, fake_scores(roles, arm))
    seal(folder, dict(status="DONE", key=key, selector=asdict(selector), checkpoints=ck))


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    config = root/"execution.json"
    spec = run.design(run.CONFIG)
    spec["run_authorized"] = True
    run.publish(config, spec)
    digest = run.fingerprint(config)
    for group in spec["groups"]:
        for arm in spec["arms"]:
            fake_cell(root, spec, digest, group, arm)
    return root


def test_all_pairs_and_additional_protection(generated, capsys):
    config = generated/"execution.json"
    check.main(["--root", str(generated), "--config", str(config)])
    result = json.loads(capsys.readouterr().out)
    assert result["issues"] == {}
    assert sum(map(len, result["cells"].values())) == 48
    pairs = result["comparisons"]
    assert len(pairs) == 5
    for b in "IRT":
        item = pairs[f"{b}_CNR-{b}_NOGAIN"]
        assert item["status"] == "PASS" and item["passed"]
        assert item["r4"]["k2_wins"] == 6 and len(item["r4"]["delete_one"]) == 10
    a, shift = pairs["I_AUX-I_CNR"], pairs["I_SHIFT-I_CNR"]
    assert a["r4"]["passed"] and shift["r4"]["passed"]
    assert a["failed"] == ["i3_macro"] and shift["failed"] == ["shift_k2_i1"]
    assert a["status"] == shift["status"] == "FAIL"
    assert a["i3_ba_delta"] == pytest.approx(-1/384)
    assert shift["guard_error_delta"]["K2_I1_fnr"] == pytest.approx(1/128)
    endpoint = result["endpoints"]["I_SHIFT"]
    assert endpoint["shift"]["actual_rate"] == .25
    assert [len(endpoint["i3"]["pairs"][p]) for p in run.I3] == [4, 4, 3]
    assert endpoint["strict"]["double"]["support"] == 64*(6+4*3)
    assert endpoint["strict"]["multi"]["support"] == 64*(6+4*4)
    assert all(v["110/111_fpr"]["support"] == 64 for v in endpoint["occluded_i3"].values())


def test_missing_guard_and_wrong_roles_are_incomplete(generated, tmp_path):
    root = tmp_path/"incomplete"
    shutil.copytree(generated, root, ignore=shutil.ignore_patterns("G1-I_CNR-s23"))
    for name, field in (("G2-R_CNR-s23", "guard"), ("G3-T_NOGAIN-s23", "roles")):
        path = root/name/"DONE.json"
        done = run.read_json(path)
        if field == "guard":
            done["status"] = "FAILED_GUARD"
        else:
            done["key"]["roles"]["fit4"].reverse()
        run.publish(path, done)
    result = check.compare(root, root/"execution.json")
    assert all(r["status"] == "INCOMPLETE" and r["passed"] is None
               for r in result["comparisons"].values())
    assert "FAILED_GUARD" in result["issues"]["R_CNR"]["G2"]
    assert "identity" in result["issues"]["T_NOGAIN"]["G3"]


def test_misalignment_invalidates_only_related_pairs(generated, tmp_path):
    root = tmp_path/"changed"
    shutil.copytree(generated, root)
    for i, key in enumerate(("row", "weight", "order")):
        arm = ("I_AUX", "R_NOGAIN", "T_CNR")[i]
        folder = root/f"G1-{arm}-s23"
        with np.load(folder/"ema.npz") as z:
            data = dict(z)
        if key == "order":
            data = {k: v[::-1] for k, v in data.items()}
        else:
            data[key][0] += 1
        save_scores(folder, data)
        seal(folder, run.read_json(folder/"DONE.json"))
    result = check.compare(root, root/"execution.json")
    assert not result["issues"]
    pairs = result["comparisons"]
    for name in ("I_AUX-I_CNR", "R_CNR-R_NOGAIN", "T_CNR-T_NOGAIN"):
        assert pairs[name]["status"] == "INCOMPLETE" and "mismatch" in pairs[name]["reason"]
    assert pairs["I_CNR-I_NOGAIN"]["passed"] and pairs["I_SHIFT-I_CNR"]["status"] == "FAIL"


@pytest.mark.parametrize("filename", ["ema.npz", "reports.json", "selection.json", "history.json",
                                      "inner_ema_02.npy", "inner_rows.npz", "raw.npz", "e03.pt"])
def test_bad_hash(generated, tmp_path, filename):
    folder = tmp_path/"G1-I_CNR-s23"
    shutil.copytree(generated/folder.name, folder)
    with (folder/filename).open("ab") as buf:
        buf.write(b"tamper")
    config = generated/"execution.json"
    with pytest.raises(ValueError, match="Changed"):
        check.cell(folder, run.design(config), run.fingerprint(config), "G1", "I_CNR")


def test_resealed_invalid_selector(generated, tmp_path):
    folder = tmp_path/"G1-I_CNR-s23"
    shutil.copytree(generated/folder.name, folder)
    selection, done = (run.read_json(folder/f) for f in ("selection.json", "DONE.json"))
    done["selector"]["selected"] = selection["selector"]["selected"] = 12
    run.publish(folder/"selection.json", selection)
    seal(folder, done)
    config = generated/"execution.json"
    with pytest.raises(ValueError, match="locked"):
        check.cell(folder, run.design(config), run.fingerprint(config), "G1", "I_CNR")


def test_disagreeing_report(generated, tmp_path):
    folder = tmp_path/"G1-I_CNR-s23"
    shutil.copytree(generated/folder.name, folder)
    run.publish(folder/"reports.json", {"ema": {}})
    seal(folder, run.read_json(folder/"DONE.json"))
    config = generated/"execution.json"
    with pytest.raises(ValueError, match="EMA report differs"):
        check.cell(folder, run.design(config), run.fingerprint(config), "G1", "I_CNR")


def test_replay_waits_for_first_eligible_epoch(generated, tmp_path):
    folder = tmp_path/"G1-I_CNR-s23"
    shutil.copytree(generated/folder.name, folder)
    selection, done = (run.read_json(folder/f) for f in ("selection.json", "DONE.json"))
    history = run.read_json(folder/"history.json")
    template = history[0]
    selector = run.Selector()
    history = []
    for epoch in range(1, 21):
        fpr = .03 if epoch < 15 else .01
        selector.observe(epoch, .75, fpr, .02)
        history.append(dict(template, epoch=epoch, selector=asdict(selector),
                            inner=dict(template["inner"], fpr2=fpr)))
    assert selector.selected == 15 and selector.stopped
    with np.load(folder/"inner_rows.npz") as inner:
        ck = fake_epochs(folder, 20, inner["y"].shape)
    done["selector"] = selection["selector"] = asdict(selector)
    done["checkpoints"] = selection["checkpoints"] = ck
    selection["epochs"] = 20
    run.publish(folder/"history.json", history)
    selection["history_sha256"] = run.fingerprint(folder/"history.json")
    run.publish(folder/"selection.json", selection)
    seal(folder, done)
    config = generated/"execution.json"
    _, stats, *_ = check.cell(folder, run.design(config), run.fingerprint(config), "G1", "I_CNR")
    assert stats["epoch"] == 15 and stats["epochs"] == 20


@pytest.mark.parametrize("filename", ["e01.pt", "e12.pt", "inner_ema_05.npy", "raw.npz", "inner_rows.npz"])
def test_missing_files(generated, tmp_path, filename):
    folder = tmp_path/"G1-I_CNR-s23"
    shutil.copytree(generated/folder.name, folder, ignore=shutil.ignore_patterns(filename))
    config = generated/"execution.json"
    with pytest.raises(ValueError, match="missing"):
        check.cell(folder, run.design(config), run.fingerprint(config), "G1", "I_CNR")


@pytest.mark.parametrize("filename", ["../outside.json", r"..\outside.npz", "C:/outside.npy",
                                      "C:outside.json", "/outside.json"])
def test_untrusted_manifest_paths(generated, tmp_path, filename):
    folder = tmp_path/"G1-I_CNR-s23"
    shutil.copytree(generated/folder.name, folder)
    done = run.read_json(folder/"DONE.json")
    done["outputs"][filename] = "0"*64
    run.publish(folder/"DONE.json", done)
    config = generated/"execution.json"
    with pytest.raises(ValueError, match="Invalid output path"):
        check.cell(folder, run.design(config), run.fingerprint(config), "G1", "I_CNR")


@pytest.mark.parametrize("name", ["inner_rows.npz", "raw.npz"])
def test_rehashed_row_changes(generated, tmp_path, name):
    folder = tmp_path/"G1-I_CNR-s23"
    shutil.copytree(generated/folder.name, folder)
    with np.load(folder/name) as z:
        changed = {field: z[field][::-1] for field in z.files}
    np.savez(folder/name, **changed)
    seal(folder, run.read_json(folder/"DONE.json"))
    config = generated/"execution.json"
    with pytest.raises(ValueError, match="inner rows|Raw/EMA row mismatch"):
        check.cell(folder, run.design(config), run.fingerprint(config), "G1", "I_CNR")


def test_dropped_inventory_entry_and_extra_hash(generated, tmp_path):
    folder = tmp_path/"G1-I_CNR-s23"
    shutil.copytree(generated/folder.name, folder)
    done = run.read_json(folder/"DONE.json")
    config = generated/"execution.json"
    spec, sha = run.design(config), run.fingerprint(config)
    original = done["outputs"].pop("inner_ema_04.npy")
    run.publish(folder/"DONE.json", done)
    with pytest.raises(ValueError, match="Incomplete outputs"):
        check.cell(folder, spec, sha, "G1", "I_CNR")
    done["outputs"]["inner_ema_04.npy"] = original
    done["outputs"]["extra.json"] = "0"*64
    run.publish(folder/"DONE.json", done)
    with pytest.raises(ValueError, match="extra.json"):
        check.cell(folder, spec, sha, "G1", "I_CNR")
