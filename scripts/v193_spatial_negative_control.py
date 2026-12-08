"""Replay v1.9.3 spatial blocks with negative controls and audit TCL4 acquisition."""
import argparse
from itertools import combinations
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from v193_cross_board_direction import load_panel, metrics_at2
from v193_rf_identifiability import features, fit, load_context, predict, read, sha, write_json

BOARDS = tuple(f"TCL4-{i}" for i in range(1,5))
BOARD_POS = {"TCL4-1":13,"TCL4-2":11,"TCL4-3":14,"TCL4-4":14}
VIEWS = ("D1_design_XY","D2_source_row","D2_export_rank","D3_RF_A_full","D3_RF_Z_full")


def sources(root, version, geometry):
    cfg = read(version/"dataset/configs/A/F1.json")
    catalog = read(cfg["catalog"])
    timebase = {r["board"]:r for r in read(cfg["timebase_calibration_path"])["rows"]}
    prior = root/"experiments/v19_propagation_events_20261201"
    calibration = read(prior/"tcl4_geometry_calibration_20261203/TCL4_CALIBRATION.json")
    previous = {r["board"]:r for r in calibration["board_results"]}
    corner = prior/"corner_mark_exclusion_20261203/dataset/CORNER_SOURCE_ROWS.npz"
    result = {}
    for e in catalog["entities"]:
        name=e["entity"]
        if name not in BOARDS:
            continue
        b = geometry[name]
        stage3=Path(e["source_index"]).parent
        stage2=Path(read(stage3/"manifest.json")["parent_run"])/stage3.name
        intermediate=read(stage2/"manifest.json")
        man=Path(intermediate["source_manifest"])
        acquisition=read(man.parent/"audit.json")
        assert acquisition["gain_db"]==BOARD_POS[name]
        txt_folder=Path(acquisition["source"])
        prefix=txt_folder.name.split("-10M",1)[0]
        ndt,=txt_folder.parent.glob(prefix+"-*.NDT")
        with ndt.open("rb") as stream:
            header=stream.read(14).decode("ascii").strip()
        legacy=previous[name]
        reg=read(legacy["registration_file"])
        affine=np.array(reg["coefficients"])
        assert sha(Path(reg["geometry_source"]))==reg["geometry_sha256"]
        directory=Path(e["index_dir"])
        raw=np.load(stage3/"rf_cropped_int16.npy",mmap_mode="r",allow_pickle=False)
        assert raw.shape==b["rf"].shape and raw.dtype==np.int16
        rows=b["spans"]["source_row"]
        with np.load(e["source_index"],allow_pickle=False) as pack:
            np.testing.assert_array_equal(pack["source_row"],rows)
            raw_xy=pack["xy_index"]
            local_xy=pack["xy_local_mm"]
            crop_start=pack["crop_start"]
            rfoffset=pack["offsets"][:-1]
        np.testing.assert_array_equal(rfoffset + 40,b["spans"]["Z_start"])
        projected=np.c_[b["xy"],np.ones(len(rows))]@affine
        coord_error=np.max(np.abs(projected-local_xy))
        with np.load(e["source_pool"],allow_pickle=False) as pool:
            np.testing.assert_array_equal(pool["source_row"],rows)
            np.testing.assert_array_equal(pool["xy_index"],raw_xy)
            np.testing.assert_array_equal(pool["xy_front_mm"],b["xy"])
            original_label=Path(pool["source_label_path"].item())
        with np.load(original_label,allow_pickle=False) as labels:
            np.testing.assert_array_equal(labels["source_row"],rows)
            nominal=labels["nominal_y"].astype(np.int8)
        arrays = {key: np.load(directory/(key+".npy"),mmap_mode="r",allow_pickle=False)
                  for key in ("y","label_mask","design_y","design_mask","eligible")}
        label_hash_match={key:sha(directory/(key+".npy"))==legacy["source_index_array_hashes"][key]
                          for key in arrays}
        with np.load(corner,allow_pickle=False) as mask:
            corners=mask[name]
        masked=np.zeros(len(rows),dtype=bool)
        np.testing.assert_array_equal(rows[corners[:,0]],corners[:,1])
        masked[corners[:,0]]=True
        known=arrays["label_mask"].astype(bool)
        design_known=arrays["design_mask"].astype(bool)
        fit_support=~masked & arrays["eligible"].astype(bool)
        table=pd.read_csv(man,usecols=["row","x","y","mtime_ns"])
        np.testing.assert_array_equal(table.row,np.arange(len(table)))
        np.testing.assert_array_equal(table.loc[rows,["x","y"]],raw_xy)
        # The exporter manifest enumerates filenames sorted by Y then X.
        np.testing.assert_array_equal(np.lexsort((table.x,table.y)),table.row)
        mt=table.mtime_ns.to_numpy(dtype=np.int64)
        t0=int(round(timebase[name]["t_start"]["median"]))
        result[name]=dict(geom=b,coordinate_residual_mm=float(coord_error),raw_xy=raw_xy,
                          local_xy=local_xy,affine=affine,coordinate_origin=affine[-1],
                          source_manifest=man,export_rank=table.mtime_ns.rank(method="average").to_numpy(),
                          timestamp_backward=int(np.count_nonzero(np.diff(mt)<0)),export_ties=len(mt)-len(np.unique(mt)),
                          gains=int(acquisition["gain_db"]),raw=raw,t0=t0,crop_start=crop_start,
                          positive_polarity="original signed int16 and signed low-pass",
                          gain_note=acquisition["gain_note"],geometry_reg_path=legacy["registration_file"],
                          raw_header=header,ndt_name=ndt.name,txt_folder=txt_folder.name,
                          arrays=arrays,fit_support=fit_support,
                          normal=(arrays["y"]==0).all(axis=1)&known.all(axis=1)&fit_support,
                          masked=masked,nominal=nominal, label_hash_match=label_hash_match,
                          label_mismatch=np.sum((arrays["y"]!=nominal)&known&~masked[:,None],axis=0),
                          design_mismatch=np.sum((arrays["design_y"]!=nominal)&design_known&~masked[:,None],axis=0),
                          n_rows=len(rows),raw_x_bounds=[int(raw_xy[:,0].min()),int(raw_xy[:,0].max())],
                          raw_y_bounds=[int(raw_xy[:,1].min()),int(raw_xy[:,1].max())],
                          signal_rate=int(intermediate["filter"]["sample_rate_hz"]),scan_step=acquisition["scan_step_mm"],
                          filter=intermediate["filter"],sos=intermediate["sos"],
                          gate_order_score=legacy["time_window_order_scores"],
                          fit_residual=reg["fit_residual_max_mm"],
                          n_corner=int(masked.sum()),corner_quadrants=legacy["corner_raw_quadrants"])
    assert len(result)==4
    return result


def compare_d(panel, geo, metadata, previous, output):
    y=panel.label.to_numpy()
    w=panel.weight.to_numpy(dtype=float)
    xy=panel[["x_mm","y_mm"]].to_numpy()
    source=panel.source_row.to_numpy()
    exported=np.array([metadata[name]["export_rank"][row] for name,row in zip(panel.board,source)])
    observation=dict(D1_design_XY=xy,D2_source_row=source[:,None],D2_export_rank=exported[:,None],
                     D3_RF_A_full=features(panel,geo,2,"A",["full"])["full"],
                     D3_RF_Z_full=features(panel,geo,2,"Z",["full"])["full"])
    rows, scores, errors, split_rows = [],{},[],[]
    origins=(("4mm_shift2",previous/"verified_results",2),("2mm_rot30",previous/"focus_grid_2mm/rotated_30deg",0))
    for mode, folder, expected in origins:
        name="K3_I3_110_111_BLOCK_SCORES.npz"
        with np.load(folder/name,allow_pickle=False) as z:
            visits=[m for key in z.files if (m:=re.fullmatch(r"(TCL4-[1-4])__([02])__(\d)__source_row",key))]
            for match in visits:
                b,origin,fold=match.groups()
                if int(origin)!=expected:
                    continue
                tag=f"{b}__{origin}__{fold}"
                index=panel[panel.board==b].set_index("source_row").assign(ix=lambda frame:panel.loc[panel.board==b].index)
                test=index.loc[z[tag+"__source_row"],"ix"].to_numpy()
                train=index.loc[z[tag+"__fit_source_row"],"ix"].to_numpy()
                np.testing.assert_array_equal(y[test],z[tag+"__label"])
                assert len(set(train)&set(test))==0
                minimum=float(cKDTree(xy[test]).query(xy[train])[0].min())
                assert minimum>=1-1e-12
                identity=f"{mode}__{b}__{fold}"
                scores[identity+"__fit_source_row"]=source[train]
                scores[identity+"__test_source_row"]=source[test]
                scores[identity+"__label"]=y[test]
                scores[identity+"__weights"]=w[test]
                split_rows.append(dict(grid=mode,board=b,fold=int(fold),minimum_train_test_mm=minimum,
                                       fit_n=len(train),test_n=len(test),class_zero=int(sum(y[test]==0)),
                                       class_one=int(sum(y[test]==1))))
                for name in VIEWS:
                    x=observation[name]
                    for model in ("LR","SVM"):
                        with_model=fit(model,x[train],y[train])
                        score=predict(with_model,x[test])
                        scores[identity+"__"+name+"__"+model]=score
                        if model=="LR" and name=="D3_RF_A_full":
                            ref=z[tag+"__full__within"]
                            np.testing.assert_allclose(score,ref,atol=1e-10,rtol=1e-10)
                            errors.append(float(np.max(np.abs(score-ref))))
                        stats=metrics_at2(y[test],score,w[test])
                        rows.append(dict(grid=mode,board=b,fold=int(fold),arm=name,model=model,
                                         fit_n0=int(sum(y[train]==0)),fit_n1=int(sum(y[train]==1)),**stats))
    data=pd.DataFrame(rows)
    data.to_csv(output/"D_FOLD_METRICS.csv",index=False,encoding="utf-8-sig")
    group_cols=["grid","board","arm","model"]
    metrics=["auc","recall_2pct","fpr_deterministic","recall_deterministic","n0","n1"]
    group=data.groupby(group_cols)
    board=group[metrics[:4]].mean().join(group[metrics[4:]].sum()).reset_index()
    board.to_csv(output/"D_BOARD_METRICS.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(split_rows).to_csv(output/"D_SPLIT_MATCH.csv",index=False,encoding="utf-8-sig")
    np.savez_compressed(output/"D_SCORES.npz",**scores)
    return dict(replayed_blocks=len(errors),max_rf_score_error=max(errors),metric_rows=len(rows),
                split_archive_sha256={mode:sha(folder/"K3_I3_110_111_BLOCK_SCORES.npz")
                                      for mode,folder,_ in origins})


def front_waves(meta, rows, half_width=32):
    b=meta["geom"]
    sign=meta["t0"]-40
    starts=b["spans"]["A_start"][rows]
    offsets=starts[:,None]+sign+np.arange(-half_width,half_width+1)
    assert offsets.min()>=0
    return meta["raw"][offsets],b["rf"][offsets]


def evaluate_front(raw, filtered, name, population):
    assert len(raw)==len(filtered)
    abspeak=np.max(np.abs(raw.astype(np.float32)),axis=1)
    high=np.abs(raw[:,:-2])>=.9*abspeak[:,None]
    flat=(raw[:,:-2]==raw[:,1:-1])&(raw[:,:-2]==raw[:,2:])&high
    p=np.max(raw,axis=1)
    n=-np.min(raw,axis=1)
    rms=np.sqrt(np.mean(filtered*filtered,axis=1))
    lag_axis=np.arange(-(raw.shape[1]//2),raw.shape[1]//2+1)
    pos_time=lag_axis[raw.argmax(1)]
    neg_time=lag_axis[raw.argmin(1)]
    return dict(board=name,population=population,n=len(raw),peak_positive_median=float(np.median(p)),
                peak_negative_abs_median=float(np.median(n)),raw_peak_abs_median=float(np.median(abspeak)),
                filtered_rms_p10=float(np.quantile(rms,.1)),filtered_rms_median=float(np.median(rms)),
                filtered_rms_p90=float(np.quantile(rms,.9)),raw_high_plateau_fraction=float(flat.any(1).mean()),
                raw_positive_peak_ns=float(np.median(pos_time)*5),raw_negative_peak_ns=float(np.median(neg_time)*5),
                positive_peak_precedes_negative_fraction=float(np.mean(pos_time<neg_time)))


def signed_correlation(left,right):
    la=left-left.mean(axis=-1,keepdims=True)
    rb=right-right.mean(axis=-1,keepdims=True)
    den=np.linalg.norm(la,axis=-1)*np.linalg.norm(rb,axis=-1)
    return np.sum(la*rb,axis=-1)/den


def compare_e(panel, meta, output):
    # Common physical locations, established using reliable states and the active angle mask.
    xy=np.stack(np.meshgrid(np.linspace(10,90,17),np.linspace(10,90,17)),axis=-1).reshape(-1,2)
    valid=np.ones(len(xy),dtype=bool)
    closest={}
    for name,b in meta.items():
        r=np.flatnonzero(b["normal"])
        distance,i=cKDTree(b["geom"]["xy"][r]).query(xy)
        valid &= distance<=.45
        closest[name]=(r[i],distance)
    assert valid.sum()>100
    front, maps, matches, scores = [],[],[],[]
    raw_refs, filt_refs={},{}
    for name,b in meta.items():
        current=panel[panel.board==name]
        sel=current.row_index.to_numpy()
        active=b["arrays"]["y"][sel]
        expected=np.c_[np.ones(len(current),dtype=np.int8),np.ones(len(current),dtype=np.int8),current.label]
        mismatch_current=int(np.count_nonzero(active!=expected))
        mismatch_nominal=int(np.count_nonzero(b["nominal"][sel]!=expected))
        assert b["arrays"]["label_mask"][sel].all() and not b["masked"][sel].any()
        assert mismatch_current==mismatch_nominal==0
        rel=closest[name][0][valid]
        raw, filtered=front_waves(b,rel)
        raw_refs[name],filt_refs[name]=raw,filtered
        front.append(evaluate_front(raw,filtered,name,"000_matched_design_grid"))
        n0,n1=(sel[current.label.to_numpy()==j] for j in (0,1))
        for state, rows in zip(("110","111"),(n0,n1)):
            front.append(evaluate_front(*front_waves(b,rows),name,state))
        for j,i in enumerate(np.flatnonzero(valid)):
            row=rel[j]
            near=b["geom"]["xy"][row]
            matches.append(dict(board=name,anchor=i,anchor_x=xy[i,0],anchor_y=xy[i,1],
                 source_row=int(b["geom"]["spans"]["source_row"][row]),x_mm=near[0],y_mm=near[1],
                 anchor_error_mm=closest[name][1][i]))
        entry={key: b[key] for key in (
            "coordinate_residual_mm","fit_residual","gains","gain_note","signal_rate","scan_step","filter",
            "sos","ndt_name","txt_folder","raw_header","n_rows","label_hash_match","raw_x_bounds","raw_y_bounds",
            "n_corner","corner_quadrants","timestamp_backward","export_ties","geometry_reg_path","gate_order_score")}
        xy0,xy1=(b["geom"]["xy"][rows] for rows in (n0,n1))
        maps.append(dict(**entry,board=name,determinant_design_to_scan=float(np.linalg.det(b["affine"][:2])),
                         affine=b["affine"].tolist(),coord_origin_mm=b["coordinate_origin"].tolist(),
                         label_mismatch_full=b["label_mismatch"].tolist(),
                         design_mismatch_full=b["design_mismatch"].tolist(),
                         case_110=len(n0),case_111=len(n1),case_label_disagreements=mismatch_current,
                         case_design_disagreements=mismatch_nominal,design_center_110=xy0.mean(0).tolist(),
                         design_center_111=xy1.mean(0).tolist(),
                         closest_110_111_mm=float(cKDTree(xy0).query(xy1)[0].min()),
                         seed_t_start_sample=b["t0"],crop_start_median=float(np.median(b["crop_start"])),
                         target_centers_after_left_crop=b["geom"]["centers"].tolist()))
    for left,right in combinations(BOARDS,2):
        for flavor,data in (("raw",raw_refs),("LP20",filt_refs)):
            a,b=data[left],data[right]
            same=signed_correlation(a,b)
            n=8
            best=np.stack([signed_correlation(a[:,n:-n],b[:,n+lag:b.shape[1]-n+lag]) for lag in range(-n,n+1)],axis=1)
            med_a=np.median(a,axis=0)
            med_b=np.median(b,axis=0)
            freq=np.fft.rfftfreq(512,5e-9)
            sa=np.fft.rfft(med_a*np.hanning(len(med_a)),n=512)
            sb=np.fft.rfft(med_b*np.hanning(len(med_b)),n=512)
            phase={f"phase_B_minus_A_at_{f}MHz_deg":float(np.angle((sb*np.conj(sa))[np.argmin(np.abs(freq-f*1e6))],deg=True))
                   for f in (5,8,10)}
            scores.append(dict(board_A=left,board_B=right,trace=flavor,n=len(a),
                median_signed_corr=float(np.median(same)),p10_signed_corr=float(np.quantile(same,.1)),
                negative_corr=int(sum(same<0)),median_best_corr_within8=float(np.median(best.max(1))),
                median_best_lag_samples=float(np.median(best.argmax(1)-n)),**phase))
    write_json(output/"E_MAPPING_AND_SETUP.json",dict(boards=maps,common_normal_grid_points=int(valid.sum()),
        gain_source="2026-10-20 ingestion records and source NDT file names; not a readout of vendor binary settings",
        timing_source="indexed original slice and 200 MHz versioned processing/acquisition manifest",
        metadata_scope="row sorted by raw Y then X; TXT mtimes are filesystem/export metadata",
        coupling_scope="front waveform proxies; physical coupling and independent scanner clock absent"))
    pd.DataFrame(front).to_csv(output/"E_FRONT_METRICS.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(scores).to_csv(output/"E_FRONT_PAIRWISE.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(matches).to_csv(output/"E_000_MATCHED_GRID.csv",index=False,encoding="utf-8-sig")
    np.savez_compressed(output/"E_COMMON_FRONT_RF.npz",**{f"{name}_raw":v for name,v in raw_refs.items()},
                        **{f"{name}_LP20":v for name,v in filt_refs.items()})
    return dict(boards=len(maps),development_pair_rows=len(panel),common_normal_grid_points=int(valid.sum()),
                label_mismatches_D=int(sum(m["case_label_disagreements"] for m in maps)))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    a.out.mkdir(exist_ok=False)
    version=a.root/"experiments/v193_dataalign_rf_20261207"
    _,geo=load_context(version/"dataset")
    panel=load_panel(version/"rf_identifiability_20261207/results",geo,3,2,6,7)
    meta=sources(a.root,version,geo)
    d=compare_d(panel,geo,meta,version/"cross_board_direction_20261207",a.out)
    print("D complete",d,flush=True)
    e=compare_e(panel,meta,a.out)
    print("E complete",e,flush=True)
    write_json(a.out/"VERIFY.json",dict(D=d,E=e,input_sha256=sha(version/"dataset/INPUT.json"),
        code_sha256=sha(__file__),files={p.name:sha(p) for p in sorted(a.out.iterdir())}))


if __name__=="__main__":
    main()
