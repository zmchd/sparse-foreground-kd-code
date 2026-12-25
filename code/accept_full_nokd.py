#!/usr/bin/env python3
"""Evaluate segmentation counts and verify frozen network state."""
import os
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

EXT = Path(os.environ.get("REPRO_EXTENSION_DIR", "extension")).resolve()
PROJ = Path(os.environ.get("REPRO_PROJECT_DIR", "FSS-SAM3")).resolve()
TRAINER = PROJ / "model" / "distillation" / "train_kd_match_v2.py"
THRESHOLD = 0.5          # hardcoded in eval_miou; not an argv flag
SMOOTH = 1e-7
MARKER = "ACCEPT"

# Declared BEFORE any full-run number is read (plan section 4 wants the fixed
# threshold and the single selection rule recorded before launch; the same
# discipline applies to the acceptance criterion itself).  All three are in IoU
# POINTS and are deliberately generous -- the goal is to separate "learned
# foreground" from "emitted background everywhere", which the round-1 baseline
# shows is a real failure mode, not to set a performance bar.
FG_MARGIN_IOU_POINTS = 1.0        # must beat the measured all-background value
POS_IMG_IOU_FLOOR = 0.10          # a positive image at >= 10% IoU shows overlap
MIN_FRACTION_POSITIVE_IMAGES = 0.5  # a majority of positive images must clear it


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load_modules():
    if str(TRAINER.parent) not in sys.path:
        sys.path.insert(0, str(TRAINER.parent))
    if str(EXT / "code") not in sys.path:
        sys.path.insert(0, str(EXT / "code"))
    import train_kd_match_v2
    import train_bnfix
    return train_kd_match_v2, train_bnfix


def buf_fingerprint(model):
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(str(t.dtype).encode())
        h.update(t.detach().cpu().contiguous().view(-1).numpy().tobytes())
    return h.hexdigest()


def detect_variant(trainer, bn_mod, ck, device):
    """Read the variant out of the weights.  Same rule as write_run_recipe.py;
    kept here too so acceptance does not depend on a separate file having run."""
    cfg = ck["config"]
    s = trainer.YOLOSegStudent(
        model_size=cfg["student_size"], pretrained=False,
        yolo_version=int(cfg["yolo_version"]), weight_path=cfg["weight_path"],
        head_hidden=None, head_refine=None).to(device)
    ref = {k for k in s.state_dict()
           if k.endswith((".running_mean", ".running_var"))}
    del s
    sd = ck["student_state"]

    def grp(prefixes):
        pre = tuple(prefixes)
        live = [k for k in sd if k.startswith(pre)
                and k.endswith((".running_mean", ".running_var"))]
        exp = [k for k in ref if k.startswith(pre)
               and k.endswith((".running_mean", ".running_var"))]
        return {"n_live": len(live), "n_expected": len(exp),
                "absent_live": [k for k in live if k not in ref]}
    bb, hd = grp(("detect_model.",)), grp(("adapters.", "seg_head."))

    # reference values for the drift test
    s2 = trainer.YOLOSegStudent(
        model_size=cfg["student_size"], pretrained=False,
        yolo_version=int(cfg["yolo_version"]), weight_path=cfg["weight_path"],
        head_hidden=None, head_refine=None)
    refv = {k: v.detach().cpu().clone() for k, v in s2.state_dict().items()
            if k.endswith((".running_mean", ".running_var"))}
    del s2
    ident = drift = 0
    worst = 0.0
    for k in sd:
        if not (k.startswith("detect_model.")
                and k.endswith((".running_mean", ".running_var"))):
            continue
        if k not in refv:
            continue
        d = float((sd[k].float() - refv[k].float()).abs().max())
        worst = max(worst, d)
        ident += int(d == 0.0)
        drift += int(d != 0.0)
    nbt = [k for k in sd if k.startswith("detect_model.")
           and k.endswith(".num_batches_tracked")]

    if hd["n_live"] == 0 and hd["n_expected"] > 0:
        v = "groupnorm_head"
    elif drift == 0 and ident > 0:
        v = "freeze_backbone_bn"
    else:
        v = "baseline"
    return v, {
        "detected_variant": v,
        "backbone": {**bb, "identical_to_init": ident, "drifted_from_init": drift,
                     "worst_abs_diff": worst},
        "head": hd,
        "backbone_num_batches_tracked_max":
            (max(int(sd[k]) for k in nbt) if nbt else None),
        "backbone_frozen_as_expected": drift == 0 and ident > 0,
        "head_batch_norm_present": hd["n_live"] > 0,
    }


def evaluate(trainer, student, dataset, device, limit=None):
    """Per-image evaluation mirroring eval_miou, but KEEPING the per-image rows.

    Mirrors eval_miou's conventions exactly: logits bilinearly resized to the
    ORIGINAL size, sigmoid > 0.5, smooth=1e-7, an empty union scoring 1.0.
    """
    student.eval()
    n = min(limit or len(dataset), len(dataset))
    rows = []
    skipped = []
    for i in range(n):
        try:
            _, target_datas, _cat_id, cat_name = dataset[i]
            target_data = target_datas[0]
            x, gt_mask, orig_size = trainer.prepare_student_input(
                target_data, student.input_size, device)
            x = x.to(device)
            gt_mask = gt_mask.to(device)
            with torch.no_grad():
                logits, _ = student(x)
            if logits is None:
                skipped.append({"index": i, "why": "logits None"})
                continue
            lr = F.interpolate(logits, size=orig_size, mode="bilinear",
                               align_corners=False).squeeze().cpu()
            gt = gt_mask.squeeze().cpu()
            pred = (torch.sigmoid(lr) > THRESHOLD)
            tgt = (gt > 0.5)
            inter = int((pred & tgt).sum())
            union = int(pred.sum()) + int(tgt.sum()) - inter
            iou = (inter + SMOOTH) / (union + SMOOTH)
            bg_inter = int((~pred & ~tgt).sum())
            bg_union = int((~pred).sum()) + int((~tgt).sum()) - bg_inter
            bg_iou = (bg_inter + SMOOTH) / (bg_union + SMOOTH)
            tp = inter
            fp = int((pred & ~tgt).sum())
            fn = int((~pred & tgt).sum())
            tn = bg_inter
            h, w = tgt.shape
            rows.append({
                "index": i,
                "query": str(target_data.get("path", "")),
                "cat": cat_name,
                "is_positive": bool(tgt.sum() > 0),
                "native_hw": [int(h), int(w)],
                "gt_fg_px": int(tgt.sum()),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "iou": iou, "bg_iou": bg_iou, "fb_iou": (iou + bg_iou) / 2.0,
                "pred_fg_px": int(pred.sum()),
                "pred_sha256": sha256_bytes(pred.numpy().astype(np.uint8).tobytes()),
                "logits_sha256": sha256_bytes(lr.numpy().astype(np.float32).tobytes()),
            })
        except Exception as e:                       # noqa: BLE001
            skipped.append({"index": i, "why": "%s: %s" % (type(e).__name__, e)})
    return rows, skipped


def metrics(rows):
    n = len(rows)
    if not n:
        return {}
    empty = [r for r in rows if r["gt_fg_px"] == 0]
    pos = [r for r in rows if r["gt_fg_px"] > 0]
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    tn = sum(r["tn"] for r in rows)
    fpr_px_empty = None
    if empty:
        efp = sum(r["fp"] for r in empty)
        etn = sum(r["tn"] for r in empty)
        fpr_px_empty = efp / (efp + etn) if (efp + etn) else None
    m = {
        "n_images": n, "n_empty_gt": len(empty), "n_positive": len(pos),
        "empty_gt_fraction": len(empty) / n,
        "mIoU_mean_per_image": float(np.mean([r["iou"] for r in rows]) * 100),
        "mIoU_positive_macro": (float(np.mean([r["iou"] for r in pos]) * 100)
                                if pos else None),
        "FB-IoU_mean_per_image": float(np.mean([r["fb_iou"] for r in rows]) * 100),
        "FB-IoU_positive_macro": (float(np.mean([r["fb_iou"] for r in pos]) * 100)
                                  if pos else None),
        "pooled": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                   "pixel_iou": 100.0 * tp / (tp + fp + fn) if (tp + fp + fn) else None,
                   "precision": 100.0 * tp / (tp + fp) if (tp + fp) else None,
                   "recall": 100.0 * tp / (tp + fn) if (tp + fn) else None},
        "empty_gt_pixel_FPR_percent": (None if fpr_px_empty is None
                                       else 100.0 * fpr_px_empty),
        "empty_gt_image_FPR_percent": (
            None if not empty
            else 100.0 * sum(1 for r in empty if r["pred_fg_px"] > 0) / len(empty)),
    }
    return m


def iou_from_counts(tp, fp, fn, tn):
    """The same formulas eval_miou uses, from counts.

    bg_union = (~pred).sum() + (~tgt).sum() - bg_inter = tn + fp + fn, which is
    why the background term is symmetric with the foreground one.
    """
    iou = (tp + SMOOTH) / (tp + fp + fn + SMOOTH)
    bg_iou = (tn + SMOOTH) / (tn + fp + fn + SMOOTH)
    return iou, bg_iou, (iou + bg_iou) / 2.0


def all_background_reference(rows):
    """What a predictor that emits background everywhere would score HERE.

    MEASURED, not reasoned about, and pushed through the same aggregation as the
    real rows.  The first version of this function DERIVED the floor as the
    empty-GT fraction for both metrics, which is wrong for FB-IoU: an
    all-background prediction has bg_iou = 1.0 everywhere and an empty union on
    exactly the empty-GT images, so its per-image FB-IoU is
    (1 + 1)/2 = 1.0 on empty images and ~0.5 on non-empty ones.  Its FB-IoU
    floor is therefore near 100 when empty images dominate, NOT the empty
    fraction.  That error made the "beat the floor" test pass for the baseline,
    which predicts literally nothing -- a column labelled FB-IoU floor computed
    with the mIoU formula.  So the reference is now built as synthetic count
    rows and aggregated by the same metrics() used for real predictions.
    """
    n = len(rows)
    if not n:
        return {}
    synth = []
    for r in rows:
        total = int(r["native_hw"][0]) * int(r["native_hw"][1])
        gt = r["gt_fg_px"]
        # all-background: nothing predicted positive
        tp, fp, fn, tn = 0, 0, gt, total - gt
        iou, bg_iou, fb = iou_from_counts(tp, fp, fn, tn)
        synth.append({"gt_fg_px": gt, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                      "iou": iou, "bg_iou": bg_iou, "fb_iou": fb,
                      "pred_fg_px": 0})
    m = metrics(synth)
    return {
        "n_images": n, "n_empty_gt": m["n_empty_gt"],
        "mIoU_percent": m["mIoU_mean_per_image"],
        "FB-IoU_percent": m["FB-IoU_mean_per_image"],
        "mIoU_positive_macro_percent": m["mIoU_positive_macro"],
        "FB-IoU_positive_macro_percent": m["FB-IoU_positive_macro"],
        "pooled_pixel_iou_percent": m["pooled"]["pixel_iou"],
        "precision_percent": m["pooled"]["precision"],
        "recall_percent": m["pooled"]["recall"],
        "empty_gt_pixel_FPR_percent": m["empty_gt_pixel_FPR_percent"],
        "empty_gt_image_FPR_percent": m["empty_gt_image_FPR_percent"],
        "derivation": ("a synthetic all-background prediction is pushed through "
                       "the SAME metrics() as the real rows, so the floor cannot "
                       "be computed with a different formula than the score it "
                       "is compared against.  mIoU floor = empty-GT fraction; "
                       "FB-IoU floor is NOT -- see the docstring."),
    }


def build(trainer, bn_mod, ck, device, variant):
    cfg = ck["config"]
    cls = (trainer.YOLOSegStudent if variant == "baseline"
           else bn_mod.make_patched(variant))
    s = cls(model_size=cfg["student_size"], pretrained=False,
            yolo_version=int(cfg["yolo_version"]), weight_path=cfg["weight_path"],
            head_hidden=None, head_refine=None).to(device)
    want, have = set(s.state_dict()), set(ck["student_state"])
    if want != have:
        raise SystemExit("REFUSING: variant %r does not reproduce the checkpoint "
                         "key set (missing=%s unexpected=%s)"
                         % (variant, sorted(want - have)[:4], sorted(have - want)[:4]))
    s.load_state_dict(ck["student_state"])
    return s


def write_maps(rows, ckpt, trainer, bn_mod, device, dataset, outdir, variant):
    """Per-image overlays at NATIVE resolution -- the resolution mIoU is scored at."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    s = build(trainer, bn_mod, ck, device, variant)
    s.eval()
    written = []
    for i in range(len(rows)):
        _, target_datas, _cat_id, _cat_name = dataset[i]
        td = target_datas[0]
        x, gt_mask, orig_size = trainer.prepare_student_input(
            td, s.input_size, device)
        with torch.no_grad():
            logits, _ = s(x.to(device))
        lr = F.interpolate(logits, size=orig_size, mode="bilinear",
                           align_corners=False).squeeze().cpu()
        pred = (torch.sigmoid(lr) > THRESHOLD).numpy()
        gt = (gt_mask.squeeze().cpu().numpy() > 0.5)
        img = Image.open(td["path"]).convert("RGB")
        img = np.asarray(img.resize((pred.shape[1], pred.shape[0])))
        ov = img.copy()
        ov[gt] = (0.45 * ov[gt] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
        ov[pred & ~gt] = (0.45 * ov[pred & ~gt] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
        ov[pred & gt] = (0.45 * ov[pred & gt] + 0.55 * np.array([255, 255, 0])).astype(np.uint8)
        p = outdir / ("%05d_%s_pos%d.png" % (i, Path(td["path"]).stem,
                                             int(gt.sum() > 0)))
        Image.fromarray(ov).save(p)
        written.append({"index": i, "file": str(p), "sha256": sha256_file(p)})
    return {"dir": str(outdir), "n": len(written), "files": written}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-manifest", required=True)
    ap.add_argument("--data-root", default=str(PROJ / "datasets" / "mvtec_anomaly_detection"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps-dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    trainer, bn_mod = load_modules()
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(a.ckpt)

    def emit(t):
        print("%s %s" % (MARKER, t), flush=True)

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    variant, prov = detect_variant(trainer, bn_mod, ck, device)
    rep = {"probe": "accept_full_nokd", "checkpoint": {
        "name": ckpt.name, "path": str(ckpt), "sha256": sha256_file(ckpt),
        "epoch_in_file": ck.get("epoch")},
        "run_config": ck["config"],
        "threshold": THRESHOLD, "smooth": SMOOTH,
        "val_manifest": a.val_manifest, "test_manifest_read": False,
        "device": device, "provenance": prov, "variant": variant}
    emit("variant=%s  backbone_frozen_as_expected=%s  head_bn_present=%s"
         % (variant, prov["backbone_frozen_as_expected"], prov["head_batch_norm_present"]))
    emit("backbone buffers: %d identical, %d drifted, worst=%.4g, nbt=%s"
         % (prov["backbone"]["identical_to_init"], prov["backbone"]["drifted_from_init"],
            prov["backbone"]["worst_abs_diff"], prov["backbone_num_batches_tracked_max"]))

    # ---- the trainer's own metric FIRST, on a pristine load ----------------
    student = build(trainer, bn_mod, ck, device, variant)
    student.eval()
    ds = trainer.ManifestEpisodeDataset(str(a.val_manifest), data_root=a.data_root)
    fp0 = buf_fingerprint(student)
    trainer_metrics = trainer.eval_miou(student, ds, device,
                                        max_episodes=a.limit or len(ds))
    mode_after = "train" if any(m.training for m in student.modules()) else "eval"
    student.eval()
    fp1 = buf_fingerprint(student)
    rep["trainer_eval_miou"] = {k: (float(v) if isinstance(v, (int, float, np.floating))
                                    else v) for k, v in trainer_metrics.items()}
    rep["integrity"] = {
        "fingerprint_before": fp0, "fingerprint_after": fp1,
        "eval_pass_modifies_no_buffer": fp0 == fp1,
        "mode_after_trainer_eval_miou": mode_after,
        "note": ("eval_miou ends with student.train(), so it returns a model in "
                 "TRAIN mode whatever it was given.  eval() is re-asserted above "
                 "before the fingerprint and before every later forward; any "
                 "forward run after it without that would use per-batch "
                 "statistics and, if the model were unfrozen, rewrite them."),
    }
    emit("trainer metric: mIoU=%.4f FB-IoU=%.4f nz_mIoU=%.4f nz_FB-IoU=%.4f "
         "(n_eval=%s nz=%s)  eval_modifies_nothing=%s  mode_left_as=%s"
         % (rep["trainer_eval_miou"].get("mIoU", -1),
            rep["trainer_eval_miou"].get("FB-IoU", -1),
            rep["trainer_eval_miou"].get("nz_mIoU", -1),
            rep["trainer_eval_miou"].get("nz_FB-IoU", -1),
            rep["trainer_eval_miou"].get("n_eval"),
            rep["trainer_eval_miou"].get("nz_count"),
            fp0 == fp1, mode_after))

    # ---- independent per-image pass ---------------------------------------
    student.eval()
    rows, skipped = evaluate(trainer, student, ds, device, a.limit)
    rep["per_image"] = rows
    rep["skipped"] = skipped
    rep["metrics_independent"] = metrics(rows)
    rep["all_background_reference"] = all_background_reference(rows)

    mi = rep["metrics_independent"]
    abl = rep["all_background_reference"]
    emit("independent: mIoU=%.4f FB-IoU=%.4f pos_macro_mIoU=%s pos_macro_FB=%s"
         % (mi.get("mIoU_mean_per_image", -1), mi.get("FB-IoU_mean_per_image", -1),
            mi.get("mIoU_positive_macro"), mi.get("FB-IoU_positive_macro")))
    emit("pooled: pixel_iou=%s precision=%s recall=%s"
         % (mi.get("pooled", {}).get("pixel_iou"), mi.get("pooled", {}).get("precision"),
            mi.get("pooled", {}).get("recall")))
    emit("empty GT (%d/%d): pixel FPR=%.4f%%  image FPR=%.4f%%"
         % (mi.get("n_empty_gt", -1), mi.get("n_images", -1),
            mi.get("empty_gt_pixel_FPR_percent") or 0.0,
            mi.get("empty_gt_image_FPR_percent") or 0.0))
    emit("all-background reference (MEASURED on THIS val set): mIoU=%.4f "
         "FB-IoU=%.4f pos_macro_IoU=%.4f recall=%.4f"
         % (abl.get("mIoU_percent", -1), abl.get("FB-IoU_percent", -1),
            abl.get("mIoU_positive_macro_percent", -1),
            abl.get("recall_percent") or 0.0))

    # ---- "did it learn foreground" evidence ---------------------------------
    # This is the check plan section 5 turns on ("逐图结果证实学到了前景"), so it
    # has to be the strictest thing here rather than the loosest.
    #
    # The first version required only that mIoU and FB-IoU exceed their
    # all-background floors and that positive macro IoU be > 0.  On the smoke
    # test the BASELINE -- which predicts nothing at all, pooled recall 0.0 --
    # passed it, with pos_macro_mIoU = 8.87e-10.  Two reasons:
    #   * > 0 is toothless against the smooth=1e-7 offset, which puts a floor
    #     under every IoU that would otherwise be exactly 0;
    #   * "FB-IoU above floor" was vacuous because the floor was mis-derived
    #     (see all_background_reference).
    # So the comparison is now against the MEASURED reference with an explicit
    # margin, and the positive images are counted individually.
    def beats(value, floor):
        return (value is not None and floor is not None
                and (value - floor) >= FG_MARGIN_IOU_POINTS)

    n_pos = mi.get("n_positive") or 0
    pos_rows = [r for r in rows if r["gt_fg_px"] > 0]
    n_pos_real = sum(1 for r in pos_rows if r["iou"] >= POS_IMG_IOU_FLOOR)
    frac_pos_real = (n_pos_real / n_pos) if n_pos else 0.0
    rep["foreground_evidence"] = {
        "margin_iou_points": FG_MARGIN_IOU_POINTS,
        "pos_image_iou_floor": POS_IMG_IOU_FLOOR,
        "n_positive": n_pos,
        "n_positive_with_iou_at_or_above_floor": n_pos_real,
        "fraction_positive_with_iou_at_or_above_floor": frac_pos_real,
        "min_fraction_required": MIN_FRACTION_POSITIVE_IMAGES,
        "argmax_positive_iou": (max((r["iou"] for r in pos_rows), default=None)),
        "median_positive_iou": (float(np.median([r["iou"] for r in pos_rows]))
                                if pos_rows else None),
        "pooled_recall_percent": mi.get("pooled", {}).get("recall"),
        "why": ("a degenerate all-background predictor gets pos_macro_mIoU at the "
                "smooth offset (1e-7) and pooled recall 0, so requiring only "
                "'> 0' or 'above a derived floor' certifies it.  The margin and "
                "the per-image count are both declared before the run is read."),
    }

    emit("foreground evidence: positive images %d/%d at IoU>=%.2f (need %.0f%%), "
         "median pos IoU=%s, argmax pos IoU=%s"
         % (n_pos_real, n_pos, POS_IMG_IOU_FLOOR,
            100 * MIN_FRACTION_POSITIVE_IMAGES,
            rep["foreground_evidence"]["median_positive_iou"],
            rep["foreground_evidence"]["argmax_positive_iou"]))

    checks = {
        "trainer_n_eval_matches_independent": (
            rep["trainer_eval_miou"].get("n_eval") == mi.get("n_images")),
        "trainer_mIoU_matches_independent": (
            abs((rep["trainer_eval_miou"].get("mIoU") or -1)
                - mi.get("mIoU_mean_per_image", -2)) < 0.5),
        "above_all_background_mIoU": beats(mi.get("mIoU_mean_per_image"),
                                          abl.get("mIoU_percent")),
        "above_all_background_FB_IoU": beats(mi.get("FB-IoU_mean_per_image"),
                                             abl.get("FB-IoU_percent")),
        "above_all_background_pos_macro_IoU": beats(mi.get("mIoU_positive_macro"),
                                                    abl.get("mIoU_positive_macro_percent")),
        "positive_images_show_real_overlap": (
            frac_pos_real >= MIN_FRACTION_POSITIVE_IMAGES),
        "positive_images_were_evaluated": n_pos > 0,
        "pooled_recall_above_floor": (
            (mi.get("pooled", {}).get("recall") or 0) >= FG_MARGIN_IOU_POINTS),
        "backbone_frozen_as_expected": prov["backbone_frozen_as_expected"],
        "eval_pass_modifies_no_buffer": fp0 == fp1,
        "no_episodes_silently_skipped": len(skipped) == 0,
    }
    rep["checks"] = checks
    # `learned_foreground` is scoped to the FOREGROUND question, not to
    # all(checks): folding backbone_frozen_as_expected in would make an unfrozen
    # baseline fail this for a reason that has nothing to do with whether it
    # segmented anything, and the two must be reportable separately.  The
    # baseline has to fail here ON ITS OWN METRICS for this test to mean
    # anything.
    FG_CHECKS = ("above_all_background_mIoU", "above_all_background_FB_IoU",
                 "above_all_background_pos_macro_IoU",
                 "positive_images_show_real_overlap",
                 "positive_images_were_evaluated",
                 "pooled_recall_above_floor")
    rep["foreground_checks_used"] = list(FG_CHECKS)
    rep["learned_foreground"] = bool(all(checks[k] for k in FG_CHECKS))
    rep["foreground_evidence"]["reference_note"] = (
        "negative controls for this gate: the round-1 baseline checkpoint (which "
        "predicts all background) must give learned_foreground=False, and a "
        "freeze_backbone_bn checkpoint must give True.  Both are measured in "
        "test_accept_gate.sh; the gate is not allowed to gate the full run until "
        "it has been seen to fire in both directions.")

    # ---- save-then-reload --------------------------------------------------
    import tempfile, shutil
    tmp = Path(tempfile.mkdtemp(prefix="accept_reload_"))
    try:
        dst = tmp / (ckpt.stem + ".pt")
        torch.save({"student_state": ck["student_state"],
                    "config": ck["config"]}, dst)
        r2 = torch.load(dst, map_location="cpu", weights_only=False)
        s2 = build(trainer, bn_mod, r2, device, variant)
        rows2, skipped2 = evaluate(trainer, s2, ds, device, a.limit)
        eq = [x["pred_sha256"] == y["pred_sha256"] for x, y in zip(rows2, rows)]
        eql = [x["logits_sha256"] == y["logits_sha256"] for x, y in zip(rows2, rows)]
        rep["save_reload"] = {
            "n_images": len(eq), "n_pred_identical": int(sum(eq)),
            "n_logits_identical": int(sum(eql)),
            "predictions_reproduced": all(eq), "logits_reproduced": all(eql),
            "n_skipped_on_reload": len(skipped2),
        }
        emit("save-reload: preds %d/%d identical, logits %d/%d identical"
             % (sum(eq), len(eq), sum(eql), len(eql)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ---- train mode, diagnosis only ---------------------------------------
    student.train()
    rows_tr, _ = evaluate(trainer, student, ds, device, a.limit)
    rep["train_mode_diagnostic_only"] = metrics(rows_tr)
    emit("train-mode (DIAGNOSTIC ONLY, not a result): mIoU=%.4f FB-IoU=%.4f"
         % (rep["train_mode_diagnostic_only"].get("mIoU_mean_per_image", -1),
            rep["train_mode_diagnostic_only"].get("FB-IoU_mean_per_image", -1)))

    if a.maps_dir:
        student.eval()
        rep["maps"] = write_maps(rows, ckpt, trainer, bn_mod, device, ds,
                                 a.maps_dir, variant)
        emit("maps: %d written to %s" % (rep["maps"]["n"], a.maps_dir))

    rep["not_established"] = [
        "that this fixes the published degradation, or changes the arm ranking: "
        "that needs the same recipe applied to every arm",
        "that the training loss is comparable across arms: unrelated to this run",
    ]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2, default=str) + "\n")
    emit("CHECKS %s" % json.dumps(checks, sort_keys=True))
    emit("LEARNED_FOREGROUND=%s -> %s" % (rep["learned_foreground"], a.out))
    return 0 if all(checks.values()) else 3


if __name__ == "__main__":
    sys.exit(main())
