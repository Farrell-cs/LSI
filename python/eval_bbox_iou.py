import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from train_export import (
    FC_SHIFT,
    EarlyExitMobileNetV2,
    compute_hw_cam_bbox,
    extract_integer_params,
    infer_int_hw_single_pass,
    top2_margin,
)


def load_oxford_pet_test(data_dir: Path):
    pet_dir = data_dir / "oxford-iiit-pet"
    test_txt = pet_dir / "annotations" / "test.txt"
    imgs_dir = pet_dir / "images"
    trimaps_dir = pet_dir / "annotations" / "trimaps"

    imgs_u8 = []
    labels = []
    gt_fg_boxes = []
    gt_fgb_boxes = []
    skipped = 0

    lines = [ln.strip() for ln in test_txt.read_text().splitlines() if ln.strip()]
    for ln in lines:
        parts = ln.split()
        img_id = parts[0]
        species = int(parts[2])  # 1=cat -> 0, 2=dog -> 1
        lbl = 0 if species == 1 else 1

        img = Image.open(imgs_dir / f"{img_id}.jpg").convert("RGB")
        trimap = Image.open(trimaps_dir / f"{img_id}.png")
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        if side != w or side != h:
            img = img.crop((left, top, left + side, top + side))
            trimap = trimap.crop((left, top, left + side, top + side))

        img32 = np.asarray(img.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        tri = np.asarray(trimap, dtype=np.uint8)

        ys1, xs1 = np.where(tri == 1)
        ys13, xs13 = np.where((tri == 1) | (tri == 3))
        if len(xs1) == 0:
            if len(xs13) == 0:
                skipped += 1
                continue
            ys1, xs1 = ys13, xs13

        # Map tight pixel bbox in [0, side) to continuous [0, 8] CAM grid coordinates
        scale = 8.0 / float(side)
        box_fg = (
            float(xs1.min()) * scale,
            float(ys1.min()) * scale,
            float(xs1.max() + 1) * scale,
            float(ys1.max() + 1) * scale,
        )
        box_fgb = (
            float(xs13.min()) * scale,
            float(ys13.min()) * scale,
            float(xs13.max() + 1) * scale,
            float(ys13.max() + 1) * scale,
        )
        imgs_u8.append(img32)
        labels.append(lbl)
        gt_fg_boxes.append(box_fg)
        gt_fgb_boxes.append(box_fgb)

    return (
        np.stack(imgs_u8, axis=0),
        np.array(labels, dtype=np.int64),
        gt_fg_boxes,
        gt_fgb_boxes,
        skipped,
    )


def box_iou(box_a, box_b):
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def run_batched_fms_and_logits(imgs_u8, params, device, batch_size=256, hflip=False):
    def run_conv_exact(x_i64, name, kernel, groups, pool, relu_en):
        w = torch.from_numpy(params[name]["w"].astype(np.float64)).to(device)
        b = torch.from_numpy(params[name]["b"].astype(np.float64)).to(device)
        shift = params[name]["shift"]
        y_i64 = torch.round(F.conv2d(x_i64.to(torch.float64), w, b, stride=1, padding=(1 if kernel == 3 else 0), groups=groups)).to(torch.int64)
        if relu_en:
            y_i64 = torch.clamp(y_i64, min=0)
        if shift > 0:
            y_i64 = (y_i64 + (1 << (shift - 1))) >> shift
        y_i64 = torch.clamp(y_i64, 0 if relu_en else -128, 127)
        if pool:
            y_i64 = F.max_pool2d(y_i64.to(torch.float64), 2, 2).to(torch.int64)
        return y_i64

    def run_gap_fc_exact(fm_i64, name):
        gap = fm_i64.sum(dim=(2, 3)) >> 6
        w = torch.from_numpy(params[name]["w"].astype(np.float64)).to(device)
        b = torch.from_numpy(params[name]["b"].astype(np.int64)).to(device)
        shift = params[name]["shift"]
        acc = torch.round(gap.to(torch.float64) @ w.t()).to(torch.int64) + b.unsqueeze(0)
        if shift > 0:
            acc = (acc + (1 << (shift - 1))) >> shift
        return torch.clamp(acc, -32768, 32767).to(torch.int16).cpu().numpy()

    ee_l, dp_l, ee_fm, dp_fm = [], [], [], []
    n = len(imgs_u8)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_u8 = imgs_u8[start:start + batch_size]
            if hflip:
                batch_u8 = batch_u8[:, :, ::-1, :]
            x = torch.from_numpy((batch_u8.astype(np.int32) - 128).transpose(0, 3, 1, 2).astype(np.int64)).to(device)
            f1 = run_conv_exact(x, "conv1", 3, 1, True, True)
            f2 = run_conv_exact(f1, "conv2", 3, 1, True, True)
            fm_ee = run_conv_exact(f2, "conv3", 3, 1, False, True)

            e1 = run_conv_exact(fm_ee, "irb1_e", 1, 1, False, True)
            d1 = run_conv_exact(e1, "irb1_d", 3, 192, False, True)
            p1 = run_conv_exact(d1, "irb1_p", 1, 1, False, False)
            res1 = torch.clamp(fm_ee + p1, 0, 127)

            e2 = run_conv_exact(res1, "irb2_e", 1, 1, False, True)
            d2 = run_conv_exact(e2, "irb2_d", 3, 256, False, True)
            p2 = run_conv_exact(d2, "irb2_p", 1, 1, False, False)
            fm_deep = torch.clamp(res1 + p2, 0, 127)

            ee_l.append(run_gap_fc_exact(fm_ee, "fc_ee"))
            dp_l.append(run_gap_fc_exact(fm_deep, "fc_deep"))
            ee_fm.append(fm_ee.cpu().numpy().astype(np.int8))
            dp_fm.append(fm_deep.cpu().numpy().astype(np.int8))

    return (
        np.concatenate(ee_l, axis=0),
        np.concatenate(dp_l, axis=0),
        np.concatenate(ee_fm, axis=0),
        np.concatenate(dp_fm, axis=0),
    )


def evaluate_bbox_iou(params, imgs_u8, labels, gt_fg_boxes, gt_fgb_boxes, ee_thr, tta_thr, deltas=(0, 1, 2), device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ee_l0, dp_l0, ee_fm0, dp_fm0 = run_batched_fms_and_logits(imgs_u8, params, device, hflip=False)
    _, dp_l1, _, dp_fm1 = run_batched_fms_and_logits(imgs_u8, params, device, hflip=True)

    n = len(labels)
    final_preds = np.zeros(n, dtype=np.int64)
    final_fms = np.zeros((n, 64, 8, 8), dtype=np.int8)
    is_ee = np.zeros(n, dtype=bool)
    is_tta = np.zeros(n, dtype=bool)

    for i in range(n):
        p_ee, m_ee = top2_margin(ee_l0[i])
        if m_ee >= ee_thr:
            is_ee[i] = True
            final_preds[i] = p_ee
            final_fms[i] = ee_fm0[i]
        else:
            p_dp, m_dp = top2_margin(dp_l0[i])
            if m_dp < tta_thr:
                is_tta[i] = True
                avg_l = (dp_l0[i].astype(np.int32) + dp_l1[i].astype(np.int32)) >> 1
                p_tta, _ = top2_margin(avg_l)
                final_preds[i] = p_tta
                final_fms[i] = dp_fm1[i, :, :, ::-1]
            else:
                final_preds[i] = p_dp
                final_fms[i] = dp_fm0[i]

    # Bit-exact spot check against infer_int_hw_single_pass
    for idx in range(min(20, n)):
        img_i8 = (imgs_u8[idx].astype(np.int32) - 128).transpose(2, 0, 1).astype(np.int8)
        ref = infer_int_hw_single_pass(img_i8, params)
        assert np.array_equal(ref["logits_ee"], ee_l0[idx])
        assert np.array_equal(ref["logits_deep"], dp_l0[idx])

    cls_acc = round(float((final_preds == labels).mean() * 100.0), 2)
    results = {
        "num_images": int(n),
        "cls_acc_pct": cls_acc,
        "ee_rate_pct": round(float(is_ee.mean() * 100.0), 2),
        "tta_rate_pct": round(float(is_tta.mean() * 100.0), 2),
        "by_delta": {},
    }

    for delta in deltas:
        cam_shift = FC_SHIFT + int(delta)
        ious_fg = np.zeros(n, dtype=np.float64)
        ious_fgb = np.zeros(n, dtype=np.float64)
        sat_px = 0
        sat_imgs = 0
        zero_max_imgs = 0

        for i in range(n):
            fc_w = params["fc_ee"]["w"] if is_ee[i] else params["fc_deep"]["w"]
            cam_u8, bbox = compute_hw_cam_bbox(final_fms[i], fc_w, int(final_preds[i]), cam_shift)
            sat_cnt = int((cam_u8 == 255).sum())
            sat_px += sat_cnt
            if sat_cnt > 0:
                sat_imgs += 1
            if int(cam_u8.max()) == 0:
                zero_max_imgs += 1
            pred_box = (float(bbox[0]), float(bbox[1]), float(bbox[2] + 1), float(bbox[3] + 1))
            ious_fg[i] = box_iou(pred_box, gt_fg_boxes[i])
            ious_fgb[i] = box_iou(pred_box, gt_fgb_boxes[i])

        results["by_delta"][str(delta)] = {
            "cam_shift": cam_shift,
            "fg_miou": round(float(ious_fg.mean()), 4),
            "fg_iou_ge_05_pct": round(float((ious_fg >= 0.5).mean() * 100.0), 2),
            "fg_border_miou": round(float(ious_fgb.mean()), 4),
            "fg_border_iou_ge_05_pct": round(float((ious_fgb >= 0.5).mean() * 100.0), 2),
            "sat_255_pixel_pct": round(100.0 * sat_px / float(n * 64), 2),
            "sat_255_image_pct": round(100.0 * sat_imgs / float(n), 2),
            "zero_cam_image_pct": round(100.0 * zero_max_imgs / float(n), 2),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qat-ckpt", type=str, default="python/early_exit_cnn_qat.pt")
    parser.add_argument("--meta-json", type=str, default="sim/hex/model_meta.json")
    parser.add_argument("--ee-thr", type=int, default=None)
    parser.add_argument("--tta-thr", type=int, default=None)
    parser.add_argument("--update-meta", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = json.loads((root / args.meta_json).read_text()) if (root / args.meta_json).exists() else {}
    ee_thr = args.ee_thr if args.ee_thr is not None else int(meta.get("ee_threshold", 35))
    tta_thr = args.tta_thr if args.tta_thr is not None else int(meta.get("tta_threshold", 89))

    model = EarlyExitMobileNetV2(use_eca=False).to(device)
    model.load_state_dict(torch.load(root / args.qat_ckpt, map_location=device, weights_only=True))
    model.enable_qat(True)
    model.eval()
    params = extract_integer_params(model)

    imgs_u8, labels, gt_fg, gt_fgb, skipped = load_oxford_pet_test(root / "python" / "data")
    print(f"Loaded Oxford-IIIT Pet test.txt: {len(labels)} images (skipped={skipped}), EE={ee_thr}, TTA={tta_thr}")
    res = evaluate_bbox_iou(params, imgs_u8, labels, gt_fg, gt_fgb, ee_thr, tta_thr, deltas=(0, 1, 2), device=device)
    res["total_test_txt"] = int(len(labels) + skipped)
    res["skipped_empty_trimap"] = int(skipped)
    print(json.dumps(res, indent=2))
    if args.update_meta and (root / args.meta_json).exists():
        meta["oxford_pet_bbox_iou"] = res
        (root / args.meta_json).write_text(json.dumps(meta, indent=2))
        print(f"Updated {args.meta_json} with oxford_pet_bbox_iou.")


if __name__ == "__main__":
    main()
