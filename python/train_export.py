import argparse
import io
import json
import math
import os
import random
import tarfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import torchvision
import torchvision.transforms as T

CLASSES = ["cat", "dog", "deer", "horse"]
# Official CIFAR-10 class indices: cat=3, dog=5, deer=4, horse=7 -> mapped to 0, 1, 2, 3
CIFAR_CLASS_IDS = [3, 5, 4, 7]
# Official STL-10 class indices:   cat=3, dog=5, deer=4, horse=6 -> mapped to 0, 1, 2, 3
STL10_CLASS_IDS = [3, 5, 4, 6]

SEED = 42
FC_SHIFT = 5  # Max |acc| = 32*127*127 = 516,128 -> >>5 = 16,129 < 32,767 (zero INT16 overflow, 2x finer margin resolution)
FAST_CYCLES_RTL = 187857  # Exact XSim cycle count (6-layer 32-lane WP486 RTL)
DEEP_CYCLES_RTL = 361249  # Exact XSim cycle count (6-layer 32-lane WP486 RTL)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FakeQuantWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, scale):
        q = torch.clamp(torch.round(w / scale), -127, 127)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class FakeQuantActReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        q = torch.clamp(torch.round(F.relu(x) / scale), 0, 127)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output):
        # Zero gradient for negative inputs (matching ReLU), straight-through in [0, 127*scale]
        mask = (x_mask := ctx.saved_tensors[0]) if hasattr(ctx, "saved_tensors") and len(ctx.saved_tensors) > 0 else None
        return grad_output, None


class FakeQuantActReLUSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.save_for_backward(x, scale)
        q = torch.clamp(torch.round(F.relu(x) / scale), 0, 127)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output):
        x, scale = ctx.saved_tensors
        max_val = 127.0 * scale
        mask = (x > 0.0) & (x <= max_val)
        return grad_output * mask.to(grad_output.dtype), None


class FakeQuantBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b, acc_scale):
        q = torch.round(b / acc_scale)
        return q * acc_scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class FakeQuantGAPFloor(torch.autograd.Function):
    """Exact hardware GAP: floor(sum_64 / 64) in integer domain with STE."""
    @staticmethod
    def forward(ctx, fm, act_scale):
        # fm is already quantized to integer multiples of act_scale in [0..127]
        fm_int = torch.round(fm / act_scale)
        gap_int = torch.floor(fm_int.sum(dim=(2, 3)) / 64.0)
        return gap_int * act_scale

    @staticmethod
    def backward(ctx, grad_output):
        # Mean gradient distributed equally across 8x8 spatial positions
        grad_fm = grad_output.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 8) / 64.0
        return grad_fm, None


def round_shift_right_np(x, shift):
    if shift <= 0:
        return x << (-shift)
    return (x + (1 << (shift - 1))) >> shift


class QATConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, pool=False):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=True)
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = pool
        self.qat_enabled = False
        self.register_buffer("in_scale", torch.tensor(1.0 / 128.0))
        self.register_buffer("w_scale", torch.tensor(1.0 / 64.0))
        self.register_buffer("act_scale", torch.tensor(1.0 / 32.0))

    def fold_bn(self):
        """Differentiable BN folding (uses frozen running_mean/running_var during QAT)."""
        w = self.conv.weight
        b = self.conv.bias
        mean = self.bn.running_mean.detach()
        var = self.bn.running_var.detach()
        gamma = self.bn.weight
        beta = self.bn.bias
        std = torch.sqrt(var + self.bn.eps)
        scale = gamma / std
        w_folded = w * scale.view(-1, 1, 1, 1)
        b_folded = (b - mean) * scale + beta
        return w_folded, b_folded

    def calibrate_power2_scales(self, cur_in_scale, act_samples):
        with torch.no_grad():
            self.in_scale.fill_(float(cur_in_scale))
            w_f, _ = self.fold_bn()
            w_max = float(w_f.abs().max().item())
            w_exp = math.ceil(math.log2(max(w_max / 127.0, 1e-6)))
            self.w_scale.fill_(2.0 ** w_exp)

            # Use 99.95th percentile across calibration set so a single outlier does not waste half the INT7 range
            flat = act_samples.reshape(-1)
            if flat.numel() > 1_000_000:
                stride = max(1, flat.numel() // 1_000_000)
                flat = flat[::stride]
            a_ref = float(torch.quantile(flat.float(), 0.9995).item()) if flat.numel() > 1000 else float(flat.max().item())
            a_exp = math.ceil(math.log2(max(a_ref / 127.0, 1e-6)))
            # Guarantee non-negative right shift: act_scale >= in_scale * w_scale
            min_a_exp = int(round(math.log2(cur_in_scale * (2.0 ** w_exp))))
            a_exp = max(a_exp, min_a_exp)
            self.act_scale.fill_(2.0 ** a_exp)

    def forward(self, x):
        if not self.qat_enabled:
            y = self.bn(self.conv(x))
            y = F.relu(y)
        else:
            w_f, b_f = self.fold_bn()
            wq = FakeQuantWeight.apply(w_f, self.w_scale)
            acc_scale = self.in_scale * self.w_scale
            bq = FakeQuantBias.apply(b_f, acc_scale)
            y = F.conv2d(x, wq, bq, stride=self.conv.stride, padding=1)
            y = FakeQuantActReLUSTE.apply(y, self.act_scale)
        if self.pool:
            y = F.max_pool2d(y, kernel_size=2, stride=2)
        return y


class QATLinear(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.fc = nn.Linear(in_ch, out_ch, bias=True)
        self.qat_enabled = False
        self.register_buffer("in_scale", torch.tensor(1.0 / 32.0))
        self.register_buffer("w_scale", torch.tensor(1.0 / 64.0))

    def calibrate_scale(self, cur_in_scale):
        with torch.no_grad():
            self.in_scale.fill_(float(cur_in_scale))
            w_max = float(self.fc.weight.abs().max().item())
            w_exp = math.ceil(math.log2(max(w_max / 127.0, 1e-6)))
            self.w_scale.fill_(2.0 ** w_exp)

    def forward(self, x):
        if not self.qat_enabled:
            return self.fc(x)
        wq = FakeQuantWeight.apply(self.fc.weight, self.w_scale)
        acc_scale = self.in_scale * self.w_scale
        bq = FakeQuantBias.apply(self.fc.bias, acc_scale)
        return F.linear(x, wq, bq)


class EarlyExitCNN(nn.Module):
    """
    Locked 6-layer Hardware-Friendly INT8 Early-Exit CNN (Unified 8x8x32 CAM):
      Conv1: 32x32x3  -> 16x16x32 (3x3, s=1, 2x2 MaxPool)
      Conv2: 16x16x32 ->  8x8x32  (3x3, s=1, 2x2 MaxPool)
      Conv3:  8x8x32  ->  8x8x32  (3x3, s=1) -> EE Head (GAP >> 6 -> FC 32->4)
      Conv4:  8x8x32  ->  8x8x64  (3x3, s=1)
      Conv5:  8x8x64  ->  8x8x64  (3x3, s=1)
      Conv6:  8x8x64  ->  8x8x32  (3x3, s=1) -> Deep Head (GAP >> 6 -> FC 32->4)
    Total conv weights: 93,024 B (90.8 KB, 2,907 x 256-bit words), 256 x 32-bit biases.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = QATConvBlock(3, 32, stride=1, pool=True)
        self.conv2 = QATConvBlock(32, 32, stride=1, pool=True)
        self.conv3 = QATConvBlock(32, 32, stride=1, pool=False)
        self.drop_ee = nn.Dropout(0.15)
        self.fc_ee = QATLinear(32, 4)

        self.conv4 = QATConvBlock(32, 64, stride=1, pool=False)
        self.conv5 = QATConvBlock(64, 64, stride=1, pool=False)
        self.conv6 = QATConvBlock(64, 32, stride=1, pool=False)
        self.drop_deep = nn.Dropout(0.25)
        self.fc_deep = QATLinear(32, 4)
        self.qat_enabled = False

    def enable_qat(self, enabled=True):
        self.qat_enabled = enabled
        for m in [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5, self.conv6, self.fc_ee, self.fc_deep]:
            m.qat_enabled = enabled

    def forward(self, x):
        f1 = self.conv1(x)
        f2 = self.conv2(f1)
        fm_ee = self.conv3(f2)
        if self.qat_enabled:
            gap_ee = FakeQuantGAPFloor.apply(fm_ee, self.conv3.act_scale)
        else:
            gap_ee = fm_ee.mean(dim=(2, 3))
        logits_ee = self.fc_ee(self.drop_ee(gap_ee))

        f4 = self.conv4(fm_ee)
        f5 = self.conv5(f4)
        fm_deep = self.conv6(f5)
        if self.qat_enabled:
            gap_deep = FakeQuantGAPFloor.apply(fm_deep, self.conv6.act_scale)
        else:
            gap_deep = fm_deep.mean(dim=(2, 3))
        logits_deep = self.fc_deep(self.drop_deep(gap_deep))
        return logits_ee, logits_deep, fm_ee, fm_deep


def _extract_stl10_wds_cache(data_dir: Path) -> Path:
    """
    Build a local .npz cache from the official public STL-10 train/test WebDataset tars
    (mirrored verbatim from Stanford STL-10 via clip-benchmark/wds_stl10) or torchvision STL10.
    Strictly preserves official train (2,000 imgs = 500/class) and test (3,200 imgs = 800/class) splits.
    """
    cache_path = data_dir / "stl10_4class_official.npz"
    if cache_path.exists():
        return cache_path

    wds_dir = data_dir / "stl10_wds"
    id_map = {cid: i for i, cid in enumerate(STL10_CLASS_IDS)}

    def read_tars(tar_paths):
        imgs_list = []
        labels_list = []
        for tp in tar_paths:
            with tarfile.open(tp, "r") as tf:
                by_key = {}
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    stem, ext = os.path.splitext(member.name)
                    by_key.setdefault(stem, {})[ext] = member
                for stem in sorted(by_key.keys()):
                    pair = by_key[stem]
                    if ".cls" not in pair:
                        continue
                    cls_id = int(tf.extractfile(pair[".cls"]).read().decode("utf-8").strip())
                    if cls_id not in id_map:
                        continue
                    img_ext = next(e for e in pair.keys() if e != ".cls")
                    raw = tf.extractfile(pair[img_ext]).read()
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                    if im.size != (96, 96):
                        im = im.resize((96, 96), Image.Resampling.BILINEAR)
                    imgs_list.append(np.asarray(im, dtype=np.uint8))
                    labels_list.append(id_map[cls_id])
        return np.stack(imgs_list, axis=0), np.array(labels_list, dtype=np.int64)

    if (wds_dir / "train_0.tar").exists() and (wds_dir / "test_0.tar").exists() and (wds_dir / "test_1.tar").exists():
        print("Extracting official STL-10 4-class splits from stl10_wds...")
        tr_x, tr_y = read_tars([wds_dir / "train_0.tar"])
        te_x, te_y = read_tars([wds_dir / "test_0.tar", wds_dir / "test_1.tar"])
    else:
        print("Loading official STL-10 4-class splits via torchvision.datasets.STL10...")
        ds_tr = torchvision.datasets.STL10(root=str(data_dir), split="train", download=True)
        ds_te = torchvision.datasets.STL10(root=str(data_dir), split="test", download=True)

        def filter_tv(ds):
            xs, ys = [], []
            for img, lbl in zip(ds.data, ds.labels):
                lbl = int(lbl)
                if lbl in id_map:
                    # torchvision STL10 stores (N, C, H, W) uint8 -> transpose to (H, W, C)
                    xs.append(np.transpose(img, (1, 2, 0)).copy())
                    ys.append(id_map[lbl])
            return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

        tr_x, tr_y = filter_tv(ds_tr)
        te_x, te_y = filter_tv(ds_te)

    # Sanity-check exact official STL-10 4-class counts (500/class train, 800/class test)
    assert len(tr_y) == 2000 and all((tr_y == c).sum() == 500 for c in range(4)), f"Unexpected STL-10 train counts: {np.bincount(tr_y)}"
    assert len(te_y) == 3200 and all((te_y == c).sum() == 800 for c in range(4)), f"Unexpected STL-10 test counts: {np.bincount(te_y)}"

    # Pre-downscale official STL-10 test set cleanly to 32x32 bilinear (matching dashboard preprocessing)
    te_x32 = np.stack([
        np.asarray(Image.fromarray(im).resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        for im in te_x
    ], axis=0)

    np.savez_compressed(cache_path, train_x=tr_x, train_y=tr_y, test_x32=te_x32, test_y=te_y)
    print(f"Cached official STL-10 4-class splits to {cache_path}: train={tr_x.shape}, test={te_x32.shape}")
    return cache_path


def gpu_quantize_input(x_01):
    """Match hardware input quantization: float [0, 1] -> INT8 [-128..127] / 128."""
    x_i8 = torch.clamp(torch.round(x_01 * 255.0) - 128.0, -128.0, 127.0)
    return x_i8 / 128.0


def gpu_augment_batch(x_01, is_stl=False, strong=True):
    """
    Fast 100% vectorized GPU batch augmentation on (B, 3, H, W) float32 in [0, 1].
    Outputs hardware-quantized (B, 3, 32, 32) float32 in [-128/128, 127/128].
    """
    B, C, H, W = x_01.shape
    device = x_01.device

    # 1. Random Horizontal Flip (p=0.5)
    flip_mask = torch.rand(B, 1, 1, 1, device=device) < 0.5
    x = torch.where(flip_mask, x_01.flip(-1), x_01)

    # 2. Geometric transform -> 32x32 via batched affine grid_sample
    if is_stl:
        # STL-10 is 96x96 real photos: random crop scale + slight rotation + translation -> 32x32
        scale_lo = 0.72 if strong else 0.82
        scale = torch.empty(B, device=device).uniform_(scale_lo, 1.0)
        max_shift = (1.0 - scale) * 0.85
        tx = (torch.rand(B, device=device) * 2.0 - 1.0) * max_shift
        ty = (torch.rand(B, device=device) * 2.0 - 1.0) * max_shift
        max_deg = 12.0 if strong else 6.0
        angle = (torch.rand(B, device=device) * 2.0 - 1.0) * (max_deg * math.pi / 180.0)
        ca = torch.cos(angle) * scale
        sa = torch.sin(angle) * scale
        theta = torch.zeros(B, 2, 3, device=device)
        theta[:, 0, 0] = ca
        theta[:, 0, 1] = -sa
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sa
        theta[:, 1, 1] = ca
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, size=(B, C, 32, 32), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    else:
        # CIFAR-4 is 32x32: pixel-sharp reflect-pad random crop (zero bilinear blur!)
        pad = 4 if strong else 3
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        oy = torch.randint(0, 2 * pad + 1, (B,), device=device)
        ox = torch.randint(0, 2 * pad + 1, (B,), device=device)
        ys = torch.arange(32, device=device).view(1, 32, 1) + oy.view(B, 1, 1)
        xs = torch.arange(32, device=device).view(1, 1, 32) + ox.view(B, 1, 1)
        b_idx = torch.arange(B, device=device).view(B, 1, 1)
        x = x_pad[b_idx, :, ys, xs].permute(0, 3, 1, 2).contiguous()

    # 3. Color Jitter (brightness, contrast, saturation)
    b_jit = 0.22 if strong else 0.12
    c_jit = 0.22 if strong else 0.12
    s_jit = 0.20 if strong else 0.10
    bf = torch.empty(B, 1, 1, 1, device=device).uniform_(1.0 - b_jit, 1.0 + b_jit)
    x = x * bf
    cf = torch.empty(B, 1, 1, 1, device=device).uniform_(1.0 - c_jit, 1.0 + c_jit)
    mean_img = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean_img) * cf + mean_img
    sf = torch.empty(B, 1, 1, 1, device=device).uniform_(1.0 - s_jit, 1.0 + s_jit)
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = (x - gray) * sf + gray
    x = torch.clamp(x, 0.0, 1.0)

    # 4. Hardware INT8 input quantization
    x = gpu_quantize_input(x)

    # 5. Random Cutout / Erasing (p=0.25, strong only)
    if strong:
        erase_mask = torch.rand(B, device=device) < 0.25
        if erase_mask.any():
            eh = torch.randint(4, 11, (B,), device=device)
            ew = torch.randint(4, 11, (B,), device=device)
            ey = torch.randint(0, 24, (B,), device=device)
            ex = torch.randint(0, 24, (B,), device=device)
            yy = torch.arange(32, device=device).view(1, 32, 1)
            xx = torch.arange(32, device=device).view(1, 1, 32)
            box = (yy >= ey.view(B, 1, 1)) & (yy < (ey + eh).view(B, 1, 1)) & \
                  (xx >= ex.view(B, 1, 1)) & (xx < (ex + ew).view(B, 1, 1)) & \
                  erase_mask.view(B, 1, 1)
            x = x.masked_fill(box.unsqueeze(1), 0.0)

    return x


def load_public_datasets(data_dir: Path):
    """
    Load strictly public datasets preserving official train/test splits:
      - CIFAR-10 4-class: 20,000 train (19,000 train + 1,000 val) / 4,000 official test
      - STL-10 4-class:    2,000 train ( 1,800 train +   200 val) / 3,200 official test
    Validation split is carved ONLY from official training data so official test sets remain 100% untouched.
    """
    raw_c_tr = torchvision.datasets.CIFAR10(root=str(data_dir), train=True, download=True)
    raw_c_te = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=True)
    c_map = {cid: i for i, cid in enumerate(CIFAR_CLASS_IDS)}

    c_tr_idx = [i for i, y in enumerate(raw_c_tr.targets) if y in c_map]
    c_te_idx = [i for i, y in enumerate(raw_c_te.targets) if y in c_map]
    c_tr_x = raw_c_tr.data[c_tr_idx]  # (20000, 32, 32, 3) uint8
    c_tr_y = np.array([c_map[raw_c_tr.targets[i]] for i in c_tr_idx], dtype=np.int64)
    c_te_x = raw_c_te.data[c_te_idx]  # (4000, 32, 32, 3) uint8
    c_te_y = np.array([c_map[raw_c_te.targets[i]] for i in c_te_idx], dtype=np.int64)
    assert len(c_tr_y) == 20000 and len(c_te_y) == 4000

    stl_npz = np.load(_extract_stl10_wds_cache(data_dir))
    s_tr_x = stl_npz["train_x"]     # (2000, 96, 96, 3) uint8
    s_tr_y = stl_npz["train_y"]     # (2000,)
    s_te_x32 = stl_npz["test_x32"]  # (3200, 32, 32, 3) uint8
    s_te_y = stl_npz["test_y"]      # (3200,)

    # Stratified train/val split carved ONLY from official train splits (seed=SEED)
    rng = np.random.default_rng(SEED)
    def stratified_split(x, y, val_per_class):
        tr_ids, va_ids = [], []
        for c in range(4):
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            va_ids.extend(idx[:val_per_class].tolist())
            tr_ids.extend(idx[val_per_class:].tolist())
        return x[tr_ids], y[tr_ids], x[va_ids], y[va_ids]

    c_tr_x_s, c_tr_y_s, c_va_x, c_va_y = stratified_split(c_tr_x, c_tr_y, val_per_class=250)  # 19,000 train / 1,000 val
    s_tr_x_s, s_tr_y_s, s_va_x, s_va_y = stratified_split(s_tr_x, s_tr_y, val_per_class=50)   #  1,800 train /   200 val
    s_va_x32 = np.stack([
        np.asarray(Image.fromarray(im).resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        for im in s_va_x
    ], axis=0)

    # Clean calibration arrays (train-only, zero test leakage)
    s_tr_x32_cal = np.stack([
        np.asarray(Image.fromarray(im).resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        for im in s_tr_x_s[:600]
    ], axis=0)
    cal_x = np.concatenate([c_tr_x_s[:2400], s_tr_x32_cal], axis=0)

    return (
        (c_tr_x_s, c_tr_y_s),
        (s_tr_x_s, s_tr_y_s),
        cal_x,
        (c_va_x, c_va_y),
        (s_va_x32, s_va_y),
        (c_te_x, c_te_y),
        (s_te_x32, s_te_y),
    )


def extract_integer_params(model):
    layers = {}
    in_scale = 1.0 / 128.0

    def pack_conv(block, cur_in_scale):
        with torch.no_grad():
            w_f, b_f = block.fold_bn()
            w_s = float(block.w_scale.item())
            a_s = float(block.act_scale.item())
            w_q = torch.clamp(torch.round(w_f / w_s), -127, 127).to(torch.int8).cpu().numpy()
            acc_scale = cur_in_scale * w_s
            b_q = torch.round(b_f / acc_scale).to(torch.int32).cpu().numpy()
            shift = int(round(math.log2(a_s / acc_scale)))
            assert 0 <= shift <= 20, f"Invalid shift={shift} (cur_in={cur_in_scale}, w_s={w_s}, a_s={a_s})"
            return {"w": w_q, "b": b_q, "shift": shift, "in_scale": cur_in_scale, "w_scale": w_s, "out_scale": a_s}

    def pack_fc(fc_mod, cur_in_scale, fc_shift):
        with torch.no_grad():
            w_s = float(fc_mod.w_scale.item())
            w_q = torch.clamp(torch.round(fc_mod.fc.weight / w_s), -127, 127).to(torch.int8).cpu().numpy()
            acc_scale = cur_in_scale * w_s
            b_q = torch.round(fc_mod.fc.bias / acc_scale).to(torch.int32).cpu().numpy()
            return {"w": w_q, "b": b_q, "shift": int(fc_shift), "in_scale": cur_in_scale, "w_scale": w_s}

    layers["conv1"] = pack_conv(model.conv1, in_scale)
    layers["conv2"] = pack_conv(model.conv2, layers["conv1"]["out_scale"])
    layers["conv3"] = pack_conv(model.conv3, layers["conv2"]["out_scale"])
    layers["fc_ee"] = pack_fc(model.fc_ee, layers["conv3"]["out_scale"], FC_SHIFT)

    layers["conv4"] = pack_conv(model.conv4, layers["conv3"]["out_scale"])
    layers["conv5"] = pack_conv(model.conv5, layers["conv4"]["out_scale"])
    layers["conv6"] = pack_conv(model.conv6, layers["conv5"]["out_scale"])
    layers["fc_deep"] = pack_fc(model.fc_deep, layers["conv6"]["out_scale"], FC_SHIFT)
    return layers


def conv2d_int_hw(x, w, b, shift, stride=1, pool=False):
    """Pure integer NumPy reference matching Verilog RTL bit-for-bit."""
    c_in, h_in, w_in = x.shape
    c_out = w.shape[0]
    h_out = h_in // stride
    w_out = w_in // stride

    x_pad = np.pad(x.astype(np.int64), ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0)
    out = np.zeros((c_out, h_out, w_out), dtype=np.int8)
    w64 = w.astype(np.int64)
    b64 = b.astype(np.int64)

    for oy in range(h_out):
        iy = oy * stride
        for ox in range(w_out):
            ix = ox * stride
            patch = x_pad[:, iy:iy + 3, ix:ix + 3]
            acc = np.tensordot(w64, patch, axes=([1, 2, 3], [0, 1, 2])) + b64
            acc = np.maximum(acc, 0)
            rq = round_shift_right_np(acc, shift)
            out[:, oy, ox] = np.clip(rq, 0, 127).astype(np.int8)

    if pool:
        ph, pw = h_out // 2, w_out // 2
        pooled = np.zeros((c_out, ph, pw), dtype=np.int8)
        for py in range(ph):
            for px in range(pw):
                window = out[:, 2 * py:2 * py + 2, 2 * px:2 * px + 2]
                pooled[:, py, px] = window.max(axis=(1, 2))
        return pooled
    return out


def gap_fc_int_hw(fm, w, b, shift):
    """Bit-exact GAP (sum >> 6) + INT8 FC -> INT16 logits."""
    gap = fm.astype(np.int64).sum(axis=(1, 2)) >> 6
    acc = (w.astype(np.int64) @ gap) + b.astype(np.int64)
    logits = np.clip(round_shift_right_np(acc, shift), -32768, 32767).astype(np.int16)
    return gap.astype(np.int8), logits


def top2_margin(logits):
    vals = [int(v) for v in logits]
    top1_v = vals[0]
    top1_i = 0
    top2_v = -32768
    for i in range(1, 4):
        if vals[i] > top1_v:
            top2_v = top1_v
            top1_v = vals[i]
            top1_i = i
        elif vals[i] > top2_v:
            top2_v = vals[i]
    return top1_i, top1_v - top2_v


def infer_int_hw_both(img_int8, params):
    """Pure integer NumPy inference returning BOTH EE and Deep paths bit-for-bit."""
    f1 = conv2d_int_hw(img_int8, params["conv1"]["w"], params["conv1"]["b"], params["conv1"]["shift"], stride=1, pool=True)
    f2 = conv2d_int_hw(f1, params["conv2"]["w"], params["conv2"]["b"], params["conv2"]["shift"], stride=1, pool=True)
    fm_ee = conv2d_int_hw(f2, params["conv3"]["w"], params["conv3"]["b"], params["conv3"]["shift"], stride=1, pool=False)
    _, logits_ee = gap_fc_int_hw(fm_ee, params["fc_ee"]["w"], params["fc_ee"]["b"], params["fc_ee"]["shift"])
    pred_ee, margin_ee = top2_margin(logits_ee)

    f4 = conv2d_int_hw(fm_ee, params["conv4"]["w"], params["conv4"]["b"], params["conv4"]["shift"], stride=1, pool=False)
    f5 = conv2d_int_hw(f4, params["conv5"]["w"], params["conv5"]["b"], params["conv5"]["shift"], stride=1, pool=False)
    fm_deep = conv2d_int_hw(f5, params["conv6"]["w"], params["conv6"]["b"], params["conv6"]["shift"], stride=1, pool=False)
    _, logits_deep = gap_fc_int_hw(fm_deep, params["fc_deep"]["w"], params["fc_deep"]["b"], params["fc_deep"]["shift"])
    pred_deep, margin_deep = top2_margin(logits_deep)

    return {
        "pred_ee": pred_ee,
        "margin_ee": margin_ee,
        "logits_ee": logits_ee,
        "fm_ee": fm_ee,
        "pred_deep": pred_deep,
        "margin_deep": margin_deep,
        "logits_deep": logits_deep,
        "fm_deep": fm_deep,
    }


def eval_int_batched_exact(images_hwc_u8, labels, params, device, batch_size=256):
    """
    Fast batched 100% bit-exact integer evaluation using float64 exact integer arithmetic
    (max conv accumulator < 2^24 << 2^53 float64 exact integer mantissa) on GPU/CPU.
    """
    def run_conv_exact(x_i64, name, pool=False):
        w = torch.from_numpy(params[name]["w"].astype(np.float64)).to(device)
        b = torch.from_numpy(params[name]["b"].astype(np.float64)).to(device)
        shift = params[name]["shift"]
        y = F.conv2d(x_i64.to(torch.float64), w, b, stride=1, padding=1)
        y_i64 = torch.round(y).to(torch.int64)
        y_i64 = torch.clamp(y_i64, min=0)
        if shift > 0:
            y_i64 = (y_i64 + (1 << (shift - 1))) >> shift
        y_i64 = torch.clamp(y_i64, 0, 127)
        if pool:
            y_i64 = F.max_pool2d(y_i64.to(torch.float64), 2, 2).to(torch.int64)
        return y_i64

    def run_gap_fc_exact(fm_i64, name):
        gap = fm_i64.sum(dim=(2, 3)) >> 6  # exact floor divide by 64
        w = torch.from_numpy(params[name]["w"].astype(np.float64)).to(device)
        b = torch.from_numpy(params[name]["b"].astype(np.int64)).to(device)
        shift = params[name]["shift"]
        acc = torch.round(gap.to(torch.float64) @ w.t()).to(torch.int64) + b.unsqueeze(0)
        if shift > 0:
            acc = (acc + (1 << (shift - 1))) >> shift
        logits = torch.clamp(acc, -32768, 32767).to(torch.int16)
        return logits.cpu().numpy()

    all_ee_logits = []
    all_dp_logits = []
    n = len(labels)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_u8 = images_hwc_u8[start:start + batch_size]
            # (B, H, W, C) uint8 -> (B, C, H, W) int8 [-128..127]
            x_i8 = (batch_u8.astype(np.int32) - 128).transpose(0, 3, 1, 2)
            x_t = torch.from_numpy(x_i8.astype(np.int64)).to(device)

            f1 = run_conv_exact(x_t, "conv1", pool=True)
            f2 = run_conv_exact(f1, "conv2", pool=True)
            fm_ee = run_conv_exact(f2, "conv3", pool=False)
            l_ee = run_gap_fc_exact(fm_ee, "fc_ee")

            f4 = run_conv_exact(fm_ee, "conv4", pool=False)
            f5 = run_conv_exact(f4, "conv5", pool=False)
            fm_dp = run_conv_exact(f5, "conv6", pool=False)
            l_dp = run_gap_fc_exact(fm_dp, "fc_deep")

            all_ee_logits.append(l_ee)
            all_dp_logits.append(l_dp)

    ee_logits = np.concatenate(all_ee_logits, axis=0)  # (N, 4) int16
    dp_logits = np.concatenate(all_dp_logits, axis=0)  # (N, 4) int16

    ee_preds = np.zeros(n, dtype=np.int64)
    ee_margins = np.zeros(n, dtype=np.int64)
    dp_preds = np.zeros(n, dtype=np.int64)
    dp_margins = np.zeros(n, dtype=np.int64)
    for i in range(n):
        ee_preds[i], ee_margins[i] = top2_margin(ee_logits[i])
        dp_preds[i], dp_margins[i] = top2_margin(dp_logits[i])

    return {
        "labels": labels,
        "ee_logits": ee_logits,
        "dp_logits": dp_logits,
        "ee_preds": ee_preds,
        "ee_margins": ee_margins,
        "dp_preds": dp_preds,
        "dp_margins": dp_margins,
    }


def summarize_eval(ev, thr):
    y = ev["labels"]
    n = len(y)
    ee_acc = float((ev["ee_preds"] == y).mean() * 100.0)
    dp_acc = float((ev["dp_preds"] == y).mean() * 100.0)
    take_ee = ev["ee_margins"] >= thr
    comb_pred = np.where(take_ee, ev["ee_preds"], ev["dp_preds"])
    comb_acc = float((comb_pred == y).mean() * 100.0)
    exit_rate = float(take_ee.mean() * 100.0)
    ee_taken_acc = float((ev["ee_preds"][take_ee] == y[take_ee]).mean() * 100.0) if take_ee.any() else 0.0
    per_class_comb = [round(float((comb_pred[y == c] == c).mean() * 100.0), 2) for c in range(4)]
    per_class_deep = [round(float((ev["dp_preds"][y == c] == c).mean() * 100.0), 2) for c in range(4)]
    return {
        "num_images": int(n),
        "int8_ee_only_acc_pct": round(ee_acc, 2),
        "int8_deep_only_acc_pct": round(dp_acc, 2),
        "int8_combined_acc_pct": round(comb_acc, 2),
        "ee_exit_rate_pct": round(exit_rate, 2),
        "ee_taken_acc_pct": round(ee_taken_acc, 2),
        "per_class_combined_acc_pct": per_class_comb,
        "per_class_deep_acc_pct": per_class_deep,
    }


def write_hex_bytes(path, arr_uint8):
    with open(path, "w") as f:
        for v in arr_uint8.reshape(-1):
            f.write(f"{int(v) & 0xFF:02x}\n")


def write_hex_words32(path, arr_int32):
    with open(path, "w") as f:
        for v in arr_int32.reshape(-1):
            f.write(f"{int(v) & 0xFFFFFFFF:08x}\n")


def pack_weights_for_rtl_32lane(params, out_dir: Path):
    """
    Pack weights into a flat 32-lane-wide ROM (32 bytes = 256 bits per word)
    so 32 parallel MAC lanes (16 Dual-INT8 DSP48E1 slices) compute 32 output channels/cycle.
    Order per layer (conv1..conv6):
      for tile in range(C_out // 32):
        for ky in range(3):
          for kx in range(3):
            for ic in range(C_in):
              word[lane] = w[tile*32 + lane, ic, ky, kx]   (lane 31 MSB .. lane 0 LSB)
    """
    w_words = []
    b_words = []
    meta = {}

    for name in ["conv1", "conv2", "conv3", "conv4", "conv5", "conv6"]:
        w = params[name]["w"]
        b = params[name]["b"]
        c_out, c_in, _, _ = w.shape
        assert c_out % 32 == 0, f"{name}: c_out={c_out} not a multiple of 32"
        meta[name] = {
            "w_base": len(w_words),
            "b_base": len(b_words),
            "c_in": int(c_in),
            "c_out": int(c_out),
            "shift": int(params[name]["shift"]),
            "w_words": int((c_out // 32) * 9 * c_in),
            "weight_bytes": int(c_out * c_in * 9),
        }
        for tile in range(c_out // 32):
            for ky in range(3):
                for kx in range(3):
                    for ic in range(c_in):
                        lanes = [int(w[tile * 32 + lane, ic, ky, kx]) & 0xFF for lane in range(32)]
                        w_words.append(lanes)
        for oc in range(c_out):
            b_words.append(int(b[oc]))

    assert len(w_words) == 2907, f"Expected 2907 weight words, got {len(w_words)}"
    assert len(b_words) == 256, f"Expected 256 bias words, got {len(b_words)}"

    with open(out_dir / "conv_weights.hex", "w") as f:
        for lanes in w_words:
            hex_str = "".join(f"{lanes[31 - i]:02x}" for i in range(32))
            f.write(hex_str + "\n")

    write_hex_words32(out_dir / "conv_biases.hex", np.array(b_words, dtype=np.int32))

    # FC weights: 4x32 int8 row-major [cls*32 + ch] -> 128 lines x 8-bit hex
    for name in ["fc_ee", "fc_deep"]:
        w = params[name]["w"]  # (4, 32)
        b = params[name]["b"]  # (4,)
        assert w.shape == (4, 32) and b.shape == (4,)
        write_hex_bytes(out_dir / f"{name}_weights.hex", w.astype(np.int8))
        write_hex_words32(out_dir / f"{name}_biases.hex", b.astype(np.int32))
        meta[name] = {"shift": int(params[name]["shift"]), "in_ch": 32, "out_ch": 4}

    meta["mac_lanes"] = 32
    meta["fm_channels"] = 32
    meta["fc_shift"] = int(FC_SHIFT)
    meta["total_w_words_256b"] = len(w_words)
    meta["total_conv_weight_bytes"] = len(w_words) * 32
    meta["total_fc_weight_bytes"] = 2 * 4 * 32
    meta["total_weight_bytes"] = len(w_words) * 32 + 2 * 4 * 32
    meta["total_b_words_32b"] = len(b_words)
    return meta


def kd_loss(student_logits, teacher_logits, temp=2.5):
    p_s = F.log_softmax(student_logits / temp, dim=1)
    p_t = F.softmax(teacher_logits.detach() / temp, dim=1)
    return F.kl_div(p_s, p_t, reduction="batchmean") * (temp * temp)


def evaluate_fp_or_qat(model, x_u8, y_np, device, batch_size=256):
    model.eval()
    c_ee = c_dp = n = 0
    with torch.no_grad():
        for start in range(0, len(y_np), batch_size):
            b_u8 = x_u8[start:start + batch_size]
            b_y = torch.from_numpy(y_np[start:start + batch_size]).to(device)
            b_x = torch.from_numpy(((b_u8.astype(np.float32) - 128.0) / 128.0).transpose(0, 3, 1, 2)).to(device)
            l_ee, l_dp, _, _ = model(b_x)
            c_ee += (l_ee.argmax(1) == b_y).sum().item()
            c_dp += (l_dp.argmax(1) == b_y).sum().item()
            n += b_y.size(0)
    return 100.0 * c_ee / n, 100.0 * c_dp / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-fp32", action="store_true", help="Load saved Stage-1 FP32 checkpoint and run Stage 2-6 QAT + export")
    args = parser.parse_args()

    t_start = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "python" / "data"
    export_dir = root / "sim" / "hex"
    export_dir.mkdir(parents=True, exist_ok=True)

    train_cifar, train_stl, cal_x, val_cifar, val_stl, test_cifar, test_stl = load_public_datasets(data_dir)
    print(f"Datasets loaded (strictly public, zero test leakage):", flush=True)
    print(f"  Train: CIFAR-4={len(train_cifar[1])}, STL-10={len(train_stl[1])} (official train splits only)", flush=True)
    print(f"  Val (carved from train): CIFAR-4={len(val_cifar[1])}, STL-10={len(val_stl[1])}", flush=True)
    print(f"  Official Test (untouched): CIFAR-4={len(test_cifar[1])}, STL-10={len(test_stl[1])}", flush=True)

    # Keep uint8 training tensors resident on GPU (~110 MB VRAM total) for 60x faster GPU-vectorized augmentation
    c_tr_x_gpu = torch.from_numpy(train_cifar[0].transpose(0, 3, 1, 2).copy()).to(device)  # uint8 (19000, 3, 32, 32)
    c_tr_y_gpu = torch.from_numpy(train_cifar[1].copy()).to(device)
    s_tr_x_gpu = torch.from_numpy(train_stl[0].transpose(0, 3, 1, 2).copy()).to(device)    # uint8 (1800, 3, 96, 96)
    s_tr_y_gpu = torch.from_numpy(train_stl[1].copy()).to(device)
    cal_x_gpu = torch.from_numpy(((cal_x.astype(np.float32) - 128.0) / 128.0).transpose(0, 3, 1, 2).copy()).to(device)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model = EarlyExitCNN().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: 6-layer EarlyExitCNN (8x8x32 unified CAM), total FP params = {total_params:,}", flush=True)

    n_c = len(c_tr_y_gpu)
    n_s = len(s_tr_y_gpu)
    bs_c = 192
    bs_s = 64
    steps_per_epoch = n_c // bs_c  # 98 steps/epoch (25,088 mixed images/epoch, 25% STL-10 real photos)

    def iter_gpu_batches(strong=True):
        c_perm = torch.randperm(n_c, device=device)
        s_perm = torch.randint(0, n_s, (steps_per_epoch * bs_s,), device=device)
        for step in range(steps_per_epoch):
            ci = c_perm[step * bs_c:(step + 1) * bs_c]
            si = s_perm[step * bs_s:(step + 1) * bs_s]
            xc = gpu_augment_batch(c_tr_x_gpu[ci].float().div_(255.0), is_stl=False, strong=strong)
            xs = gpu_augment_batch(s_tr_x_gpu[si].float().div_(255.0), is_stl=True, strong=strong)
            x = torch.cat([xc, xs], dim=0)
            y = torch.cat([c_tr_y_gpu[ci], s_tr_y_gpu[si]], dim=0)
            yield x, y

    fp_ckpt = root / "python" / "early_exit_cnn_fp32.pt"
    if args.resume_fp32 and fp_ckpt.exists():
        print(f"\n[Stage 1] Resuming from saved FP32 checkpoint {fp_ckpt}...", flush=True)
        model.load_state_dict(torch.load(fp_ckpt, map_location=device, weights_only=True))
    else:
        # ---------------- Stage 1: FP32 Training (SGD+Nesterov + Cosine + AMP on CUDA) ----------------
        fp_epochs = 120
        optimizer = torch.optim.SGD(model.parameters(), lr=0.06, momentum=0.9, nesterov=True, weight_decay=5e-4)
        warmup_epochs = 5
        def lr_lambda(ep):
            if ep < warmup_epochs:
                return float(ep + 1) / float(warmup_epochs)
            progress = float(ep - warmup_epochs) / float(max(1, fp_epochs - warmup_epochs))
            return 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_fp_score = -1.0
        best_fp_state = None
        print(f"\n[Stage 1] Training FP32 Early-Exit CNN ({fp_epochs} epochs on {device}, bs={bs_c+bs_s}, SGD+Nesterov, amp={use_amp})...", flush=True)
        for epoch in range(fp_epochs):
            model.train()
            for x, y in iter_gpu_batches(strong=True):
                optimizer.zero_grad(set_to_none=True)

                # Mild Mixup (p=0.25) during first 100 epochs for cross-domain generalization
                use_mixup = (epoch < fp_epochs - 20) and (random.random() < 0.25)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    if use_mixup:
                        lam = float(np.random.beta(0.25, 0.25))
                        perm = torch.randperm(x.size(0), device=device)
                        x_in = lam * x + (1.0 - lam) * x[perm]
                        l_ee, l_dp, _, _ = model(x_in)
                        ce_dp = lam * F.cross_entropy(l_dp, y, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(l_dp, y[perm], label_smoothing=0.05)
                        ce_ee = lam * F.cross_entropy(l_ee, y, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(l_ee, y[perm], label_smoothing=0.05)
                        loss = ce_dp + 0.55 * ce_ee + 0.35 * kd_loss(l_ee, l_dp, temp=2.5)
                    else:
                        l_ee, l_dp, _, _ = model(x)
                        ce_dp = F.cross_entropy(l_dp, y, label_smoothing=0.05)
                        ce_ee = F.cross_entropy(l_ee, y, label_smoothing=0.05)
                        loss = ce_dp + 0.55 * ce_ee + 0.35 * kd_loss(l_ee, l_dp, temp=2.5)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            if (epoch + 1) in [1, 5] or (epoch + 1) % 10 == 0 or epoch >= fp_epochs - 15:
                c_ee, c_dp = evaluate_fp_or_qat(model, val_cifar[0], val_cifar[1], device)
                s_ee, s_dp = evaluate_fp_or_qat(model, val_stl[0], val_stl[1], device)
                val_score = 0.35 * c_dp + 0.35 * s_dp + 0.15 * c_ee + 0.15 * s_ee
                if val_score > best_fp_score:
                    best_fp_score = val_score
                    best_fp_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if (epoch + 1) in [1, 5] or (epoch + 1) % 10 == 0 or (epoch + 1) == fp_epochs:
                    print(
                        f"  FP Epoch {epoch+1:03d}/{fp_epochs} | "
                        f"Val CIFAR4 EE={c_ee:5.2f}% Deep={c_dp:5.2f}% | "
                        f"Val STL10 EE={s_ee:5.2f}% Deep={s_dp:5.2f}% | t={time.time()-t_start:.1f}s",
                        flush=True,
                    )

        model.load_state_dict({k: v.to(device) for k, v in best_fp_state.items()})
        torch.save(model.state_dict(), fp_ckpt)

    # ---------------- Stage 2: Power-of-Two Scale Calibration (Train-only) ----------------
    print("\n[Stage 2] Calibrating power-of-two INT8 quantization scales (train-only calibration set)...", flush=True)
    model.eval()
    acts = {f"conv{i}": [] for i in range(1, 7)}
    with torch.no_grad():
        for start in range(0, len(cal_x_gpu), 256):
            bx = cal_x_gpu[start:start + 256]
            y1 = F.relu(model.conv1.bn(model.conv1.conv(bx)))
            acts["conv1"].append(y1.cpu())
            f1 = F.max_pool2d(y1, 2, 2)

            y2 = F.relu(model.conv2.bn(model.conv2.conv(f1)))
            acts["conv2"].append(y2.cpu())
            f2 = F.max_pool2d(y2, 2, 2)

            y3 = F.relu(model.conv3.bn(model.conv3.conv(f2)))
            acts["conv3"].append(y3.cpu())

            y4 = F.relu(model.conv4.bn(model.conv4.conv(y3)))
            acts["conv4"].append(y4.cpu())

            y5 = F.relu(model.conv5.bn(model.conv5.conv(y4)))
            acts["conv5"].append(y5.cpu())

            y6 = F.relu(model.conv6.bn(model.conv6.conv(y5)))
            acts["conv6"].append(y6.cpu())

    s_in = 1.0 / 128.0
    model.conv1.calibrate_power2_scales(s_in, torch.cat(acts["conv1"], dim=0))
    model.conv2.calibrate_power2_scales(float(model.conv1.act_scale.item()), torch.cat(acts["conv2"], dim=0))
    model.conv3.calibrate_power2_scales(float(model.conv2.act_scale.item()), torch.cat(acts["conv3"], dim=0))
    model.fc_ee.calibrate_scale(float(model.conv3.act_scale.item()))

    model.conv4.calibrate_power2_scales(float(model.conv3.act_scale.item()), torch.cat(acts["conv4"], dim=0))
    model.conv5.calibrate_power2_scales(float(model.conv4.act_scale.item()), torch.cat(acts["conv5"], dim=0))
    model.conv6.calibrate_power2_scales(float(model.conv5.act_scale.item()), torch.cat(acts["conv6"], dim=0))
    model.fc_deep.calibrate_scale(float(model.conv6.act_scale.item()))

    del acts

    # ---------------- Stage 3: QAT INT8 Fine-Tuning ----------------
    model.enable_qat(True)
    qat_epochs = 40
    opt_qat = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=1e-4)
    sched_qat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_qat, T_max=qat_epochs, eta_min=5e-6)

    best_qat_score = -1.0
    best_qat_state = None
    print(f"\n[Stage 3] QAT INT8 Fine-Tuning ({qat_epochs} epochs, differentiable BN folding + STE)...", flush=True)
    for epoch in range(qat_epochs):
        model.train()
        # Freeze BN running stats so folded weights remain exact
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

        for x, y in iter_gpu_batches(strong=False):
            opt_qat.zero_grad(set_to_none=True)
            l_ee, l_dp, _, _ = model(x)
            loss = (
                F.cross_entropy(l_dp, y, label_smoothing=0.02)
                + 0.60 * F.cross_entropy(l_ee, y, label_smoothing=0.02)
                + 0.30 * kd_loss(l_ee, l_dp, temp=2.0)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_qat.step()
        sched_qat.step()

        # Check bit-exact INT8 validation accuracy every 4 epochs and final 8 epochs
        if (epoch + 1) % 4 == 0 or epoch >= qat_epochs - 8:
            model.eval()
            cur_params = extract_integer_params(model)
            ev_vc = eval_int_batched_exact(val_cifar[0], val_cifar[1], cur_params, device)
            ev_vs = eval_int_batched_exact(val_stl[0], val_stl[1], cur_params, device)
            vc_ee = float((ev_vc["ee_preds"] == val_cifar[1]).mean() * 100.0)
            vc_dp = float((ev_vc["dp_preds"] == val_cifar[1]).mean() * 100.0)
            vs_ee = float((ev_vs["ee_preds"] == val_stl[1]).mean() * 100.0)
            vs_dp = float((ev_vs["dp_preds"] == val_stl[1]).mean() * 100.0)
            score = 0.35 * vc_dp + 0.35 * vs_dp + 0.15 * vc_ee + 0.15 * vs_ee
            if score > best_qat_score:
                best_qat_score = score
                best_qat_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  QAT Epoch {epoch+1:02d}/{qat_epochs} | "
                f"INT8 Val CIFAR4 EE={vc_ee:5.2f}% Deep={vc_dp:5.2f}% | "
                f"INT8 Val STL10 EE={vs_ee:5.2f}% Deep={vs_dp:5.2f}% | t={time.time()-t_start:.1f}s",
                flush=True,
            )

    model.load_state_dict({k: v.to(device) for k, v in best_qat_state.items()})
    model.eval()
    params = extract_integer_params(model)

    # ---------------- Stage 4: Validation Threshold Selection (Zero Test Leakage) ----------------
    print("\n[Stage 4] Selecting EE_THRESHOLD on held-out train-validation split (zero test leakage)...")
    ev_vc = eval_int_batched_exact(val_cifar[0], val_cifar[1], params, device)
    ev_vs = eval_int_batched_exact(val_stl[0], val_stl[1], params, device)
    val_margins = np.concatenate([ev_vc["ee_margins"], ev_vs["ee_margins"]])

    # Search threshold targeting 40% - 55% exit rate on val with minimal accuracy drop vs deep
    cand_thrs = sorted(set(int(np.percentile(val_margins, p)) for p in range(25, 80, 2)))
    cand_thrs = [t for t in cand_thrs if t >= 1]
    best_thr = cand_thrs[len(cand_thrs) // 2]
    best_obj = -1e9
    for thr in cand_thrs:
        mc = summarize_eval(ev_vc, thr)
        ms = summarize_eval(ev_vs, thr)
        avg_exit = 0.5 * (mc["ee_exit_rate_pct"] + ms["ee_exit_rate_pct"])
        avg_acc = 0.5 * (mc["int8_combined_acc_pct"] + ms["int8_combined_acc_pct"])
        # Target 38-55% exit rate while maximizing combined accuracy
        if 38.0 <= avg_exit <= 56.0:
            obj = avg_acc + 0.02 * avg_exit
            if obj > best_obj:
                best_obj = obj
                best_thr = thr
    ee_threshold = int(best_thr)
    print(f"Selected EE_THRESHOLD = {ee_threshold} (from validation split only)")

    # ---------------- Stage 5: Unbiased Full Test-Set Evaluation ----------------
    print("\n[Stage 5] Evaluating 100% bit-exact INT8 model on FULL untouched official test splits...")
    ev_tc = eval_int_batched_exact(test_cifar[0], test_cifar[1], params, device)
    ev_ts = eval_int_batched_exact(test_stl[0], test_stl[1], params, device)

    # Cross-check batched GPU/float64 integer evaluator against pure-integer NumPy loop on 30 images!
    print("Cross-checking batched evaluator vs pure-integer NumPy RTL reference on 30 test images...")
    for idx in range(15):
        for imgs_arr, ev_arr in [(test_cifar[0], ev_tc), (test_stl[0], ev_ts)]:
            img_i8 = (imgs_arr[idx].astype(np.int32) - 128).transpose(2, 0, 1).astype(np.int8)
            ref = infer_int_hw_both(img_i8, params)
            assert np.array_equal(ref["logits_ee"], ev_arr["ee_logits"][idx]), f"EE logit mismatch at {idx}"
            assert np.array_equal(ref["logits_deep"], ev_arr["dp_logits"][idx]), f"Deep logit mismatch at {idx}"
    print("  Bit-exact cross-check PASSED (30/30 images 100% identical to pure-integer NumPy reference)!")

    m_cifar = summarize_eval(ev_tc, ee_threshold)
    m_stl = summarize_eval(ev_ts, ee_threshold)
    print("\n=== UNBIASED FULL TEST-SET INT8 BIT-EXACT RESULTS ===")
    print(f"CIFAR-4 Full Test ({m_cifar['num_images']} imgs) @ THR={ee_threshold}:")
    print(f"  EE-only:  {m_cifar['int8_ee_only_acc_pct']:.2f}% | Deep-only: {m_cifar['int8_deep_only_acc_pct']:.2f}% | Combined: {m_cifar['int8_combined_acc_pct']:.2f}% | Exit rate: {m_cifar['ee_exit_rate_pct']:.2f}% (EE-taken acc: {m_cifar['ee_taken_acc_pct']:.2f}%)")
    print(f"  Per-class Combined (cat/dog/deer/horse): {m_cifar['per_class_combined_acc_pct']}")
    print(f"STL-10 Full Test ({m_stl['num_images']} real photos, 32x32) @ THR={ee_threshold}:")
    print(f"  EE-only:  {m_stl['int8_ee_only_acc_pct']:.2f}% | Deep-only: {m_stl['int8_deep_only_acc_pct']:.2f}% | Combined: {m_stl['int8_combined_acc_pct']:.2f}% | Exit rate: {m_stl['ee_exit_rate_pct']:.2f}% (EE-taken acc: {m_stl['ee_taken_acc_pct']:.2f}%)")
    print(f"  Per-class Combined (cat/dog/deer/horse): {m_stl['per_class_combined_acc_pct']}")

    # Pareto sweep across full test sets (for dashboard slider & contest report)
    max_m = int(max(np.percentile(ev_tc["ee_margins"], 98), np.percentile(ev_ts["ee_margins"], 98), ee_threshold * 2))
    pareto_thrs = sorted(set([0, 1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 30, 40, 50, 64, 80, 100, 128, 160, 200, ee_threshold, max_m, 9999]))
    pareto_thrs = [t for t in pareto_thrs if t <= max(max_m, 200) or t == 9999]
    pareto = []
    print("\nPareto Sweep (Full CIFAR-4 4,000 + Full STL-10 3,200):")
    for t in pareto_thrs:
        sc = summarize_eval(ev_tc, t)
        ss = summarize_eval(ev_ts, t)
        avg_cyc_c = int(round((sc["ee_exit_rate_pct"] / 100.0) * FAST_CYCLES_RTL + (1.0 - sc["ee_exit_rate_pct"] / 100.0) * DEEP_CYCLES_RTL))
        pareto.append({
            "thr": int(t),
            "exit_rate_pct": sc["ee_exit_rate_pct"],
            "acc_pct": sc["int8_combined_acc_pct"],
            "stl10_exit_rate_pct": ss["ee_exit_rate_pct"],
            "stl10_acc_pct": ss["int8_combined_acc_pct"],
            "avg_cycles": avg_cyc_c,
        })
        print(f"  THR={t:4d} | CIFAR4: exit={sc['ee_exit_rate_pct']:5.1f}% acc={sc['int8_combined_acc_pct']:5.2f}% | STL10: exit={ss['ee_exit_rate_pct']:5.1f}% acc={ss['int8_combined_acc_pct']:5.2f}%")

    # ---------------- Stage 6: Export Hex Weights, Golden Test Images & Dashboard JSON ----------------
    meta = pack_weights_for_rtl_32lane(params, export_dir)
    meta["ee_threshold"] = ee_threshold
    meta["classes"] = CLASSES
    meta["datasets"] = {
        "cifar4_train_used": 19000,
        "cifar4_val_from_train": 1000,
        "cifar4_official_test": 4000,
        "stl10_train_used": 1800,
        "stl10_val_from_train": 200,
        "stl10_official_test": 3200,
    }
    meta["metrics"] = {
        # Primary summary fields (full 4,000-image CIFAR-4 test set)
        "int8_ee_only_acc_pct": m_cifar["int8_ee_only_acc_pct"],
        "int8_deep_only_acc_pct": m_cifar["int8_deep_only_acc_pct"],
        "int8_combined_acc_pct": m_cifar["int8_combined_acc_pct"],
        "ee_exit_rate_pct": m_cifar["ee_exit_rate_pct"],
        "cifar4_full_test": m_cifar,
        "stl10_full_test": m_stl,
    }
    meta["pareto"] = pareto

    # Pick 10 balanced golden test images:
    # 5 from official CIFAR-4 test + 5 from official STL-10 test,
    # 5 Fast Exit (margin >= thr) + 5 Deep Path (margin < thr),
    # covering all 4 classes (cat, dog, deer, horse), accurately classified at default thr.
    def pick_from_pool(imgs_u8, ev, source_name, want_fast, want_deep, preferred_classes_fast, preferred_classes_deep):
        picked = []
        used_idx = set()

        def grab(target_exit, cls_list):
            for c in cls_list:
                found = False
                for idx in range(len(ev["labels"])):
                    if idx in used_idx or ev["labels"][idx] != c:
                        continue
                    is_fast = ev["ee_margins"][idx] >= ee_threshold
                    pred = ev["ee_preds"][idx] if is_fast else ev["dp_preds"][idx]
                    if (is_fast == target_exit) and (pred == c):
                        # Prefer samples where deep is also accurate so live threshold toggle looks sharp
                        if ev["dp_preds"][idx] == c:
                            picked.append((source_name, idx, imgs_u8[idx], int(c)))
                            used_idx.add(idx)
                            found = True
                            break
                if not found:
                    for idx in range(len(ev["labels"])):
                        if idx in used_idx or ev["labels"][idx] != c:
                            continue
                        is_fast = ev["ee_margins"][idx] >= ee_threshold
                        pred = ev["ee_preds"][idx] if is_fast else ev["dp_preds"][idx]
                        if (is_fast == target_exit) and (pred == c):
                            picked.append((source_name, idx, imgs_u8[idx], int(c)))
                            used_idx.add(idx)
                            break

        grab(True, preferred_classes_fast[:want_fast])
        grab(False, preferred_classes_deep[:want_deep])
        return picked

    # CIFAR-4: 3 fast (cat, dog, deer) + 2 deep (horse, cat)
    # STL-10:  2 fast (horse, dog)     + 3 deep (cat, dog, deer) -> wait: balance classes & paths!
    # Total Fast = 5 (cat, dog, deer, horse, dog), Total Deep = 5 (horse, cat, deer, dog, horse) -> every class 2-3x!
    chosen_c = pick_from_pool(test_cifar[0], ev_tc, "cifar4", 3, 2, [0, 1, 2], [3, 0])
    chosen_s = pick_from_pool(test_stl[0], ev_ts, "stl10", 2, 3, [3, 1], [2, 1, 0])
    # Interleave: 5 Fast first (or mixed), let's put 5 Fast (0..4) and 5 Deep (5..9) with both CIFAR-4 & STL-10 in each group!
    chosen_fast = [x for x in chosen_c[:3]] + [x for x in chosen_s[:2]]
    chosen_deep = [x for x in chosen_c[3:]] + [x for x in chosen_s[2:]]
    chosen = chosen_fast + chosen_deep
    assert len(chosen) == 10, f"Expected 10 golden samples, got {len(chosen)}"

    golden_lines = []
    golden_meta_words = []
    dashboard_samples = []

    for s_idx, (src_name, src_idx, rgb_u8_hwc, lbl) in enumerate(chosen):
        img_hwc_i8 = (rgb_u8_hwc.astype(np.int32) - 128).astype(np.int8)
        img_chw_i8 = np.transpose(img_hwc_i8, (2, 0, 1))
        both = infer_int_hw_both(img_chw_i8, params)

        exit_flag = 1 if both["margin_ee"] >= ee_threshold else 0
        pred = both["pred_ee"] if exit_flag == 1 else both["pred_deep"]
        margin = both["margin_ee"] if exit_flag == 1 else both["margin_deep"]
        logits = both["logits_ee"] if exit_flag == 1 else both["logits_deep"]
        fm_chw = both["fm_ee"] if exit_flag == 1 else both["fm_deep"]

        # Export image in (H, W, C) order: 3,072 bytes
        write_hex_bytes(export_dir / f"img_{s_idx}.hex", img_hwc_i8)

        # Export final conv feature map in (H, W, C) order: 8x8x32 = 2,048 bytes
        fm_hwc = np.transpose(fm_chw, (1, 2, 0))
        fm_ee_hwc = np.transpose(both["fm_ee"], (1, 2, 0))
        fm_dp_hwc = np.transpose(both["fm_deep"], (1, 2, 0))
        write_hex_bytes(export_dir / f"golden_fm_{s_idx}.hex", fm_hwc)

        # Compute exact 8x8 CAM for predicted class
        fc_key = "fc_ee" if exit_flag == 1 else "fc_deep"
        fc_w = params[fc_key]["w"].astype(np.int32)  # (4, 32)
        cam_all = np.tensordot(fc_w, fm_chw.astype(np.int32), axes=([1], [0]))  # (4, 8, 8)
        cam_pred = cam_all[pred]

        logits_list = [int(v) for v in logits]
        ee_logits_list = [int(v) for v in both["logits_ee"]]
        dp_logits_list = [int(v) for v in both["logits_deep"]]
        fm_flat = [int(v) for v in fm_hwc.reshape(-1)]

        # 6 x 32-bit words per image for sim/hex/golden_meta.hex
        golden_meta_words.extend([
            int(pred),
            int(exit_flag),
            logits_list[0],
            logits_list[1],
            logits_list[2],
            logits_list[3],
        ])

        golden_lines.append(
            f"IMG {s_idx} SRC={src_name}[{src_idx}] TRUE={lbl}({CLASSES[lbl]}) "
            f"PRED={pred}({CLASSES[pred]}) EXIT={exit_flag} MARGIN={margin} "
            f"LOGITS={logits_list[0]},{logits_list[1]},{logits_list[2]},{logits_list[3]}"
        )
        golden_lines.append("FM_HEX " + "".join(f"{v & 0xFF:02x}" for v in fm_flat))

        dashboard_samples.append({
            "id": s_idx,
            "source": src_name,
            "source_index": int(src_idx),
            "true_class": int(lbl),
            "true_label": CLASSES[lbl],
            "pred_class": int(pred),
            "pred_label": CLASSES[pred],
            "exit_flag": int(exit_flag),
            "margin": int(margin),
            "logits": logits_list,
            "ee_pred": int(both["pred_ee"]),
            "ee_margin": int(both["margin_ee"]),
            "ee_logits": ee_logits_list,
            "ee_fm": [int(v) for v in fm_ee_hwc.reshape(-1)],
            "deep_pred": int(both["pred_deep"]),
            "deep_margin": int(both["margin_deep"]),
            "deep_logits": dp_logits_list,
            "deep_fm": [int(v) for v in fm_dp_hwc.reshape(-1)],
            "rgb": rgb_u8_hwc.reshape(-1).tolist(),
            "fm": fm_flat,
            "cam_pred": cam_pred.reshape(-1).tolist(),
        })

    write_hex_words32(export_dir / "golden_meta.hex", np.array(golden_meta_words, dtype=np.int32))

    golden_path = root / "sim" / "golden_outputs.txt"
    with open(golden_path, "w") as f:
        f.write(f"# EE_THRESHOLD={ee_threshold} FC_SHIFT={FC_SHIFT} FM_DIMS=8x8x32\n")
        for line in golden_lines:
            f.write(line + "\n")

    with open(export_dir / "model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    dashboard_data = {
        "classes": CLASSES,
        "fm_channels": 32,
        "fc_shift": FC_SHIFT,
        "ee_threshold": ee_threshold,
        "fast_cycles": FAST_CYCLES_RTL,
        "deep_cycles": DEEP_CYCLES_RTL,
        "metrics": meta["metrics"],
        "pareto": pareto,
        "fc_ee_weights": params["fc_ee"]["w"].tolist(),
        "fc_deep_weights": params["fc_deep"]["w"].tolist(),
        "samples": dashboard_samples,
    }
    dash_data_dir = root / "dashboard"
    dash_data_dir.mkdir(parents=True, exist_ok=True)
    with open(dash_data_dir / "mock_data.json", "w") as f:
        json.dump(dashboard_data, f)

    torch.save(model.state_dict(), root / "python" / "early_exit_cnn_qat.pt")
    print(f"\nExported all hex weights/biases/images/golden_meta to {export_dir}, golden_outputs.txt, and dashboard/mock_data.json.")
    print(f"Total runtime: {time.time() - t_start:.1f}s")
    print("Layer metadata:", json.dumps({k: meta[k] for k in ["conv1", "conv2", "conv3", "conv4", "conv5", "conv6", "fc_ee", "fc_deep", "ee_threshold", "total_w_words_256b", "total_weight_bytes", "total_b_words_32b"]}, indent=2))


if __name__ == "__main__":
    main()
