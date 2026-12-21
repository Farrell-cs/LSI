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
import torchvision

CLASSES = ["cat", "dog", "deer", "horse"]
CIFAR_CLASS_IDS = [3, 5, 4, 7]  # cat=3, dog=5, deer=4, horse=7 -> 0, 1, 2, 3
STL10_CLASS_IDS = [3, 5, 4, 6]  # cat=3, dog=5, deer=4, horse=6 -> 0, 1, 2, 3

SEED = 42
FC_SHIFT = 5
CLOCK_HZ_RTL = 100_000_000
FAST_CYCLES_RTL = 59057
DEEP_CYCLES_RTL = 84914

# 64-bit Layer-ISA opcodes (matching rtl/early_exit_cnn_top.v)
OP_HALT = 0
OP_CONV3X3 = 1
OP_DW3X3 = 2
OP_PW1X1 = 3
OP_GAP_FC = 4
OP_BRANCH_EE = 5


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_isa_instr(
    opcode,
    src_sel=0,
    dst_sel=0,
    pool_en=0,
    in_w=0,
    in_h=0,
    in_ch=0,
    out_ch=0,
    shift=0,
    w_base=0,
    b_base=0,
    relu_en=0,
):
    val = 0
    val |= (int(opcode) & 0xF) << 60
    val |= (int(src_sel) & 0x3) << 58
    val |= (int(dst_sel) & 0x1) << 57
    val |= (int(pool_en) & 0x1) << 56
    val |= (int(in_w) & 0x3F) << 50
    val |= (int(in_h) & 0x3F) << 44
    val |= (int(in_ch) & 0xFF) << 36
    val |= (int(out_ch) & 0xFF) << 28
    val |= (int(shift) & 0x1F) << 23
    val |= (int(w_base) & 0xFFF) << 11
    val |= (int(b_base) & 0x3FF) << 1
    val |= int(relu_en) & 0x1
    return val


class FakeQuantWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, scale):
        q = torch.clamp(torch.round(w / scale), -127, 127)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output):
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
        mask = (x > 0.0) & (x <= 127.0 * scale)
        return grad_output * mask.to(grad_output.dtype), None


class FakeQuantBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b, acc_scale):
        return torch.round(b / acc_scale) * acc_scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class FakeQuantGAPFloor(torch.autograd.Function):
    """Exact integer GAP: floor(sum_64 / 64) with straight-through gradient."""
    @staticmethod
    def forward(ctx, fm, act_scale):
        fm_int = torch.round(fm / act_scale)
        gap_int = torch.floor(fm_int.sum(dim=(2, 3)) / 64.0)
        return gap_int * act_scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 8) / 64.0, None


def round_shift_right_np(x, shift):
    if shift <= 0:
        return x << (-shift)
    return (x + (1 << (shift - 1))) >> shift


class QATConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, groups=1, pool=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = 1 if kernel_size == 3 else 0
        self.groups = groups
        self.pool = pool
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=1,
            padding=self.padding,
            groups=groups,
            bias=True,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.qat_enabled = False
        self.register_buffer("in_scale", torch.tensor(1.0 / 128.0))
        self.register_buffer("w_scale", torch.tensor(1.0 / 64.0))
        self.register_buffer("act_scale", torch.tensor(1.0 / 32.0))

    def fold_bn(self):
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

            flat = act_samples.reshape(-1)
            if flat.numel() > 1_000_000:
                stride = max(1, flat.numel() // 1_000_000)
                flat = flat[::stride]
            a_ref = float(torch.quantile(flat.float(), 0.9995).item()) if flat.numel() > 1000 else float(flat.max().item())
            a_exp = math.ceil(math.log2(max(a_ref / 127.0, 1e-6)))
            min_a_exp = int(round(math.log2(cur_in_scale * (2.0 ** w_exp))))
            a_exp = max(a_exp, min_a_exp)
            self.act_scale.fill_(2.0 ** a_exp)

    def forward(self, x):
        if not self.qat_enabled:
            y = F.relu(self.bn(self.conv(x)))
        else:
            w_f, b_f = self.fold_bn()
            wq = FakeQuantWeight.apply(w_f, self.w_scale)
            acc_scale = self.in_scale * self.w_scale
            bq = FakeQuantBias.apply(b_f, acc_scale)
            y = F.conv2d(x, wq, bq, stride=1, padding=self.padding, groups=self.groups)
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


# 8-layer Hybrid Dense-3x3 + Depthwise-Separable schedule (12 active ISA instructions, 1,512w = 47.25 KB, 448 biases)
CONV_SPECS = [
    # (name, opcode, in_w, in_h, in_ch, out_ch, kernel, groups, pool, src_sel, dst_sel)
    ("conv1", OP_CONV3X3, 32, 32,  3, 32, 3,  1, True,  0, 0),
    ("conv2", OP_CONV3X3, 16, 16, 32, 32, 3,  1, True,  1, 1),
    ("conv3", OP_CONV3X3,  8,  8, 32, 32, 3,  1, False, 2, 0),
    # EE head executes on fm_a (src_sel=1) after conv3
    ("conv4", OP_CONV3X3,  8,  8, 32, 64, 3,  1, False, 1, 1),
    ("dw5",   OP_DW3X3,    8,  8, 64, 64, 3, 64, False, 2, 0),
    ("pw5",   OP_PW1X1,    8,  8, 64, 96, 1,  1, False, 1, 1),
    ("dw6",   OP_DW3X3,    8,  8, 96, 96, 3, 96, False, 2, 0),
    ("pw6",   OP_PW1X1,    8,  8, 96, 32, 1,  1, False, 1, 1),
    # Deep head executes on fm_b (src_sel=2) after pw6
]


class EarlyExitDSCNN(nn.Module):
    """
    8-layer Hybrid Dense-3x3 + Depthwise-Separable Early-Exit CNN with unified 8x8x32 CAM.
    Total conv weights: 1,512 x 256-bit words (48,384 B = 47.25 KB), 448 conv biases.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = QATConvBlock(3, 32, kernel_size=3, groups=1, pool=True)
        self.conv2 = QATConvBlock(32, 32, kernel_size=3, groups=1, pool=True)
        self.conv3 = QATConvBlock(32, 32, kernel_size=3, groups=1, pool=False)
        self.drop_ee = nn.Dropout(0.15)
        self.fc_ee = QATLinear(32, 4)

        self.conv4 = QATConvBlock(32, 64, kernel_size=3, groups=1, pool=False)
        self.dw5 = QATConvBlock(64, 64, kernel_size=3, groups=64, pool=False)
        self.pw5 = QATConvBlock(64, 96, kernel_size=1, groups=1, pool=False)
        self.dw6 = QATConvBlock(96, 96, kernel_size=3, groups=96, pool=False)
        self.pw6 = QATConvBlock(96, 32, kernel_size=1, groups=1, pool=False)
        self.drop_deep = nn.Dropout(0.25)
        self.fc_deep = QATLinear(32, 4)
        self.qat_enabled = False

    def conv_modules(self):
        return [getattr(self, spec[0]) for spec in CONV_SPECS]

    def enable_qat(self, enabled=True):
        self.qat_enabled = enabled
        for m in self.conv_modules() + [self.fc_ee, self.fc_deep]:
            m.qat_enabled = enabled

    def forward(self, x):
        h = self.conv1(x)
        h = self.conv2(h)
        fm_ee = self.conv3(h)
        if self.qat_enabled:
            gap_ee = FakeQuantGAPFloor.apply(fm_ee, self.conv3.act_scale)
        else:
            gap_ee = fm_ee.mean(dim=(2, 3))
        logits_ee = self.fc_ee(self.drop_ee(gap_ee))

        h = self.conv4(fm_ee)
        h = self.dw5(h)
        h = self.pw5(h)
        h = self.dw6(h)
        fm_deep = self.pw6(h)
        if self.qat_enabled:
            gap_deep = FakeQuantGAPFloor.apply(fm_deep, self.pw6.act_scale)
        else:
            gap_deep = fm_deep.mean(dim=(2, 3))
        logits_deep = self.fc_deep(self.drop_deep(gap_deep))
        return logits_ee, logits_deep, fm_ee, fm_deep


def cross_layer_equalize(model):
    """
    Scale-invariant Cross-Layer Equalization (Nagel et al., ICCV 2019) across
    each (DW3x3, PW1x1) pair to balance per-channel depthwise weight ranges
    before single-scale INT8 quantization. Exact identity under ReLU.
    """
    pairs = [
        (model.dw5, model.pw5),
        (model.dw6, model.pw6),
    ]
    with torch.no_grad():
        for dw, pw in pairs:
            w_dw, _ = dw.fold_bn()  # (C, 1, 3, 3)
            w_pw, _ = pw.fold_bn()  # (C_out, C, 1, 1)
            r_dw = w_dw.abs().amax(dim=(1, 2, 3)).clamp(min=1e-4)
            r_pw = w_pw.abs().amax(dim=(0, 2, 3)).clamp(min=1e-4)
            s = torch.sqrt(r_pw / r_dw).clamp(0.25, 4.0)
            dw.bn.weight.mul_(s)
            dw.bn.bias.mul_(s)
            pw.conv.weight.div_(s.view(1, -1, 1, 1))


def _extract_stl10_wds_cache(data_dir: Path) -> Path:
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
        tr_x, tr_y = read_tars([wds_dir / "train_0.tar"])
        te_x, te_y = read_tars([wds_dir / "test_0.tar", wds_dir / "test_1.tar"])
    else:
        ds_tr = torchvision.datasets.STL10(root=str(data_dir), split="train", download=True)
        ds_te = torchvision.datasets.STL10(root=str(data_dir), split="test", download=True)

        def filter_tv(ds):
            xs, ys = [], []
            for img, lbl in zip(ds.data, ds.labels):
                lbl = int(lbl)
                if lbl in id_map:
                    xs.append(np.transpose(img, (1, 2, 0)).copy())
                    ys.append(id_map[lbl])
            return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

        tr_x, tr_y = filter_tv(ds_tr)
        te_x, te_y = filter_tv(ds_te)

    assert len(tr_y) == 2000 and all((tr_y == c).sum() == 500 for c in range(4))
    assert len(te_y) == 3200 and all((te_y == c).sum() == 800 for c in range(4))

    te_x32 = np.stack([
        np.asarray(Image.fromarray(im).resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        for im in te_x
    ], axis=0)
    np.savez_compressed(cache_path, train_x=tr_x, train_y=tr_y, test_x32=te_x32, test_y=te_y)
    return cache_path


def _extract_oxford_pets_cache(data_dir: Path) -> Path:
    """
    Optional public Oxford-IIIT Pet trainval split (binary-category: 0=cat, 1=dog),
    resized to 96x96 uint8 for real-photo cat/dog diversity during training only.
    """
    cache_path = data_dir / "oxford_pets_trainval_96.npz"
    if cache_path.exists():
        return cache_path

    ds = torchvision.datasets.OxfordIIITPet(
        root=str(data_dir),
        split="trainval",
        target_types="binary-category",
        download=True,
    )
    xs, ys = [], []
    for i in range(len(ds)):
        im, lbl = ds[i]
        # Center-crop to square before resizing to 96x96 to match aspect-ratio preserving preprocessing
        w, h = im.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side)).convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
        xs.append(np.asarray(im, dtype=np.uint8))
        ys.append(int(lbl))  # 0=Cat, 1=Dog
    xs_arr = np.stack(xs, axis=0)
    ys_arr = np.array(ys, dtype=np.int64)
    np.savez_compressed(cache_path, train_x=xs_arr, train_y=ys_arr)
    return cache_path


def gpu_quantize_input(x_01):
    x_i8 = torch.clamp(torch.round(x_01 * 255.0) - 128.0, -128.0, 127.0)
    return x_i8 / 128.0


def gpu_augment_batch(x_01, is_highres=False, strong=True):
    """Vectorized GPU batch augmentation outputting hardware-quantized 32x32 float32."""
    B, C, H, W = x_01.shape
    device = x_01.device

    flip_mask = torch.rand(B, 1, 1, 1, device=device) < 0.5
    x = torch.where(flip_mask, x_01.flip(-1), x_01)

    if is_highres:
        scale_lo = 0.72 if strong else 0.84
        scale = torch.empty(B, device=device).uniform_(scale_lo, 1.0)
        max_shift = (1.0 - scale) * 0.85
        tx = (torch.rand(B, device=device) * 2.0 - 1.0) * max_shift
        ty = (torch.rand(B, device=device) * 2.0 - 1.0) * max_shift
        max_deg = 12.0 if strong else 5.0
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
        pad = 4 if strong else 3
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        oy = torch.randint(0, 2 * pad + 1, (B,), device=device)
        ox = torch.randint(0, 2 * pad + 1, (B,), device=device)
        ys = torch.arange(32, device=device).view(1, 32, 1) + oy.view(B, 1, 1)
        xs = torch.arange(32, device=device).view(1, 1, 32) + ox.view(B, 1, 1)
        b_idx = torch.arange(B, device=device).view(B, 1, 1)
        x = x_pad[b_idx, :, ys, xs].permute(0, 3, 1, 2).contiguous()

    b_jit = 0.22 if strong else 0.12
    c_jit = 0.22 if strong else 0.12
    s_jit = 0.20 if strong else 0.10
    bf = torch.empty(B, 1, 1, 1, device=device).uniform_(1.0 - b_jit, 1.0 + b_jit)
    x = x * bf
    cf = torch.empty(B, 1, 1, 1, device=device).uniform_(1.0 - c_jit, 1.0 + c_jit)
    mean_img = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean_img) * cf + mean_img
    sf = torch.empty(B, 1, 1, 1, device=device).uniform_(1.0 - s_jit, 1.0 + s_jit)
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = (x - gray) * sf + gray
    x = torch.clamp(x, 0.0, 1.0)

    x = gpu_quantize_input(x)

    if strong:
        erase_mask = torch.rand(B, device=device) < 0.25
        if erase_mask.any():
            eh = torch.randint(4, 11, (B,), device=device)
            ew = torch.randint(4, 11, (B,), device=device)
            ey = torch.randint(0, 24, (B,), device=device)
            ex = torch.randint(0, 24, (B,), device=device)
            yy = torch.arange(32, device=device).view(1, 32, 1)
            xx = torch.arange(32, device=device).view(1, 1, 32)
            box = (
                (yy >= ey.view(B, 1, 1))
                & (yy < (ey + eh).view(B, 1, 1))
                & (xx >= ex.view(B, 1, 1))
                & (xx < (ex + ew).view(B, 1, 1))
                & erase_mask.view(B, 1, 1)
            )
            x = x.masked_fill(box.unsqueeze(1), 0.0)

    return x


def load_public_datasets(data_dir: Path, use_oxford_pets=False):
    raw_c_tr = torchvision.datasets.CIFAR10(root=str(data_dir), train=True, download=True)
    raw_c_te = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=True)
    c_map = {cid: i for i, cid in enumerate(CIFAR_CLASS_IDS)}

    c_tr_idx = [i for i, y in enumerate(raw_c_tr.targets) if y in c_map]
    c_te_idx = [i for i, y in enumerate(raw_c_te.targets) if y in c_map]
    c_tr_x = raw_c_tr.data[c_tr_idx]
    c_tr_y = np.array([c_map[raw_c_tr.targets[i]] for i in c_tr_idx], dtype=np.int64)
    c_te_x = raw_c_te.data[c_te_idx]
    c_te_y = np.array([c_map[raw_c_te.targets[i]] for i in c_te_idx], dtype=np.int64)
    assert len(c_tr_y) == 20000 and len(c_te_y) == 4000

    stl_npz = np.load(_extract_stl10_wds_cache(data_dir))
    s_tr_x = stl_npz["train_x"]
    s_tr_y = stl_npz["train_y"]
    s_te_x32 = stl_npz["test_x32"]
    s_te_y = stl_npz["test_y"]

    rng = np.random.default_rng(SEED)

    def stratified_split(x, y, val_per_class):
        tr_ids, va_ids = [], []
        for c in range(4):
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            va_ids.extend(idx[:val_per_class].tolist())
            tr_ids.extend(idx[val_per_class:].tolist())
        return x[tr_ids], y[tr_ids], x[va_ids], y[va_ids]

    c_tr_x_s, c_tr_y_s, c_va_x, c_va_y = stratified_split(c_tr_x, c_tr_y, val_per_class=250)
    s_tr_x_s, s_tr_y_s, s_va_x, s_va_y = stratified_split(s_tr_x, s_tr_y, val_per_class=50)
    s_va_x32 = np.stack([
        np.asarray(Image.fromarray(im).resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        for im in s_va_x
    ], axis=0)

    pets_train = None
    if use_oxford_pets:
        pets_npz = np.load(_extract_oxford_pets_cache(data_dir))
        pets_train = (pets_npz["train_x"], pets_npz["train_y"])

    s_tr_x32_cal = np.stack([
        np.asarray(Image.fromarray(im).resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        for im in s_tr_x_s[:600]
    ], axis=0)
    cal_x = np.concatenate([c_tr_x_s[:2400], s_tr_x32_cal], axis=0)

    return (
        (c_tr_x_s, c_tr_y_s),
        (s_tr_x_s, s_tr_y_s),
        pets_train,
        cal_x,
        (c_va_x, c_va_y),
        (s_va_x32, s_va_y),
        (c_te_x, c_te_y),
        (s_te_x32, s_te_y),
    )


def extract_integer_params(model):
    layers = {}
    cur_scale = 1.0 / 128.0

    def pack_conv(block, in_scale):
        with torch.no_grad():
            w_f, b_f = block.fold_bn()
            w_s = float(block.w_scale.item())
            a_s = float(block.act_scale.item())
            w_q = torch.clamp(torch.round(w_f / w_s), -127, 127).to(torch.int8).cpu().numpy()
            acc_scale = in_scale * w_s
            b_q = torch.round(b_f / acc_scale).to(torch.int32).cpu().numpy()
            shift = int(round(math.log2(a_s / acc_scale)))
            assert 0 <= shift <= 20, f"Invalid shift={shift} (in={in_scale}, w={w_s}, a={a_s})"
            return {"w": w_q, "b": b_q, "shift": shift, "in_scale": in_scale, "w_scale": w_s, "out_scale": a_s}

    def pack_fc(fc_mod, in_scale, fc_shift):
        with torch.no_grad():
            w_s = float(fc_mod.w_scale.item())
            w_q = torch.clamp(torch.round(fc_mod.fc.weight / w_s), -127, 127).to(torch.int8).cpu().numpy()
            acc_scale = in_scale * w_s
            b_q = torch.round(fc_mod.fc.bias / acc_scale).to(torch.int32).cpu().numpy()
            return {"w": w_q, "b": b_q, "shift": int(fc_shift), "in_scale": in_scale, "w_scale": w_s}

    for spec in CONV_SPECS:
        name = spec[0]
        layers[name] = pack_conv(getattr(model, name), cur_scale)
        cur_scale = layers[name]["out_scale"]
        if name == "conv3":
            layers["fc_ee"] = pack_fc(model.fc_ee, cur_scale, FC_SHIFT)

    layers["fc_deep"] = pack_fc(model.fc_deep, layers["pw6"]["out_scale"], FC_SHIFT)
    return layers


def conv2d_int_hw(x, w, b, shift, opcode, pool=False):
    """Pure integer NumPy reference matching Verilog RTL bit-for-bit."""
    c_in, h_in, w_in = x.shape
    c_out = w.shape[0]
    w64 = w.astype(np.int64)
    b64 = b.astype(np.int64)
    out = np.zeros((c_out, h_in, w_in), dtype=np.int8)

    if opcode == OP_CONV3X3:
        x_pad = np.pad(x.astype(np.int64), ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0)
        for oy in range(h_in):
            for ox in range(w_in):
                patch = x_pad[:, oy:oy + 3, ox:ox + 3]
                acc = np.tensordot(w64, patch, axes=([1, 2, 3], [0, 1, 2])) + b64
                acc = np.maximum(acc, 0)
                rq = round_shift_right_np(acc, shift)
                out[:, oy, ox] = np.clip(rq, 0, 127).astype(np.int8)
    elif opcode == OP_DW3X3:
        x_pad = np.pad(x.astype(np.int64), ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0)
        w_dw = w64[:, 0, :, :]  # (C, 3, 3)
        for oy in range(h_in):
            for ox in range(w_in):
                patch = x_pad[:, oy:oy + 3, ox:ox + 3]
                acc = (w_dw * patch).sum(axis=(1, 2)) + b64
                acc = np.maximum(acc, 0)
                rq = round_shift_right_np(acc, shift)
                out[:, oy, ox] = np.clip(rq, 0, 127).astype(np.int8)
    elif opcode == OP_PW1X1:
        w_pw = w64[:, :, 0, 0]  # (C_out, C_in)
        x_flat = x.astype(np.int64).reshape(c_in, h_in * w_in)
        acc = (w_pw @ x_flat) + b64[:, None]
        acc = np.maximum(acc, 0)
        rq = round_shift_right_np(acc, shift)
        out = np.clip(rq, 0, 127).astype(np.int8).reshape(c_out, h_in, w_in)
    else:
        raise ValueError(f"Unsupported opcode {opcode}")

    if pool:
        ph, pw = h_in // 2, w_in // 2
        pooled = np.zeros((c_out, ph, pw), dtype=np.int8)
        for py in range(ph):
            for px in range(pw):
                pooled[:, py, px] = out[:, 2 * py:2 * py + 2, 2 * px:2 * px + 2].max(axis=(1, 2))
        return pooled
    return out


def gap_fc_int_hw(fm, w, b, shift):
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
    h = img_int8
    fm_ee = None
    for spec in CONV_SPECS:
        name, opcode, _, _, _, _, _, _, pool, _, _ = spec
        h = conv2d_int_hw(h, params[name]["w"], params[name]["b"], params[name]["shift"], opcode, pool=pool)
        if name == "conv3":
            fm_ee = h
    fm_deep = h

    _, logits_ee = gap_fc_int_hw(fm_ee, params["fc_ee"]["w"], params["fc_ee"]["b"], params["fc_ee"]["shift"])
    pred_ee, margin_ee = top2_margin(logits_ee)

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


def eval_int_batched_exact(images_hwc_u8, labels, params, device, batch_size=256, measure_sparsity=False):
    """
    Fast batched bit-exact integer evaluation using float64 exact integer arithmetic
    (max accumulator < 2^23 << 2^53 mantissa). Optionally reports per-layer input zero fraction.
    """
    def run_conv_exact(x_i64, spec):
        name, opcode, _, _, _, _, kernel, groups, pool, _, _ = spec
        w = torch.from_numpy(params[name]["w"].astype(np.float64)).to(device)
        b = torch.from_numpy(params[name]["b"].astype(np.float64)).to(device)
        shift = params[name]["shift"]
        pad = 1 if kernel == 3 else 0
        y = F.conv2d(x_i64.to(torch.float64), w, b, stride=1, padding=pad, groups=groups)
        y_i64 = torch.round(y).to(torch.int64)
        y_i64 = torch.clamp(y_i64, min=0)
        if shift > 0:
            y_i64 = (y_i64 + (1 << (shift - 1))) >> shift
        y_i64 = torch.clamp(y_i64, 0, 127)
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

    all_ee_logits = []
    all_dp_logits = []
    zero_counts = {spec[0]: 0 for spec in CONV_SPECS}
    elem_counts = {spec[0]: 0 for spec in CONV_SPECS}
    n = len(labels)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_u8 = images_hwc_u8[start:start + batch_size]
            x_i8 = (batch_u8.astype(np.int32) - 128).transpose(0, 3, 1, 2)
            h = torch.from_numpy(x_i8.astype(np.int64)).to(device)
            fm_ee = None
            for spec in CONV_SPECS:
                if measure_sparsity:
                    zero_counts[spec[0]] += int((h == 0).sum().item())
                    elem_counts[spec[0]] += int(h.numel())
                h = run_conv_exact(h, spec)
                if spec[0] == "conv3":
                    fm_ee = h
            all_ee_logits.append(run_gap_fc_exact(fm_ee, "fc_ee"))
            all_dp_logits.append(run_gap_fc_exact(h, "fc_deep"))

    ee_logits = np.concatenate(all_ee_logits, axis=0)
    dp_logits = np.concatenate(all_dp_logits, axis=0)
    ee_preds = np.zeros(n, dtype=np.int64)
    ee_margins = np.zeros(n, dtype=np.int64)
    dp_preds = np.zeros(n, dtype=np.int64)
    dp_margins = np.zeros(n, dtype=np.int64)
    for i in range(n):
        ee_preds[i], ee_margins[i] = top2_margin(ee_logits[i])
        dp_preds[i], dp_margins[i] = top2_margin(dp_logits[i])

    out = {
        "labels": labels,
        "ee_logits": ee_logits,
        "dp_logits": dp_logits,
        "ee_preds": ee_preds,
        "ee_margins": ee_margins,
        "dp_preds": dp_preds,
        "dp_margins": dp_margins,
    }
    if measure_sparsity:
        out["input_zero_pct"] = {
            k: round(100.0 * zero_counts[k] / max(1, elem_counts[k]), 2) for k in zero_counts
        }
    return out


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


def pack_weights_and_isa_v2(params, out_dir: Path):
    """
    Pack 12-conv DSConv weights into 256-bit words (lane 31 MSB .. lane 0 LSB),
    32-bit biases, 4x32 FC heads, and the 16x64-bit Layer-ISA prog_mem.hex.
    """
    w_words = []
    b_words = []
    meta = {}
    prog_words = []
    op_names = {
        OP_HALT: "HALT",
        OP_CONV3X3: "CONV3X3",
        OP_DW3X3: "DW3X3",
        OP_PW1X1: "PW1X1",
        OP_GAP_FC: "GAP_FC",
        OP_BRANCH_EE: "BRANCH_EE",
    }

    for spec in CONV_SPECS:
        name, opcode, in_w, in_h, in_ch, out_ch, kernel, groups, pool, src_sel, dst_sel = spec
        w = params[name]["w"]
        b = params[name]["b"]
        shift = int(params[name]["shift"])
        assert out_ch % 32 == 0, f"{name}: out_ch={out_ch} not multiple of 32"
        w_base = len(w_words)
        b_base = len(b_words)

        if opcode == OP_CONV3X3:
            for tile in range(out_ch // 32):
                for ky in range(3):
                    for kx in range(3):
                        for ic in range(in_ch):
                            lanes = [int(w[tile * 32 + lane, ic, ky, kx]) & 0xFF for lane in range(32)]
                            w_words.append(lanes)
        elif opcode == OP_DW3X3:
            for tile in range(out_ch // 32):
                for ky in range(3):
                    for kx in range(3):
                        lanes = [int(w[tile * 32 + lane, 0, ky, kx]) & 0xFF for lane in range(32)]
                        w_words.append(lanes)
        elif opcode == OP_PW1X1:
            for tile in range(out_ch // 32):
                for ic in range(in_ch):
                    lanes = [int(w[tile * 32 + lane, ic, 0, 0]) & 0xFF for lane in range(32)]
                    w_words.append(lanes)

        for oc in range(out_ch):
            b_words.append(int(b[oc]))

        layer_words = len(w_words) - w_base
        meta[name] = {
            "pc": len(prog_words),
            "opcode": op_names[opcode],
            "w_base": w_base,
            "b_base": b_base,
            "in_w": in_w,
            "in_h": in_h,
            "c_in": in_ch,
            "c_out": out_ch,
            "pool": bool(pool),
            "shift": shift,
            "w_words": layer_words,
            "weight_bytes": layer_words * 32,
        }
        prog_words.append(
            encode_isa_instr(
                opcode=opcode,
                src_sel=src_sel,
                dst_sel=dst_sel,
                pool_en=1 if pool else 0,
                in_w=in_w,
                in_h=in_h,
                in_ch=in_ch,
                out_ch=out_ch,
                shift=shift,
                w_base=w_base,
                b_base=b_base,
                relu_en=1,
            )
        )

        if name == "conv3":
            # PC=3: GAP_FC (EE head on fm_a), PC=4: BRANCH_EE -> PC=11 (HALT)
            prog_words.append(
                encode_isa_instr(
                    opcode=OP_GAP_FC,
                    src_sel=1,
                    dst_sel=0,
                    in_w=8,
                    in_h=8,
                    in_ch=32,
                    out_ch=4,
                    shift=FC_SHIFT,
                )
            )
            prog_words.append(
                encode_isa_instr(
                    opcode=OP_BRANCH_EE,
                    b_base=11,
                )
            )

    # PC=10: GAP_FC (Deep head on fm_b), PC=11: HALT, PC=12..15: HALT pad
    prog_words.append(
        encode_isa_instr(
            opcode=OP_GAP_FC,
            src_sel=2,
            dst_sel=1,
            in_w=8,
            in_h=8,
            in_ch=32,
            out_ch=4,
            shift=FC_SHIFT,
        )
    )
    prog_words.append(encode_isa_instr(opcode=OP_HALT))
    while len(prog_words) < 16:
        prog_words.append(encode_isa_instr(opcode=OP_HALT))

    assert len(prog_words) == 16, f"Expected 16 ISA instructions, got {len(prog_words)}"
    assert len(w_words) == 1512, f"Expected 1,512 weight words, got {len(w_words)}"
    assert len(b_words) == 448, f"Expected 448 bias words, got {len(b_words)}"

    with open(out_dir / "prog_mem.hex", "w") as f:
        for pw in prog_words:
            f.write(f"{pw:016x}\n")

    with open(out_dir / "conv_weights.hex", "w") as f:
        for lanes in w_words:
            f.write("".join(f"{lanes[31 - i]:02x}" for i in range(32)) + "\n")

    write_hex_words32(out_dir / "conv_biases.hex", np.array(b_words, dtype=np.int32))

    for name in ["fc_ee", "fc_deep"]:
        w = params[name]["w"]
        b = params[name]["b"]
        assert w.shape == (4, 32) and b.shape == (4,)
        write_hex_bytes(out_dir / f"{name}_weights.hex", w.astype(np.int8))
        write_hex_words32(out_dir / f"{name}_biases.hex", b.astype(np.int32))
        meta[name] = {"shift": int(params[name]["shift"]), "in_ch": 32, "out_ch": 4}

    meta["isa_version"] = 2
    meta["prog_mem_hex"] = [f"{pw:016x}" for pw in prog_words]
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
    parser.add_argument("--resume-fp32", action="store_true", help="Load saved v2 FP32 checkpoint and run CLE + QAT + export")
    parser.add_argument("--use-oxford-pets", action="store_true", help="Include public Oxford-IIIT Pet trainval (cat/dog) with class-balanced real-photo sampling")
    parser.add_argument("--fp-epochs", type=int, default=140)
    parser.add_argument("--qat-epochs", type=int, default=45)
    args = parser.parse_args()

    t_start = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "python" / "data"
    export_dir = root / "sim" / "hex"
    export_dir.mkdir(parents=True, exist_ok=True)

    train_cifar, train_stl, pets_train, cal_x, val_cifar, val_stl, test_cifar, test_stl = load_public_datasets(
        data_dir, use_oxford_pets=args.use_oxford_pets
    )
    print("Datasets loaded (strictly public, zero test leakage):", flush=True)
    print(f"  Train: CIFAR-4={len(train_cifar[1])}, STL-10={len(train_stl[1])}" + (f", OxfordPets={len(pets_train[1])}" if pets_train else ""), flush=True)
    print(f"  Val (carved from train): CIFAR-4={len(val_cifar[1])}, STL-10={len(val_stl[1])}", flush=True)
    print(f"  Official Test (untouched): CIFAR-4={len(test_cifar[1])}, STL-10={len(test_stl[1])}", flush=True)

    c_tr_x_gpu = torch.from_numpy(train_cifar[0].transpose(0, 3, 1, 2).copy()).to(device)
    c_tr_y_gpu = torch.from_numpy(train_cifar[1].copy()).to(device)
    s_tr_x_gpu = torch.from_numpy(train_stl[0].transpose(0, 3, 1, 2).copy()).to(device)
    s_tr_y_gpu = torch.from_numpy(train_stl[1].copy()).to(device)
    cal_x_gpu = torch.from_numpy(((cal_x.astype(np.float32) - 128.0) / 128.0).transpose(0, 3, 1, 2).copy()).to(device)

    # Index pools per class for strictly balanced real-photo sampling when Oxford-IIIT Pet is enabled
    stl_cls_idx = [torch.where(s_tr_y_gpu == c)[0] for c in range(4)]
    pets_x_gpu = None
    pets_cls_idx = None
    if pets_train is not None:
        pets_x_gpu = torch.from_numpy(pets_train[0].transpose(0, 3, 1, 2).copy()).to(device)
        pets_y_gpu = torch.from_numpy(pets_train[1].copy()).to(device)
        pets_cls_idx = [torch.where(pets_y_gpu == c)[0] for c in range(2)]

    model = EarlyExitDSCNN().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: v2 8-layer Hybrid EarlyExitDSCNN (8x8x32 unified CAM, 47.25 KB conv weights), FP params = {total_params:,}", flush=True)

    n_c = len(c_tr_y_gpu)
    bs_c = 192
    bs_r = 64  # 16 per class (strictly 25/25/25/25 balanced real-photo slice)
    steps_per_epoch = n_c // bs_c

    def sample_real_balanced(strong=True):
        xs_parts = []
        ys_parts = []
        per_cls = bs_r // 4
        for c in range(4):
            if pets_x_gpu is not None and c in (0, 1):
                n_stl = per_cls // 2
                n_pet = per_cls - n_stl
                si = stl_cls_idx[c][torch.randint(0, len(stl_cls_idx[c]), (n_stl,), device=device)]
                pi = pets_cls_idx[c][torch.randint(0, len(pets_cls_idx[c]), (n_pet,), device=device)]
                xs_parts.append(s_tr_x_gpu[si])
                xs_parts.append(pets_x_gpu[pi])
            else:
                si = stl_cls_idx[c][torch.randint(0, len(stl_cls_idx[c]), (per_cls,), device=device)]
                xs_parts.append(s_tr_x_gpu[si])
            ys_parts.append(torch.full((per_cls,), c, dtype=torch.long, device=device))
        xr = torch.cat(xs_parts, dim=0).float().div_(255.0)
        yr = torch.cat(ys_parts, dim=0)
        return gpu_augment_batch(xr, is_highres=True, strong=strong), yr

    def iter_gpu_batches(strong=True):
        c_perm = torch.randperm(n_c, device=device)
        for step in range(steps_per_epoch):
            ci = c_perm[step * bs_c:(step + 1) * bs_c]
            xc = gpu_augment_batch(c_tr_x_gpu[ci].float().div_(255.0), is_highres=False, strong=strong)
            xr, yr = sample_real_balanced(strong=strong)
            yield torch.cat([xc, xr], dim=0), torch.cat([c_tr_y_gpu[ci], yr], dim=0)

    fp_ckpt = root / "python" / "early_exit_dscnn_v2_fp32.pt"
    if args.resume_fp32 and fp_ckpt.exists():
        print(f"\n[Stage 1] Resuming from saved v2 FP32 checkpoint {fp_ckpt}...", flush=True)
        model.load_state_dict(torch.load(fp_ckpt, map_location=device, weights_only=True))
    else:
        fp_epochs = args.fp_epochs
        optimizer = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.9, nesterov=True, weight_decay=4e-4)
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
        print(f"\n[Stage 1] Training FP32 v2 DSConv CNN ({fp_epochs} epochs, bs={bs_c+bs_r}, amp={use_amp})...", flush=True)
        for epoch in range(fp_epochs):
            model.train()
            for x, y in iter_gpu_batches(strong=True):
                optimizer.zero_grad(set_to_none=True)
                use_mixup = (epoch < fp_epochs - 25) and (random.random() < 0.25)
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

    # ---------------- Stage 2: Cross-Layer Equalization + Power-of-Two Calibration ----------------
    pre_c_ee, pre_c_dp = evaluate_fp_or_qat(model, val_cifar[0], val_cifar[1], device)
    cross_layer_equalize(model)
    post_c_ee, post_c_dp = evaluate_fp_or_qat(model, val_cifar[0], val_cifar[1], device)
    print(f"\n[Stage 2] Cross-Layer Equalization identity check: Val CIFAR4 Deep {pre_c_dp:.2f}% -> {post_c_dp:.2f}% (EE {pre_c_ee:.2f}% -> {post_c_ee:.2f}%)", flush=True)

    model.eval()
    acts = {spec[0]: [] for spec in CONV_SPECS}
    with torch.no_grad():
        for start in range(0, len(cal_x_gpu), 256):
            h = cal_x_gpu[start:start + 256]
            for spec in CONV_SPECS:
                blk = getattr(model, spec[0])
                y = F.relu(blk.bn(blk.conv(h)))
                acts[spec[0]].append(y.cpu())
                h = F.max_pool2d(y, 2, 2) if blk.pool else y

    cur_s = 1.0 / 128.0
    for spec in CONV_SPECS:
        name = spec[0]
        blk = getattr(model, name)
        blk.calibrate_power2_scales(cur_s, torch.cat(acts[name], dim=0))
        cur_s = float(blk.act_scale.item())
        if name == "conv3":
            model.fc_ee.calibrate_scale(cur_s)
    model.fc_deep.calibrate_scale(float(model.pw6.act_scale.item()))
    del acts

    # ---------------- Stage 3: QAT INT8 Fine-Tuning ----------------
    model.enable_qat(True)
    qat_epochs = args.qat_epochs
    opt_qat = torch.optim.AdamW(model.parameters(), lr=4.0e-4, weight_decay=1e-4)
    sched_qat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_qat, T_max=qat_epochs, eta_min=5e-6)

    best_qat_score = -1.0
    best_qat_state = None
    print(f"\n[Stage 3] QAT INT8 Fine-Tuning ({qat_epochs} epochs, differentiable BN folding + STE)...", flush=True)
    for epoch in range(qat_epochs):
        model.train()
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

        if (epoch + 1) % 5 == 0 or epoch >= qat_epochs - 8:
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
    print("\n[Stage 4] Selecting EE_THRESHOLD on held-out train-validation split...", flush=True)
    ev_vc = eval_int_batched_exact(val_cifar[0], val_cifar[1], params, device)
    ev_vs = eval_int_batched_exact(val_stl[0], val_stl[1], params, device)
    val_margins = np.concatenate([ev_vc["ee_margins"], ev_vs["ee_margins"]])

    cand_thrs = sorted(set(int(np.percentile(val_margins, p)) for p in range(25, 80, 2)))
    cand_thrs = [t for t in cand_thrs if t >= 1]
    best_thr = cand_thrs[len(cand_thrs) // 2]
    best_obj = -1e9
    for thr in cand_thrs:
        mc = summarize_eval(ev_vc, thr)
        ms = summarize_eval(ev_vs, thr)
        avg_exit = 0.5 * (mc["ee_exit_rate_pct"] + ms["ee_exit_rate_pct"])
        avg_acc = 0.5 * (mc["int8_combined_acc_pct"] + ms["int8_combined_acc_pct"])
        if 42.0 <= avg_exit <= 54.0:
            obj = avg_acc + 0.01 * avg_exit
            if obj > best_obj:
                best_obj = obj
                best_thr = thr
    ee_threshold = int(best_thr)
    print(f"Selected EE_THRESHOLD = {ee_threshold} (from validation split only)", flush=True)

    # ---------------- Stage 5: Unbiased Full Test-Set Evaluation ----------------
    print("\n[Stage 5] Evaluating 100% bit-exact INT8 model on FULL untouched official test splits...", flush=True)
    ev_tc = eval_int_batched_exact(test_cifar[0], test_cifar[1], params, device, measure_sparsity=True)
    ev_ts = eval_int_batched_exact(test_stl[0], test_stl[1], params, device, measure_sparsity=True)

    print("Cross-checking batched evaluator vs pure-integer NumPy RTL reference on 30 test images...", flush=True)
    for idx in range(15):
        for imgs_arr, ev_arr in [(test_cifar[0], ev_tc), (test_stl[0], ev_ts)]:
            img_i8 = (imgs_arr[idx].astype(np.int32) - 128).transpose(2, 0, 1).astype(np.int8)
            ref = infer_int_hw_both(img_i8, params)
            assert np.array_equal(ref["logits_ee"], ev_arr["ee_logits"][idx]), f"EE logit mismatch at {idx}"
            assert np.array_equal(ref["logits_deep"], ev_arr["dp_logits"][idx]), f"Deep logit mismatch at {idx}"
    print("  Bit-exact cross-check PASSED (30/30 images 100% identical).", flush=True)

    m_cifar = summarize_eval(ev_tc, ee_threshold)
    m_stl = summarize_eval(ev_ts, ee_threshold)
    print("\n=== UNBIASED FULL TEST-SET INT8 BIT-EXACT RESULTS (v2 DSConv) ===", flush=True)
    print(f"CIFAR-4 Full Test ({m_cifar['num_images']} imgs) @ THR={ee_threshold}:", flush=True)
    print(f"  EE-only: {m_cifar['int8_ee_only_acc_pct']:.2f}% | Deep-only: {m_cifar['int8_deep_only_acc_pct']:.2f}% | Combined: {m_cifar['int8_combined_acc_pct']:.2f}% | Exit: {m_cifar['ee_exit_rate_pct']:.2f}% (EE-taken: {m_cifar['ee_taken_acc_pct']:.2f}%)", flush=True)
    print(f"  Per-class Combined (cat/dog/deer/horse): {m_cifar['per_class_combined_acc_pct']}", flush=True)
    print(f"STL-10 Full Test ({m_stl['num_images']} real photos, 32x32) @ THR={ee_threshold}:", flush=True)
    print(f"  EE-only: {m_stl['int8_ee_only_acc_pct']:.2f}% | Deep-only: {m_stl['int8_deep_only_acc_pct']:.2f}% | Combined: {m_stl['int8_combined_acc_pct']:.2f}% | Exit: {m_stl['ee_exit_rate_pct']:.2f}% (EE-taken: {m_stl['ee_taken_acc_pct']:.2f}%)", flush=True)
    print(f"  Per-class Combined (cat/dog/deer/horse): {m_stl['per_class_combined_acc_pct']}", flush=True)
    print(f"Activation Input Zero-Sparsity (CIFAR-4): {ev_tc['input_zero_pct']}", flush=True)

    max_m = int(max(np.percentile(ev_tc["ee_margins"], 98), np.percentile(ev_ts["ee_margins"], 98), ee_threshold * 2))
    pareto_thrs = sorted(set([0, 2, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 64, 80, 100, 128, 160, 200, ee_threshold, max_m, 9999]))
    pareto_thrs = [t for t in pareto_thrs if t <= max(max_m, 200) or t == 9999]
    pareto = []
    print("\nPareto Sweep (Full CIFAR-4 4,000 + Full STL-10 3,200):", flush=True)
    for t in pareto_thrs:
        sc = summarize_eval(ev_tc, t)
        ss = summarize_eval(ev_ts, t)
        avg_cyc = int(round((sc["ee_exit_rate_pct"] / 100.0) * FAST_CYCLES_RTL + (1.0 - sc["ee_exit_rate_pct"] / 100.0) * DEEP_CYCLES_RTL))
        pareto.append({
            "thr": int(t),
            "exit_rate_pct": sc["ee_exit_rate_pct"],
            "acc_pct": sc["int8_combined_acc_pct"],
            "stl10_exit_rate_pct": ss["ee_exit_rate_pct"],
            "stl10_acc_pct": ss["int8_combined_acc_pct"],
            "avg_cycles": avg_cyc,
        })
        print(f"  THR={t:4d} | CIFAR4: exit={sc['ee_exit_rate_pct']:5.1f}% acc={sc['int8_combined_acc_pct']:5.2f}% | STL10: exit={ss['ee_exit_rate_pct']:5.1f}% acc={ss['int8_combined_acc_pct']:5.2f}%", flush=True)

    # ---------------- Stage 6: Export ISA Microcode, Weights, Golden Vectors & Dashboard JSON ----------------
    meta = pack_weights_and_isa_v2(params, export_dir)
    meta["ee_threshold"] = ee_threshold
    meta["classes"] = CLASSES
    meta["datasets"] = {
        "cifar4_train_used": 19000,
        "cifar4_val_from_train": 1000,
        "cifar4_official_test": 4000,
        "stl10_train_used": 1800,
        "stl10_val_from_train": 200,
        "stl10_official_test": 3200,
        "oxford_iiit_pet_trainval_used": int(len(pets_train[1])) if pets_train is not None else 0,
    }
    meta["activation_zero_sparsity_pct"] = {
        "cifar4": ev_tc["input_zero_pct"],
        "stl10": ev_ts["input_zero_pct"],
    }
    meta["metrics"] = {
        "int8_ee_only_acc_pct": m_cifar["int8_ee_only_acc_pct"],
        "int8_deep_only_acc_pct": m_cifar["int8_deep_only_acc_pct"],
        "int8_combined_acc_pct": m_cifar["int8_combined_acc_pct"],
        "ee_exit_rate_pct": m_cifar["ee_exit_rate_pct"],
        "cifar4_full_test": m_cifar,
        "stl10_full_test": m_stl,
    }
    meta["pareto"] = pareto

    def pick_from_pool(imgs_u8, ev, source_name, want_fast, want_deep, cls_fast, cls_deep):
        picked = []
        used_idx = set()

        def grab(target_exit, cls_list):
            for c in cls_list:
                found = False
                for prefer_both in (True, False):
                    if found:
                        break
                    for idx in range(len(ev["labels"])):
                        if idx in used_idx or ev["labels"][idx] != c:
                            continue
                        is_fast = ev["ee_margins"][idx] >= ee_threshold
                        pred = ev["ee_preds"][idx] if is_fast else ev["dp_preds"][idx]
                        if (is_fast == target_exit) and (pred == c):
                            if (not prefer_both) or (ev["dp_preds"][idx] == c):
                                picked.append((source_name, idx, imgs_u8[idx], int(c)))
                                used_idx.add(idx)
                                found = True
                                break

        grab(True, cls_fast[:want_fast])
        grab(False, cls_deep[:want_deep])
        return picked

    chosen_c = pick_from_pool(test_cifar[0], ev_tc, "cifar4", 3, 2, [0, 1, 2], [3, 0])
    chosen_s = pick_from_pool(test_stl[0], ev_ts, "stl10", 2, 3, [3, 1], [2, 1, 0])
    chosen = chosen_c[:3] + chosen_s[:2] + chosen_c[3:] + chosen_s[2:]
    assert len(chosen) == 10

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

        write_hex_bytes(export_dir / f"img_{s_idx}.hex", img_hwc_i8)

        fm_hwc = np.transpose(fm_chw, (1, 2, 0))
        fm_ee_hwc = np.transpose(both["fm_ee"], (1, 2, 0))
        fm_dp_hwc = np.transpose(both["fm_deep"], (1, 2, 0))
        write_hex_bytes(export_dir / f"golden_fm_{s_idx}.hex", fm_hwc)

        fc_key = "fc_ee" if exit_flag == 1 else "fc_deep"
        fc_w = params[fc_key]["w"].astype(np.int32)
        cam_pred = np.tensordot(fc_w, fm_chw.astype(np.int32), axes=([1], [0]))[pred]

        logits_list = [int(v) for v in logits]
        ee_logits_list = [int(v) for v in both["logits_ee"]]
        dp_logits_list = [int(v) for v in both["logits_deep"]]
        fm_flat = [int(v) for v in fm_hwc.reshape(-1)]

        golden_meta_words.extend([int(pred), int(exit_flag)] + logits_list)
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
        f.write(f"# EE_THRESHOLD={ee_threshold} FC_SHIFT={FC_SHIFT} FM_DIMS=8x8x32 ISA_V2=1\n")
        for line in golden_lines:
            f.write(line + "\n")

    with open(export_dir / "model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    dashboard_data = {
        "classes": CLASSES,
        "fm_channels": 32,
        "fc_shift": FC_SHIFT,
        "ee_threshold": ee_threshold,
        "clock_hz": CLOCK_HZ_RTL,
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
    print(f"\nExported prog_mem.hex, weights/biases, golden vectors, model_meta.json, and mock_data.json in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
