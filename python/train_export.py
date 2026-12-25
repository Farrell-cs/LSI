import argparse
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch import nn

CLASSES = ["cat", "dog", "deer", "horse"]
CIFAR_CLASS_IDS = [3, 5, 4, 7]
STL10_CLASS_IDS = [3, 5, 4, 6]

SEED = 42
FC_SHIFT = 5
DEFAULT_CAM_SHIFT_DELTA = 2
CLOCK_HZ_RTL = 140_000_000
FAST_CYCLES_RTL = 100343
DEEP_CYCLES_RTL = 170424
TTA_CYCLES_RTL = 330449

OP_HALT = 0
OP_CONV3X3 = 1
OP_DW3X3 = 2
OP_PW1X1 = 3
OP_GAP_FC = 4
OP_BRANCH_EE = 5
OP_RES_ADD = 6
OP_ECA = 7


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_isa_instr(
    opcode, src_sel=0, dst_sel=0, pool_en=0, in_w=0, in_h=0,
    in_ch=0, out_ch=0, shift=0, w_base=0, b_base=0, relu_en=0,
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
        return torch.clamp(torch.round(w / scale), -127, 127) * scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class FakeQuantActReLUSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.save_for_backward(x, scale)
        return torch.clamp(torch.round(F.relu(x) / scale), 0, 127) * scale

    @staticmethod
    def backward(ctx, grad_output):
        x, scale = ctx.saved_tensors
        mask = (x > 0.0) & (x <= 127.0 * scale)
        return grad_output * mask.to(grad_output.dtype), None


class FakeQuantActSignedSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.save_for_backward(x, scale)
        return torch.clamp(torch.round(x / scale), -128, 127) * scale

    @staticmethod
    def backward(ctx, grad_output):
        x, scale = ctx.saved_tensors
        mask = (x >= -128.0 * scale) & (x <= 127.0 * scale)
        return grad_output * mask.to(grad_output.dtype), None


class FakeQuantBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b, acc_scale):
        return torch.round(b / acc_scale) * acc_scale

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


class FakeQuantGAPFloor(torch.autograd.Function):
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
    def __init__(self, in_ch, out_ch, kernel_size=3, groups=1, pool=False, relu_en=True):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = 1 if kernel_size == 3 else 0
        self.groups = groups
        self.pool = pool
        self.relu_en = relu_en
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=kernel_size, stride=1,
            padding=self.padding, groups=groups, bias=True,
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
        return w * scale.view(-1, 1, 1, 1), (b - mean) * scale + beta

    def calibrate_power2_scales(self, cur_in_scale, act_samples, forced_act_scale=None):
        with torch.no_grad():
            self.in_scale.fill_(float(cur_in_scale))
            w_f, _ = self.fold_bn()
            w_max = float(w_f.abs().max().item())
            w_exp = math.ceil(math.log2(max(w_max / 127.0, 1e-6)))
            self.w_scale.fill_(2.0 ** w_exp)

            if forced_act_scale is not None:
                a_exp = round(math.log2(forced_act_scale))
            else:
                flat = act_samples.reshape(-1)
                if flat.numel() > 1_000_000:
                    stride = max(1, flat.numel() // 1_000_000)
                    flat = flat[::stride]
                if self.relu_en:
                    a_ref = float(torch.quantile(flat.float(), 0.9995).item()) if flat.numel() > 1000 else float(flat.max().item())
                else:
                    a_ref = float(torch.quantile(flat.abs().float(), 0.9995).item()) if flat.numel() > 1000 else float(flat.abs().max().item())
                a_exp = math.ceil(math.log2(max(a_ref / 127.0, 1e-6)))

            min_a_exp = round(math.log2(cur_in_scale * (2.0 ** w_exp)))
            self.act_scale.fill_(2.0 ** max(a_exp, min_a_exp))

    def forward(self, x):
        if not self.qat_enabled:
            y = self.bn(self.conv(x))
            if self.relu_en:
                y = F.relu(y)
        else:
            w_f, b_f = self.fold_bn()
            wq = FakeQuantWeight.apply(w_f, self.w_scale)
            bq = FakeQuantBias.apply(b_f, self.in_scale * self.w_scale)
            y = F.conv2d(x, wq, bq, stride=1, padding=self.padding, groups=self.groups)
            if self.relu_en:
                y = FakeQuantActReLUSTE.apply(y, self.act_scale)
            else:
                y = FakeQuantActSignedSTE.apply(y, self.act_scale)
        if self.pool:
            y = F.max_pool2d(y, kernel_size=2, stride=2)
        return y


class QATECA1D(nn.Module):
    """Lightweight k=3 1D Efficient Channel Attention with hard-sigmoid gate for 64-ch ablation."""
    def __init__(self, channels=64, k=3):
        super().__init__()
        self.channels = channels
        self.k = k
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=True)
        self.qat_enabled = False
        self.register_buffer("in_scale", torch.tensor(1.0 / 32.0))
        self.register_buffer("w_scale", torch.tensor(1.0 / 64.0))
        self.register_buffer("gate_scale", torch.tensor(1.0 / 128.0))

    def calibrate_scale(self, cur_in_scale):
        with torch.no_grad():
            self.in_scale.fill_(float(cur_in_scale))
            w_eff = self.conv.weight / 6.0
            w_max = float(w_eff.abs().max().item())
            w_exp = math.ceil(math.log2(max(w_max / 127.0, 1e-6)))
            min_exp = round(math.log2((1.0 / 128.0) / cur_in_scale))
            self.w_scale.fill_(2.0 ** min(w_exp, min_exp))

    def forward(self, x):
        if not self.qat_enabled:
            gap = x.mean(dim=(2, 3))
            y = self.conv(gap.unsqueeze(1)).squeeze(1)
            gate = torch.clamp((y + 3.0) / 6.0, 0.0, 1.0)
            return x * gate.unsqueeze(-1).unsqueeze(-1)
        gap = FakeQuantGAPFloor.apply(x, self.in_scale)
        w_eff = self.conv.weight / 6.0
        b_eff = self.conv.bias / 6.0
        wq = FakeQuantWeight.apply(w_eff, self.w_scale)
        bq = FakeQuantBias.apply(b_eff, self.in_scale * self.w_scale)
        y = F.conv1d(gap.unsqueeze(1), wq, bq, padding=self.k // 2).squeeze(1)
        gate = FakeQuantActReLUSTE.apply(y + 0.5, self.gate_scale)
        return FakeQuantActReLUSTE.apply(x * gate.unsqueeze(-1).unsqueeze(-1), self.in_scale)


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
        bq = FakeQuantBias.apply(self.fc.bias, self.in_scale * self.w_scale)
        return F.linear(x, wq, bq)


# v4-Phase2 Scaled MobileNetV2-IRB + Early-Exit topology:
# 17 active instructions (PC=0..16), 3,673 weight words (114.78 KB conv + 512 B FC), 1,184 biases
CONV_SPECS = [
    # (name, opcode, in_w, in_h, in_ch, out_ch, kernel, groups, pool, relu_en, src_sel, dst_sel)
    ("conv1",   OP_CONV3X3, 32, 32,   3,  32, 3,   1, True,  True,  0, 0),  # PC=0: img -> fm_a
    ("conv2",   OP_CONV3X3, 16, 16,  32,  64, 3,   1, True,  True,  1, 1),  # PC=1: fm_a -> fm_b
    ("conv3",   OP_CONV3X3,  8,  8,  64,  64, 3,   1, False, True,  2, 0),  # PC=2: fm_b -> fm_a
    # PC=3: GAP_FC (EE on fm_a), PC=4: BRANCH_EE -> PC=16 (HALT)
    # PC=5: OP_RES_ADD SAVE fm_a -> fm_skip
    ("irb1_e",  OP_PW1X1,    8,  8,  64, 192, 1,   1, False, True,  1, 1),  # PC=6: fm_a -> fm_b
    ("irb1_d",  OP_DW3X3,    8,  8, 192, 192, 3, 192, False, True,  2, 0),  # PC=7: fm_b -> fm_a
    ("irb1_p",  OP_PW1X1,    8,  8, 192,  64, 1,   1, False, False, 1, 1),  # PC=8: fm_a -> fm_b (signed linear)
    # PC=9: OP_RES_ADD ADD ReLU(fm_skip + fm_b) -> fm_a  +  PC=10: OP_RES_ADD SAVE fm_a -> fm_skip
    ("irb2_e",  OP_PW1X1,    8,  8,  64, 256, 1,   1, False, True,  1, 1),  # PC=11: fm_a -> fm_b
    ("irb2_d",  OP_DW3X3,    8,  8, 256, 256, 3, 256, False, True,  2, 0),  # PC=12: fm_b -> fm_a
    ("irb2_p",  OP_PW1X1,    8,  8, 256,  64, 1,   1, False, False, 1, 1),  # PC=13: fm_a -> fm_b (signed linear)
    # PC=14: OP_RES_ADD ADD ReLU(fm_skip + fm_b) -> fm_a
    # PC=15: GAP_FC (Deep on fm_a)
    # PC=16: HALT
]


class EarlyExitMobileNetV2(nn.Module):
    """
    Phase 2 Scaled 64-ch MobileNetV2-IRB Early-Exit CNN with unified 8x8x64 CAM.
    Conv weights: 3,673 x 256b words (117,536 B = 114.78 KB), 1,184 conv biases, 512 B FC weights.
    """
    def __init__(self, use_eca=False):
        super().__init__()
        self.use_eca = use_eca
        self.conv1 = QATConvBlock(3, 32, kernel_size=3, groups=1, pool=True, relu_en=True)
        self.conv2 = QATConvBlock(32, 64, kernel_size=3, groups=1, pool=True, relu_en=True)
        self.conv3 = QATConvBlock(64, 64, kernel_size=3, groups=1, pool=False, relu_en=True)
        self.drop_ee = nn.Dropout(0.0)
        self.fc_ee = QATLinear(64, 4)

        self.irb1_e = QATConvBlock(64, 192, kernel_size=1, groups=1, pool=False, relu_en=True)
        self.irb1_d = QATConvBlock(192, 192, kernel_size=3, groups=192, pool=False, relu_en=True)
        self.irb1_p = QATConvBlock(192, 64, kernel_size=1, groups=1, pool=False, relu_en=False)

        self.irb2_e = QATConvBlock(64, 256, kernel_size=1, groups=1, pool=False, relu_en=True)
        self.irb2_d = QATConvBlock(256, 256, kernel_size=3, groups=256, pool=False, relu_en=True)
        self.irb2_p = QATConvBlock(256, 64, kernel_size=1, groups=1, pool=False, relu_en=False)

        if self.use_eca:
            self.eca1 = QATECA1D(64, k=3)
            self.eca2 = QATECA1D(64, k=3)
        else:
            self.eca1 = None
            self.eca2 = None

        self.drop_deep = nn.Dropout(0.05)
        self.fc_deep = QATLinear(64, 4)
        self.qat_enabled = False
        self.register_buffer("res1_scale", torch.tensor(1.0 / 32.0))
        self.register_buffer("res2_scale", torch.tensor(1.0 / 32.0))

    def conv_modules(self):
        return [getattr(self, spec[0]) for spec in CONV_SPECS]

    def enable_qat(self, enabled=True):
        self.qat_enabled = enabled
        mods = self.conv_modules() + [self.fc_ee, self.fc_deep]
        if self.use_eca:
            mods += [self.eca1, self.eca2]
        for m in mods:
            m.qat_enabled = enabled

    def forward(self, x, return_acts=False):
        f1 = self.conv1(x)
        h = self.conv2(f1)
        fm_ee = self.conv3(h)
        gap_ee = FakeQuantGAPFloor.apply(fm_ee, self.conv3.act_scale) if self.qat_enabled else fm_ee.mean(dim=(2, 3))
        logits_ee = self.fc_ee(self.drop_ee(gap_ee))

        # IRB-1: ReLU(skip + proj) -> [0..127]
        e1 = self.irb1_e(fm_ee)
        d1 = self.irb1_d(e1)
        p1 = self.irb1_p(d1)
        if self.qat_enabled:
            res1 = FakeQuantActReLUSTE.apply(fm_ee + p1, self.res1_scale)
        else:
            res1 = F.relu(fm_ee + p1)
        if self.use_eca:
            res1 = self.eca1(res1)

        # IRB-2: ReLU(res1 + proj) -> [0..127]
        e2 = self.irb2_e(res1)
        d2 = self.irb2_d(e2)
        p2 = self.irb2_p(d2)
        if self.qat_enabled:
            fm_deep = FakeQuantActReLUSTE.apply(res1 + p2, self.res2_scale)
        else:
            fm_deep = F.relu(res1 + p2)
        if self.use_eca:
            fm_deep = self.eca2(fm_deep)

        gap_deep = FakeQuantGAPFloor.apply(fm_deep, self.res2_scale) if self.qat_enabled else fm_deep.mean(dim=(2, 3))
        logits_deep = self.fc_deep(self.drop_deep(gap_deep))

        if return_acts:
            return logits_ee, logits_deep, fm_ee, fm_deep, [f1, h, fm_ee, e1, d1, res1, e2, d2, fm_deep]
        return logits_ee, logits_deep, fm_ee, fm_deep


class ModelEMA:
    def __init__(self, model, decay=0.992):
        self.ema = deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k], alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def cross_layer_equalize(model):
    pairs = [(model.irb1_d, model.irb1_p), (model.irb2_d, model.irb2_p)]
    with torch.no_grad():
        for dw, pw in pairs:
            w_dw, _ = dw.fold_bn()
            w_pw, _ = pw.fold_bn()
            r_dw = w_dw.abs().amax(dim=(1, 2, 3)).clamp(min=1e-4)
            r_pw = w_pw.abs().amax(dim=(0, 2, 3)).clamp(min=1e-4)
            s = torch.sqrt(r_pw / r_dw).clamp(0.25, 4.0)
            dw.bn.weight.mul_(s)
            dw.bn.bias.mul_(s)
            pw.conv.weight.div_(s.view(1, -1, 1, 1))


def load_public_datasets(data_dir: Path):
    raw_c_tr = torchvision.datasets.CIFAR10(root=str(data_dir), train=True, download=False)
    raw_c_te = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=False)
    c_map = {cid: i for i, cid in enumerate(CIFAR_CLASS_IDS)}

    c_tr_idx = [i for i, y in enumerate(raw_c_tr.targets) if y in c_map]
    c_te_idx = [i for i, y in enumerate(raw_c_te.targets) if y in c_map]
    c_tr_x = raw_c_tr.data[c_tr_idx]
    c_tr_y = np.array([c_map[raw_c_tr.targets[i]] for i in c_tr_idx], dtype=np.int64)
    c_te_x = raw_c_te.data[c_te_idx]
    c_te_y = np.array([c_map[raw_c_te.targets[i]] for i in c_te_idx], dtype=np.int64)

    stl_npz = np.load(data_dir / "stl10_4class_official.npz")
    s_tr_x, s_tr_y = stl_npz["train_x"], stl_npz["train_y"]
    s_te_x32, s_te_y = stl_npz["test_x32"], stl_npz["test_y"]

    pets_npz = np.load(data_dir / "oxford_pets_trainval_96.npz")
    pets_train = (pets_npz["train_x"], pets_npz["train_y"])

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
    s_tr_x32_cal = np.stack([
        np.asarray(Image.fromarray(im).resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        for im in s_tr_x_s[:600]
    ], axis=0)
    cal_x = np.concatenate([c_tr_x_s[:2400], s_tr_x32_cal], axis=0)

    return (
        (c_tr_x_s, c_tr_y_s), (s_tr_x_s, s_tr_y_s), pets_train, cal_x,
        (c_va_x, c_va_y), (s_va_x32, s_va_y), (c_te_x, c_te_y), (s_te_x32, s_te_y),
    )


def gpu_quantize_input(x_01):
    return torch.clamp(torch.round(x_01 * 255.0) - 128.0, -128.0, 127.0) / 128.0


def gpu_augment_batch(x_01, is_highres=False, strong=True):
    """Vectorized GPU augmentation with anti-aliased real-photo crops (scale_lo=0.58) and mild camera jitter."""
    B, C, _H, _W = x_01.shape
    device = x_01.device

    flip_mask = torch.rand(B, 1, 1, 1, device=device) < 0.5
    x = torch.where(flip_mask, x_01.flip(-1), x_01)

    if is_highres:
        scale_lo = 0.58 if strong else 0.80
        scale = torch.empty(B, device=device).uniform_(scale_lo, 1.0)
        max_shift = (1.0 - scale) * 0.85
        tx = (torch.rand(B, device=device) * 2.0 - 1.0) * max_shift
        ty = (torch.rand(B, device=device) * 2.0 - 1.0) * max_shift
        max_deg = 10.0 if strong else 5.0
        angle = (torch.rand(B, device=device) * 2.0 - 1.0) * (max_deg * math.pi / 180.0)
        ca, sa = torch.cos(angle) * scale, torch.sin(angle) * scale
        theta = torch.zeros(B, 2, 3, device=device)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = ca, -sa, tx
        theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sa, ca, ty
        grid = F.affine_grid(theta, size=(B, C, 64, 64), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False, antialias=True)
    else:
        pad = 4 if strong else 3
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        oy = torch.randint(0, 2 * pad + 1, (B,), device=device)
        ox = torch.randint(0, 2 * pad + 1, (B,), device=device)
        ys = torch.arange(32, device=device).view(1, 32, 1) + oy.view(B, 1, 1)
        xs = torch.arange(32, device=device).view(1, 1, 32) + ox.view(B, 1, 1)
        b_idx = torch.arange(B, device=device).view(B, 1, 1)
        x = x_pad[b_idx, :, ys, xs].permute(0, 3, 1, 2).contiguous()

    b_jit = (0.14 if is_highres else 0.06) if strong else 0.06
    c_jit = (0.14 if is_highres else 0.06) if strong else 0.06
    s_jit = (0.12 if is_highres else 0.05) if strong else 0.05
    if strong and is_highres:
        gamma = torch.empty(B, 1, 1, 1, device=device).uniform_(0.88, 1.14)
        x = torch.clamp(x, 1e-4, 1.0).pow(gamma)
    x = x * torch.empty(B, 1, 1, 1, device=device).uniform_(1.0 - b_jit, 1.0 + b_jit)
    mean_img = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean_img) * torch.empty(B, 1, 1, 1, device=device).uniform_(1.0 - c_jit, 1.0 + c_jit) + mean_img
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = (x - gray) * torch.empty(B, 1, 1, 1, device=device).uniform_(1.0 - s_jit, 1.0 + s_jit) + gray

    x = gpu_quantize_input(torch.clamp(x, 0.0, 1.0))

    if strong:
        erase_mask = torch.rand(B, device=device) < 0.15
        if erase_mask.any():
            eh = torch.randint(4, 9, (B,), device=device)
            ew = torch.randint(4, 9, (B,), device=device)
            ey = torch.randint(0, 24, (B,), device=device)
            ex = torch.randint(0, 24, (B,), device=device)
            yy = torch.arange(32, device=device).view(1, 32, 1)
            xx = torch.arange(32, device=device).view(1, 1, 32)
            box = (
                (yy >= ey.view(B, 1, 1)) & (yy < (ey + eh).view(B, 1, 1))
                & (xx >= ex.view(B, 1, 1)) & (xx < (ex + ew).view(B, 1, 1))
                & erase_mask.view(B, 1, 1)
            )
            x = x.masked_fill(box.unsqueeze(1), 0.0)
    return x


def apply_mixup_cutmix(x, y, mixup_prob=0.20, cutmix_prob=0.15, mixup_alpha=0.20, cutmix_alpha=0.30, t_logits=None):
    r = torch.rand(1, device=x.device).item()
    if r < mixup_prob:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        perm = torch.randperm(x.size(0), device=x.device)
        x_m = lam * x + (1.0 - lam) * x[perm]
        t_b = t_logits[perm] if t_logits is not None else None
        return x_m, y, y[perm], t_logits, t_b, lam, True
    if r < mixup_prob + cutmix_prob:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        perm = torch.randperm(x.size(0), device=x.device)
        _, _, H, W = x.shape
        cut_rat = math.sqrt(max(1e-6, 1.0 - lam))
        cut_w = max(1, int(W * cut_rat))
        cut_h = max(1, int(H * cut_rat))
        cx = int(torch.randint(0, W, (1,), device=x.device).item())
        cy = int(torch.randint(0, H, (1,), device=x.device).item())
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(W, cx + cut_w // 2)
        y2 = min(H, cy + cut_h // 2)
        x_m = x.clone()
        x_m[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam_adj = 1.0 - float((x2 - x1) * (y2 - y1)) / float(W * H)
        t_b = t_logits[perm] if t_logits is not None else None
        return x_m, y, y[perm], t_logits, t_b, lam_adj, True
    return x, y, y, t_logits, t_logits, 1.0, False


def load_teacher_model(teacher_ckpt: Path, device: torch.device):
    if teacher_ckpt.exists():
        ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            arch = ckpt.get("arch", "convnext_tiny")
            img_size = int(ckpt.get("img_size", 128))
            sd = ckpt["state_dict"]
        else:
            arch = "resnet18"
            img_size = 128
            sd = ckpt
    else:
        raise FileNotFoundError(f"Teacher checkpoint not found: {teacher_ckpt}")

    if arch == "convnext_tiny":
        teacher = torchvision.models.convnext_tiny(weights=None)
        teacher.classifier[2] = nn.Linear(teacher.classifier[2].in_features, 4)
    elif arch == "resnet34":
        teacher = torchvision.models.resnet34(weights=None)
        teacher.fc = nn.Linear(teacher.fc.in_features, 4)
    elif arch == "resnet18":
        teacher = torchvision.models.resnet18(weights=None)
        teacher.fc = nn.Linear(teacher.fc.in_features, 4)
    else:
        raise ValueError(f"Unknown teacher arch: {arch}")

    teacher.load_state_dict(sd)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, arch, img_size


def teacher_forward_from_student_input(teacher, x_q, img_size=128):
    x_01 = torch.clamp((x_q * 128.0 + 128.0) / 255.0, 0.0, 1.0)
    x_up = F.interpolate(x_01, size=(img_size, img_size), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x_q.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x_q.device).view(1, 3, 1, 1)
    return teacher((x_up - mean) / std)


def kd_loss(student_logits, teacher_logits, temp=3.0):
    return F.kl_div(
        F.log_softmax(student_logits / temp, dim=1),
        F.softmax(teacher_logits.detach() / temp, dim=1),
        reduction="batchmean",
    ) * (temp * temp)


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


def extract_integer_params(model):
    layers = {}

    def pack_conv(block, in_scale):
        with torch.no_grad():
            w_f, b_f = block.fold_bn()
            w_s = float(block.w_scale.item())
            a_s = float(block.act_scale.item())
            w_q = torch.clamp(torch.round(w_f / w_s), -127, 127).to(torch.int8).cpu().numpy()
            acc_scale = in_scale * w_s
            b_q = torch.round(b_f / acc_scale).to(torch.int32).cpu().numpy()
            shift = round(math.log2(a_s / acc_scale))
            assert 0 <= shift <= 31, f"Shift={shift} out of 5-bit range [0..31]"
            return {"w": w_q, "b": b_q, "shift": shift, "in_scale": in_scale, "w_scale": w_s, "out_scale": a_s}

    def pack_fc(fc_mod, in_scale, fc_shift):
        with torch.no_grad():
            w_s = float(fc_mod.w_scale.item())
            w_q = torch.clamp(torch.round(fc_mod.fc.weight / w_s), -127, 127).to(torch.int8).cpu().numpy()
            acc_scale = in_scale * w_s
            b_q = torch.round(fc_mod.fc.bias / acc_scale).to(torch.int32).cpu().numpy()
            return {"w": w_q, "b": b_q, "shift": int(fc_shift), "in_scale": in_scale, "w_scale": w_s}

    def pack_eca(eca_mod, in_scale):
        with torch.no_grad():
            w_s = float(eca_mod.w_scale.item())
            g_s = float(eca_mod.gate_scale.item())
            w_eff = eca_mod.conv.weight / 6.0
            b_eff = eca_mod.conv.bias / 6.0
            w_q = torch.clamp(torch.round(w_eff / w_s), -127, 127).to(torch.int8).cpu().numpy().reshape(-1)
            acc_scale = in_scale * w_s
            b_q = torch.round(b_eff / acc_scale).to(torch.int32).cpu().numpy().reshape(-1)
            shift = round(math.log2(g_s / acc_scale))
            assert 0 <= shift <= 31, f"ECA shift={shift} out of range"
            return {"w": w_q, "b": b_q, "shift": shift, "in_scale": in_scale, "w_scale": w_s}

    layers["conv1"] = pack_conv(model.conv1, 1.0 / 128.0)
    layers["conv2"] = pack_conv(model.conv2, layers["conv1"]["out_scale"])
    layers["conv3"] = pack_conv(model.conv3, layers["conv2"]["out_scale"])
    layers["fc_ee"] = pack_fc(model.fc_ee, layers["conv3"]["out_scale"], FC_SHIFT)

    layers["irb1_e"] = pack_conv(model.irb1_e, layers["conv3"]["out_scale"])
    layers["irb1_d"] = pack_conv(model.irb1_d, layers["irb1_e"]["out_scale"])
    layers["irb1_p"] = pack_conv(model.irb1_p, layers["irb1_d"]["out_scale"])
    assert abs(layers["irb1_p"]["out_scale"] - layers["conv3"]["out_scale"]) < 1e-12

    layers["irb2_e"] = pack_conv(model.irb2_e, layers["conv3"]["out_scale"])
    layers["irb2_d"] = pack_conv(model.irb2_d, layers["irb2_e"]["out_scale"])
    layers["irb2_p"] = pack_conv(model.irb2_p, layers["irb2_d"]["out_scale"])
    assert abs(layers["irb2_p"]["out_scale"] - layers["conv3"]["out_scale"]) < 1e-12

    if getattr(model, "use_eca", False):
        layers["eca1"] = pack_eca(model.eca1, layers["conv3"]["out_scale"])
        layers["eca2"] = pack_eca(model.eca2, layers["conv3"]["out_scale"])

    layers["fc_deep"] = pack_fc(model.fc_deep, layers["conv3"]["out_scale"], FC_SHIFT)
    layers["use_eca"] = bool(getattr(model, "use_eca", False))
    return layers


def conv2d_int_hw(x, w, b, shift, opcode, pool=False, relu_en=True):
    c_in, h_in, w_in = x.shape
    c_out = w.shape[0]
    w64, b64 = w.astype(np.int64), b.astype(np.int64)
    out = np.zeros((c_out, h_in, w_in), dtype=np.int8)

    if opcode == OP_CONV3X3:
        x_pad = np.pad(x.astype(np.int64), ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0)
        for oy in range(h_in):
            for ox in range(w_in):
                acc = np.tensordot(w64, x_pad[:, oy:oy + 3, ox:ox + 3], axes=([1, 2, 3], [0, 1, 2])) + b64
                if relu_en:
                    acc = np.maximum(acc, 0)
                rq = round_shift_right_np(acc, shift)
                out[:, oy, ox] = np.clip(rq, 0 if relu_en else -128, 127).astype(np.int8)
    elif opcode == OP_DW3X3:
        x_pad = np.pad(x.astype(np.int64), ((0, 0), (1, 1), (1, 1)), mode="constant", constant_values=0)
        w_dw = w64[:, 0, :, :]
        for oy in range(h_in):
            for ox in range(w_in):
                acc = (w_dw * x_pad[:, oy:oy + 3, ox:ox + 3]).sum(axis=(1, 2)) + b64
                if relu_en:
                    acc = np.maximum(acc, 0)
                rq = round_shift_right_np(acc, shift)
                out[:, oy, ox] = np.clip(rq, 0 if relu_en else -128, 127).astype(np.int8)
    elif opcode == OP_PW1X1:
        acc = (w64[:, :, 0, 0] @ x.astype(np.int64).reshape(c_in, h_in * w_in)) + b64[:, None]
        if relu_en:
            acc = np.maximum(acc, 0)
        rq = round_shift_right_np(acc, shift)
        out = np.clip(rq, 0 if relu_en else -128, 127).astype(np.int8).reshape(c_out, h_in, w_in)

    if pool:
        ph, pw = h_in // 2, w_in // 2
        pooled = np.zeros((c_out, ph, pw), dtype=np.int8)
        for py in range(ph):
            for px in range(pw):
                pooled[:, py, px] = out[:, 2 * py:2 * py + 2, 2 * px:2 * px + 2].max(axis=(1, 2))
        return pooled
    return out


def eca_int_hw(fm, eca_params):
    gap = fm.astype(np.int64).sum(axis=(1, 2)) >> 6
    gap_pad = np.pad(gap, (1, 1), mode="constant", constant_values=0)
    w = eca_params["w"].astype(np.int64)
    b = int(eca_params["b"][0])
    s = int(eca_params["shift"])
    acc = np.array([
        gap_pad[c] * w[0] + gap_pad[c + 1] * w[1] + gap_pad[c + 2] * w[2] + b
        for c in range(len(gap))
    ], dtype=np.int64)
    gate = np.clip(round_shift_right_np(acc, s) + 64, 0, 127)
    out = (fm.astype(np.int64) * gate[:, None, None] + 64) >> 7
    return np.clip(out, 0, 127).astype(np.int8)


def gap_fc_int_hw(fm, w, b, shift):
    gap = fm.astype(np.int64).sum(axis=(1, 2)) >> 6
    acc = (w.astype(np.int64) @ gap) + b.astype(np.int64)
    logits = np.clip(round_shift_right_np(acc, shift), -32768, 32767).astype(np.int16)
    return gap.astype(np.int8), logits


def top2_margin(logits):
    vals = [int(v) for v in logits]
    top1_v, top1_i, top2_v = vals[0], 0, -32768
    for i in range(1, 4):
        if vals[i] > top1_v:
            top2_v, top1_v, top1_i = top1_v, vals[i], i
        elif vals[i] > top2_v:
            top2_v = vals[i]
    return top1_i, top1_v - top2_v


def compute_hw_cam_bbox(fm_chw, fc_w, pred_class, cam_shift):
    """Exact bit-exact on-chip CAM (uint8 8x8) and 4-byte BBox [x0, y0, x1, y1] matching early_exit_head.v."""
    acc = np.tensordot(fc_w[pred_class].astype(np.int64), fm_chw.astype(np.int64), axes=([0], [0]))
    rq = round_shift_right_np(acc, cam_shift)
    cam = np.clip(rq, 0, 255).astype(np.uint8)
    cam_max = int(cam.max())
    if cam_max == 0:
        return cam, [0, 0, 0, 0]
    thr = cam_max >> 1
    ys, xs = np.where(cam >= thr)
    return cam, [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def infer_int_hw_single_pass(img_chw_i8, params):
    f1 = conv2d_int_hw(img_chw_i8, params["conv1"]["w"], params["conv1"]["b"], params["conv1"]["shift"], OP_CONV3X3, pool=True, relu_en=True)
    f2 = conv2d_int_hw(f1, params["conv2"]["w"], params["conv2"]["b"], params["conv2"]["shift"], OP_CONV3X3, pool=True, relu_en=True)
    fm_ee = conv2d_int_hw(f2, params["conv3"]["w"], params["conv3"]["b"], params["conv3"]["shift"], OP_CONV3X3, pool=False, relu_en=True)
    _, logits_ee = gap_fc_int_hw(fm_ee, params["fc_ee"]["w"], params["fc_ee"]["b"], params["fc_ee"]["shift"])
    pred_ee, margin_ee = top2_margin(logits_ee)

    e1 = conv2d_int_hw(fm_ee, params["irb1_e"]["w"], params["irb1_e"]["b"], params["irb1_e"]["shift"], OP_PW1X1, pool=False, relu_en=True)
    d1 = conv2d_int_hw(e1, params["irb1_d"]["w"], params["irb1_d"]["b"], params["irb1_d"]["shift"], OP_DW3X3, pool=False, relu_en=True)
    p1 = conv2d_int_hw(d1, params["irb1_p"]["w"], params["irb1_p"]["b"], params["irb1_p"]["shift"], OP_PW1X1, pool=False, relu_en=False)
    res1 = np.clip(np.maximum(fm_ee.astype(np.int16) + p1.astype(np.int16), 0), 0, 127).astype(np.int8)
    if params.get("use_eca", False):
        res1 = eca_int_hw(res1, params["eca1"])

    e2 = conv2d_int_hw(res1, params["irb2_e"]["w"], params["irb2_e"]["b"], params["irb2_e"]["shift"], OP_PW1X1, pool=False, relu_en=True)
    d2 = conv2d_int_hw(e2, params["irb2_d"]["w"], params["irb2_d"]["b"], params["irb2_d"]["shift"], OP_DW3X3, pool=False, relu_en=True)
    p2 = conv2d_int_hw(d2, params["irb2_p"]["w"], params["irb2_p"]["b"], params["irb2_p"]["shift"], OP_PW1X1, pool=False, relu_en=False)
    fm_deep = np.clip(np.maximum(res1.astype(np.int16) + p2.astype(np.int16), 0), 0, 127).astype(np.int8)
    if params.get("use_eca", False):
        fm_deep = eca_int_hw(fm_deep, params["eca2"])

    _, logits_deep = gap_fc_int_hw(fm_deep, params["fc_deep"]["w"], params["fc_deep"]["b"], params["fc_deep"]["shift"])
    pred_deep, margin_deep = top2_margin(logits_deep)
    return {
        "pred_ee": pred_ee, "margin_ee": margin_ee, "logits_ee": logits_ee, "fm_ee": fm_ee,
        "pred_deep": pred_deep, "margin_deep": margin_deep, "logits_deep": logits_deep, "fm_deep": fm_deep,
    }


def eval_int_batched_exact(images_hwc_u8, labels, params, device, batch_size=256, measure_sparsity=False, hflip=False):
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

    def run_eca_exact(fm_i64, name):
        gap = fm_i64.sum(dim=(2, 3)) >> 6
        w = torch.from_numpy(params[name]["w"].astype(np.float64)).view(1, 1, 3).to(device)
        b = torch.from_numpy(params[name]["b"].astype(np.float64)).to(device)
        shift = params[name]["shift"]
        acc = torch.round(F.conv1d(gap.unsqueeze(1).to(torch.float64), w, b, padding=1)).squeeze(1).to(torch.int64)
        if shift > 0:
            acc = (acc + (1 << (shift - 1))) >> shift
        gate = torch.clamp(acc + 64, 0, 127).unsqueeze(-1).unsqueeze(-1)
        out = (fm_i64 * gate + 64) >> 7
        return torch.clamp(out, 0, 127)

    def run_gap_fc_exact(fm_i64, name):
        gap = fm_i64.sum(dim=(2, 3)) >> 6
        w = torch.from_numpy(params[name]["w"].astype(np.float64)).to(device)
        b = torch.from_numpy(params[name]["b"].astype(np.int64)).to(device)
        shift = params[name]["shift"]
        acc = torch.round(gap.to(torch.float64) @ w.t()).to(torch.int64) + b.unsqueeze(0)
        if shift > 0:
            acc = (acc + (1 << (shift - 1))) >> shift
        return torch.clamp(acc, -32768, 32767).to(torch.int16).cpu().numpy()

    all_ee, all_dp = [], []
    zero_counts = {spec[0]: 0 for spec in CONV_SPECS}
    elem_counts = {spec[0]: 0 for spec in CONV_SPECS}
    n = len(labels)
    use_eca = params.get("use_eca", False)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_u8 = images_hwc_u8[start:start + batch_size]
            if hflip:
                batch_u8 = batch_u8[:, :, ::-1, :]
            x = torch.from_numpy((batch_u8.astype(np.int32) - 128).transpose(0, 3, 1, 2).astype(np.int64)).to(device)

            def track(k, t):
                if measure_sparsity:
                    zero_counts[k] += int((t == 0).sum().item())
                    elem_counts[k] += int(t.numel())

            track("conv1", x)
            f1 = run_conv_exact(x, "conv1", 3, 1, True, True)
            track("conv2", f1)
            f2 = run_conv_exact(f1, "conv2", 3, 1, True, True)
            track("conv3", f2)
            fm_ee = run_conv_exact(f2, "conv3", 3, 1, False, True)

            track("irb1_e", fm_ee)
            e1 = run_conv_exact(fm_ee, "irb1_e", 1, 1, False, True)
            track("irb1_d", e1)
            d1 = run_conv_exact(e1, "irb1_d", 3, 192, False, True)
            track("irb1_p", d1)
            p1 = run_conv_exact(d1, "irb1_p", 1, 1, False, False)
            res1 = torch.clamp(fm_ee + p1, 0, 127)
            if use_eca:
                res1 = run_eca_exact(res1, "eca1")

            track("irb2_e", res1)
            e2 = run_conv_exact(res1, "irb2_e", 1, 1, False, True)
            track("irb2_d", e2)
            d2 = run_conv_exact(e2, "irb2_d", 3, 256, False, True)
            track("irb2_p", d2)
            p2 = run_conv_exact(d2, "irb2_p", 1, 1, False, False)
            fm_deep = torch.clamp(res1 + p2, 0, 127)
            if use_eca:
                fm_deep = run_eca_exact(fm_deep, "eca2")

            all_ee.append(run_gap_fc_exact(fm_ee, "fc_ee"))
            all_dp.append(run_gap_fc_exact(fm_deep, "fc_deep"))

    ee_logits = np.concatenate(all_ee, axis=0)
    dp_logits = np.concatenate(all_dp, axis=0)
    ee_preds = np.zeros(n, dtype=np.int64)
    ee_margins = np.zeros(n, dtype=np.int64)
    dp_preds = np.zeros(n, dtype=np.int64)
    dp_margins = np.zeros(n, dtype=np.int64)
    for i in range(n):
        ee_preds[i], ee_margins[i] = top2_margin(ee_logits[i])
        dp_preds[i], dp_margins[i] = top2_margin(dp_logits[i])

    out = {
        "labels": labels, "ee_logits": ee_logits, "dp_logits": dp_logits,
        "ee_preds": ee_preds, "ee_margins": ee_margins, "dp_preds": dp_preds, "dp_margins": dp_margins,
    }
    if measure_sparsity:
        out["input_zero_pct"] = {k: round(100.0 * zero_counts[k] / max(1, elem_counts[k]), 2) for k in zero_counts}
    return out


def summarize_3tier(ev0, ev_flip, ee_thr, tta_thr):
    """Exact 3-Tier Anytime evaluation matching RTL (Pass 0 EE -> Pass 0 Deep -> Pass 1 H-Flip TTA)."""
    y = ev0["labels"]
    n = len(y)
    take_ee = ev0["ee_margins"] >= ee_thr
    need_tta = (~take_ee) & (ev0["dp_margins"] < tta_thr)

    avg_logits = (ev0["dp_logits"].astype(np.int32) + ev_flip["dp_logits"].astype(np.int32)) >> 1
    tta_preds = np.zeros(n, dtype=np.int64)
    for i in range(n):
        tta_preds[i], _ = top2_margin(avg_logits[i])

    comb_no_tta = np.where(take_ee, ev0["ee_preds"], ev0["dp_preds"])
    comb_3tier = np.where(take_ee, ev0["ee_preds"], np.where(need_tta, tta_preds, ev0["dp_preds"]))
    deep_plus_tta = np.where(ev0["dp_margins"] < tta_thr, tta_preds, ev0["dp_preds"])

    return {
        "num_images": int(n),
        "int8_ee_only_acc_pct": round(float((ev0["ee_preds"] == y).mean() * 100.0), 2),
        "int8_deep_only_acc_pct": round(float((ev0["dp_preds"] == y).mean() * 100.0), 2),
        "int8_deep_plus_tta_acc_pct": round(float((deep_plus_tta == y).mean() * 100.0), 2),
        "int8_combined_no_tta_acc_pct": round(float((comb_no_tta == y).mean() * 100.0), 2),
        "int8_combined_acc_pct": round(float((comb_3tier == y).mean() * 100.0), 2),
        "ee_exit_rate_pct": round(float(take_ee.mean() * 100.0), 2),
        "tta_rate_pct": round(float(need_tta.mean() * 100.0), 2),
        "ee_taken_acc_pct": round(float((ev0["ee_preds"][take_ee] == y[take_ee]).mean() * 100.0) if take_ee.any() else 0.0, 2),
        "per_class_combined_acc_pct": [round(float((comb_3tier[y == c] == c).mean() * 100.0), 2) for c in range(4)],
    }


def write_hex_bytes(path, arr_uint8):
    with open(path, "w") as f:
        f.writelines(f"{int(v) & 0xFF:02x}\n" for v in arr_uint8.reshape(-1))


def write_hex_words32(path, arr_int32):
    with open(path, "w") as f:
        f.writelines(f"{int(v) & 0xFFFFFFFF:08x}\n" for v in arr_int32.reshape(-1))


def pack_weights_and_isa_v4(params, out_dir: Path, cam_shift_delta=DEFAULT_CAM_SHIFT_DELTA):
    w_words, b_words, meta, prog_words = [], [], {}, []
    op_names = {
        OP_HALT: "HALT", OP_CONV3X3: "CONV3X3", OP_DW3X3: "DW3X3",
        OP_PW1X1: "PW1X1", OP_GAP_FC: "GAP_FC", OP_BRANCH_EE: "BRANCH_EE",
        OP_RES_ADD: "RES_ADD", OP_ECA: "ECA",
    }
    use_eca = params.get("use_eca", False)
    halt_pc = 18 if use_eca else 16

    for spec in CONV_SPECS:
        name, opcode, in_w, in_h, in_ch, out_ch, _kernel, _groups, pool, relu_en, src_sel, dst_sel = spec
        w, b, shift = params[name]["w"], params[name]["b"], int(params[name]["shift"])
        w_base, b_base = len(w_words), len(b_words)
        assert b_base % 2 == 0, f"{name}: b_base={b_base} must be even for b_base >> 1 ISA encoding"
        if opcode == OP_CONV3X3:
            for tile in range(out_ch // 32):
                for ky in range(3):
                    for kx in range(3):
                        for ic in range(in_ch):
                            w_words.append([int(w[tile * 32 + l, ic, ky, kx]) & 0xFF for l in range(32)])
        elif opcode == OP_DW3X3:
            for tile in range(out_ch // 32):
                for ky in range(3):
                    for kx in range(3):
                        w_words.append([int(w[tile * 32 + l, 0, ky, kx]) & 0xFF for l in range(32)])
        elif opcode == OP_PW1X1:
            for tile in range(out_ch // 32):
                for ic in range(in_ch):
                    w_words.append([int(w[tile * 32 + l, ic, 0, 0]) & 0xFF for l in range(32)])
        for oc in range(out_ch):
            b_words.append(int(b[oc]))

        layer_words = len(w_words) - w_base
        meta[name] = {
            "pc": len(prog_words), "opcode": op_names[opcode], "w_base": w_base, "b_base": b_base,
            "in_w": in_w, "in_h": in_h, "c_in": in_ch, "c_out": out_ch,
            "pool": bool(pool), "relu_en": bool(relu_en), "shift": shift,
            "w_words": layer_words, "weight_bytes": layer_words * 32,
        }
        # Encode b_base >> 1 in ir[10:1] (conv_layer_ctrl uses {b_base, 1'b0}), and 256 -> 8'd0 via & 0xFF
        prog_words.append(encode_isa_instr(
            opcode, src_sel, dst_sel, int(pool), in_w, in_h, in_ch, out_ch, shift, w_base, b_base >> 1, int(relu_en)
        ))

        if name == "conv3":
            # PC=3: GAP_FC(EE on fm_a), PC=4: BRANCH_EE -> HALT, PC=5: RES_ADD SAVE fm_a -> fm_skip
            prog_words.append(encode_isa_instr(OP_GAP_FC, src_sel=1, dst_sel=0, in_w=8, in_h=8, in_ch=64, out_ch=4, shift=FC_SHIFT))
            prog_words.append(encode_isa_instr(OP_BRANCH_EE, b_base=halt_pc))
            prog_words.append(encode_isa_instr(OP_RES_ADD, src_sel=1, in_w=8, in_h=8, in_ch=64, out_ch=64, relu_en=0))
        elif name == "irb1_p":
            # PC=9: RES_ADD ADD ReLU(fm_skip + fm_b) -> fm_a; (optional ECA1); RES_ADD SAVE fm_a -> fm_skip
            prog_words.append(encode_isa_instr(OP_RES_ADD, src_sel=2, dst_sel=0, in_w=8, in_h=8, in_ch=64, out_ch=64, relu_en=1))
            if use_eca:
                prog_words.append(encode_isa_instr(OP_ECA, src_sel=1, dst_sel=0, in_w=8, in_h=8, in_ch=64, out_ch=64, shift=params["eca1"]["shift"]))
            prog_words.append(encode_isa_instr(OP_RES_ADD, src_sel=1, in_w=8, in_h=8, in_ch=64, out_ch=64, relu_en=0))
        elif name == "irb2_p":
            # RES_ADD ADD ReLU(fm_skip + fm_b) -> fm_a; (optional ECA2); GAP_FC(Deep on fm_a); HALT
            prog_words.append(encode_isa_instr(OP_RES_ADD, src_sel=2, dst_sel=0, in_w=8, in_h=8, in_ch=64, out_ch=64, relu_en=1))
            if use_eca:
                prog_words.append(encode_isa_instr(OP_ECA, src_sel=1, dst_sel=0, in_w=8, in_h=8, in_ch=64, out_ch=64, shift=params["eca2"]["shift"]))

    prog_words.append(encode_isa_instr(OP_GAP_FC, src_sel=1, dst_sel=1, in_w=8, in_h=8, in_ch=64, out_ch=4, shift=FC_SHIFT))
    assert len(prog_words) == halt_pc
    while len(prog_words) < 32:
        prog_words.append(encode_isa_instr(OP_HALT))

    assert len(prog_words) == 32 and len(w_words) == 3673 and len(b_words) == 1184, (
        f"Got prog={len(prog_words)}, w={len(w_words)}, b={len(b_words)}"
    )

    with open(out_dir / "prog_mem.hex", "w") as f:
        f.writelines(f"{pw:016x}\n" for pw in prog_words)
    with open(out_dir / "conv_weights.hex", "w") as f:
        f.writelines("".join(f"{lanes[31 - i]:02x}" for i in range(32)) + "\n" for lanes in w_words)
    write_hex_words32(out_dir / "conv_biases.hex", np.array(b_words, dtype=np.int32))
    for name in ["fc_ee", "fc_deep"]:
        write_hex_bytes(out_dir / f"{name}_weights.hex", params[name]["w"].astype(np.int8))
        write_hex_words32(out_dir / f"{name}_biases.hex", params[name]["b"].astype(np.int32))
        meta[name] = {"shift": int(params[name]["shift"]), "in_ch": 64, "out_ch": 4}

    meta.update({
        "isa_version": 4,
        "phase": 2,
        "eca_enabled": bool(use_eca),
        "prog_mem_hex": [f"{pw:016x}" for pw in prog_words],
        "mac_lanes": 32,
        "fm_channels": 64,
        "fc_shift": int(FC_SHIFT),
        "cam_shift_delta": int(cam_shift_delta),
        "cam_shift": int(FC_SHIFT + cam_shift_delta),
        "clock_hz": CLOCK_HZ_RTL,
        "fast_cycles": FAST_CYCLES_RTL,
        "deep_cycles": DEEP_CYCLES_RTL,
        "tta_cycles": TTA_CYCLES_RTL,
        "total_w_words_256b": len(w_words),
        "total_conv_weight_bytes": len(w_words) * 32,
        "total_fc_weight_bytes": 2 * 4 * 64,
        "total_weight_bytes": len(w_words) * 32 + 2 * 4 * 64,
        "total_b_words_32b": len(b_words),
    })
    return meta


def select_validation_thresholds(ev_vc0, ev_vcf, ev_vs0, ev_vsf):
    """Jointly tune (ee_threshold, tta_threshold) strictly on validation splits using H-flip TTA evals."""
    val_margins = np.concatenate([ev_vc0["ee_margins"], ev_vs0["ee_margins"]])
    cand_ee = sorted({int(np.percentile(val_margins, p)) for p in range(25, 80, 2)})
    cand_ee = [t for t in cand_ee if t >= 1]
    if not cand_ee:
        cand_ee = [24]

    best_obj = -1e9
    best_pair = (int(cand_ee[len(cand_ee) // 2]), 48)
    fallback_obj = -1e9
    fallback_pair = best_pair

    for ee_thr in cand_ee:
        deep_margins_val = np.concatenate([
            ev_vc0["dp_margins"][ev_vc0["ee_margins"] < ee_thr],
            ev_vs0["dp_margins"][ev_vs0["ee_margins"] < ee_thr],
        ])
        if len(deep_margins_val) == 0:
            continue
        cand_tta = sorted(set(
            [max(4, int(np.percentile(deep_margins_val, p))) for p in range(20, 70, 5)]
            + [16, 24, 32, 40, 48, 56, 64, 72, 80, 96]
        ))
        for tta_thr in cand_tta:
            mc = summarize_3tier(ev_vc0, ev_vcf, ee_thr, tta_thr)
            ms = summarize_3tier(ev_vs0, ev_vsf, ee_thr, tta_thr)
            avg_exit = 0.5 * (mc["ee_exit_rate_pct"] + ms["ee_exit_rate_pct"])
            avg_tta = 0.5 * (mc["tta_rate_pct"] + ms["tta_rate_pct"])
            acc_obj = 0.45 * mc["int8_combined_acc_pct"] + 0.55 * ms["int8_combined_acc_pct"]
            obj = acc_obj + 0.01 * avg_exit - 0.005 * avg_tta

            if obj > fallback_obj:
                fallback_obj = obj
                fallback_pair = (int(ee_thr), int(tta_thr))
            if 42.0 <= avg_exit <= 51.0 and 18.0 <= avg_tta <= 28.0:
                acc_obj_sel = 0.40 * mc["int8_combined_acc_pct"] + 0.60 * ms["int8_combined_acc_pct"] + 0.005 * avg_exit
                if acc_obj_sel > best_obj:
                    best_obj = acc_obj_sel
                    best_pair = (int(ee_thr), int(tta_thr))

    return best_pair if best_obj > -1e8 else fallback_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-fp32", action="store_true", help="Resume from saved FP32 checkpoint")
    parser.add_argument("--init-fp32", action="store_true", help="Initialize Stage 1 from saved FP32 checkpoint for teacher refinement")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate saved QAT checkpoint and optionally export")
    parser.add_argument("--use-eca", action="store_true", help="Enable k=3 ECA after IRB1 & IRB2")
    parser.add_argument("--teacher-ckpt", type=str, default="python/teacher_phase2.pt")
    parser.add_argument("--kd-cache", type=str, default="", help="Optional precomputed ConvNeXt-Tiny KD cache (.pt)")
    parser.add_argument("--fp-ckpt", type=str, default="python/early_exit_v4_p2_fp32.pt")
    parser.add_argument("--qat-ckpt", type=str, default="python/early_exit_cnn_qat.pt")
    parser.add_argument("--fp-epochs", type=int, default=120)
    parser.add_argument("--qat-epochs", type=int, default=50)
    parser.add_argument("--l1-sparsity", type=float, default=5e-3, help="L1 activation sparsity penalty during QAT")
    parser.add_argument("--cam-shift-delta", type=int, default=DEFAULT_CAM_SHIFT_DELTA)
    parser.add_argument("--no-export", action="store_true", help="Skip overwriting sim/hex and dashboard files")
    parser.add_argument("--save-qat", action="store_true", help="Save QAT checkpoint even when --no-export is set")
    parser.add_argument("--refresh-meta-only", action="store_true", help="Update only model_meta.json and mock_data.json cycle/Pareto fields")
    args = parser.parse_args()

    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "python" / "data"
    export_dir = root / "sim" / "hex"
    teacher_ckpt = root / args.teacher_ckpt
    fp_ckpt = root / args.fp_ckpt
    qat_ckpt = root / args.qat_ckpt

    train_cifar, train_stl, pets_train, cal_x, val_cifar, val_stl, test_cifar, test_stl = load_public_datasets(data_dir)
    c_tr_x = torch.from_numpy(train_cifar[0].transpose(0, 3, 1, 2).copy()).to(device)
    c_tr_y = torch.from_numpy(train_cifar[1].copy()).to(device)
    s_tr_x = torch.from_numpy(train_stl[0].transpose(0, 3, 1, 2).copy()).to(device)
    s_tr_y = torch.from_numpy(train_stl[1].copy()).to(device)
    p_tr_x = torch.from_numpy(pets_train[0].transpose(0, 3, 1, 2).copy()).to(device)
    p_tr_y = torch.from_numpy(pets_train[1].copy()).to(device)
    cal_x_gpu = torch.from_numpy(((cal_x.astype(np.float32) - 128.0) / 128.0).transpose(0, 3, 1, 2).copy()).to(device)

    stl_cls_idx = [torch.where(s_tr_y == c)[0] for c in range(4)]
    pets_cls_idx = [torch.where(p_tr_y == c)[0] for c in range(2)]
    n_c, bs_c, bs_r = len(c_tr_y), 176, 80
    steps_per_epoch = n_c // bs_c

    def sample_real_balanced(strong=True):
        xs_parts, ys_parts = [], []
        per_cls = bs_r // 4  # 20 per class
        for c in range(4):
            if c in (0, 1):
                n_stl = 12
                n_pet = per_cls - n_stl  # 8
                xs_parts.append(s_tr_x[stl_cls_idx[c][torch.randint(0, len(stl_cls_idx[c]), (n_stl,), device=device)]])
                xs_parts.append(p_tr_x[pets_cls_idx[c][torch.randint(0, len(pets_cls_idx[c]), (n_pet,), device=device)]])
            else:
                xs_parts.append(s_tr_x[stl_cls_idx[c][torch.randint(0, len(stl_cls_idx[c]), (per_cls,), device=device)]])
            ys_parts.append(torch.full((per_cls,), c, dtype=torch.long, device=device))
        return gpu_augment_batch(torch.cat(xs_parts, dim=0).float().div_(255.0), is_highres=True, strong=strong), torch.cat(ys_parts, dim=0)

    def iter_gpu_batches(strong=True):
        c_perm = torch.randperm(n_c, device=device)
        for step in range(steps_per_epoch):
            ci = c_perm[step * bs_c:(step + 1) * bs_c]
            xc = gpu_augment_batch(c_tr_x[ci].float().div_(255.0), is_highres=False, strong=strong)
            xr, yr = sample_real_balanced(strong=strong)
            yield torch.cat([xc, xr], dim=0), torch.cat([c_tr_y[ci], yr], dim=0)

    student = EarlyExitMobileNetV2(use_eca=args.use_eca).to(device)
    print(
        f"Model: v4-Phase2 EarlyExitMobileNetV2 (64-ch, use_eca={args.use_eca}, "
        f"114.78 KB conv weights = 3,673w, 1,184 biases), params={sum(p.numel() for p in student.parameters()):,}",
        flush=True,
    )

    if args.eval_only:
        student.load_state_dict(torch.load(qat_ckpt, map_location=device, weights_only=True))
        student.enable_qat(True)
        student.eval()
        params = extract_integer_params(student)
    else:
        kd_cache = None
        if args.kd_cache:
            kd_cache_path = root / args.kd_cache
            if kd_cache_path.exists():
                kd_cache = torch.load(kd_cache_path, map_location="cpu", weights_only=True)
                print(
                    f"Loaded KD Cache ({kd_cache.get('arch', 'teacher')}): "
                    f"strong={len(kd_cache['strong_y'])}, mild={len(kd_cache['mild_y'])} from {kd_cache_path}",
                    flush=True,
                )

        if kd_cache is None:
            # Unconditionally load Phase 2 teacher for Stage 1 and/or Stage 3 QAT KD!
            teacher, t_arch, t_img_size = load_teacher_model(teacher_ckpt, device)
            print(f"Loaded Teacher: {t_arch} (img_size={t_img_size}) from {teacher_ckpt}", flush=True)
        else:
            teacher, t_arch, t_img_size = None, kd_cache.get("arch", "convnext_tiny"), int(kd_cache.get("img_size", 128))

        def iter_cached_batches(strong=True, batch_size=256):
            key = "strong" if strong else "mild"
            xs = kd_cache[f"{key}_x_i8"]
            ys = kd_cache[f"{key}_y"]
            ts = kd_cache[f"{key}_t"]
            n_tot = len(ys)
            perm = torch.randperm(n_tot)
            # Run steps_per_epoch batches per epoch so epoch length matches live training
            n_batches = min(steps_per_epoch, n_tot // batch_size)
            for b_i in range(n_batches):
                idx = perm[b_i * batch_size:(b_i + 1) * batch_size]
                bx = xs[idx].to(device, non_blocking=True).float().div_(128.0)
                by = ys[idx].to(device, non_blocking=True).long()
                bt = ts[idx].to(device, non_blocking=True).float()
                yield bx, by, bt

        if args.resume_fp32 and fp_ckpt.exists():
            print(f"\n[Stage 1] Resuming from saved FP32 checkpoint {fp_ckpt}...", flush=True)
            student.load_state_dict(torch.load(fp_ckpt, map_location=device, weights_only=True))
            c_ee, c_dp = evaluate_fp_or_qat(student, val_cifar[0], val_cifar[1], device)
            s_ee, s_dp = evaluate_fp_or_qat(student, val_stl[0], val_stl[1], device)
            print(f"  Loaded FP32 Val: CIFAR4 EE={c_ee:.2f}% Deep={c_dp:.2f}% | STL10 EE={s_ee:.2f}% Deep={s_dp:.2f}%", flush=True)
        else:
            if args.init_fp32 and fp_ckpt.exists():
                print(f"\n[Stage 1] Initializing from {fp_ckpt} for refinement with {t_arch}...", flush=True)
                student.load_state_dict(torch.load(fp_ckpt, map_location=device, weights_only=True))
            ema = ModelEMA(student, decay=0.992)
            init_lr = 0.015 if (args.init_fp32 and fp_ckpt.exists()) else 0.10
            optimizer = torch.optim.SGD(student.parameters(), lr=init_lr, momentum=0.9, nesterov=True, weight_decay=1.5e-4)

            def lr_lambda(ep):
                if ep < 5:
                    return float(ep + 1) / 5.0
                prog = float(ep - 5) / float(max(1, args.fp_epochs - 5))
                return 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * prog))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

            best_fp_score, best_fp_state = -1.0, None
            print(f"\n[Stage 1] Training FP32 MobileNetV2-IRB ({args.fp_epochs} epochs + {t_arch} KD + MixUp/CutMix + EMA)...", flush=True)
            for ep in range(args.fp_epochs):
                student.train()
                use_mix = ep < int(0.75 * args.fp_epochs)
                use_strong_aug = ep < int(0.85 * args.fp_epochs)
                batch_iter = iter_cached_batches(strong=True) if kd_cache is not None else ((bx, by, None) for bx, by in iter_gpu_batches(strong=use_strong_aug))
                for x, y, cached_t in batch_iter:
                    if use_mix:
                        x_in, y_a, y_b, t_a, t_b, lam, is_mixed = apply_mixup_cutmix(x, y, mixup_prob=0.15, cutmix_prob=0.10, t_logits=cached_t)
                    else:
                        x_in, y_a, y_b, t_a, t_b, lam, is_mixed = x, y, y, cached_t, cached_t, 1.0, False
                    optimizer.zero_grad(set_to_none=True)
                    if cached_t is None:
                        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                            t_logits = teacher_forward_from_student_input(teacher, x_in, img_size=t_img_size)
                        p_teacher = F.softmax(t_logits.detach() / 3.0, dim=1)
                    else:
                        if is_mixed:
                            p_teacher = lam * F.softmax(t_a / 3.0, dim=1) + (1.0 - lam) * F.softmax(t_b / 3.0, dim=1)
                        else:
                            p_teacher = F.softmax(t_a / 3.0, dim=1)

                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        l_ee, l_dp, _, _ = student(x_in)
                        if is_mixed:
                            ce_dp = lam * F.cross_entropy(l_dp, y_a, label_smoothing=0.02) + (1.0 - lam) * F.cross_entropy(l_dp, y_b, label_smoothing=0.02)
                            ce_ee = lam * F.cross_entropy(l_ee, y_a, label_smoothing=0.02) + (1.0 - lam) * F.cross_entropy(l_ee, y_b, label_smoothing=0.02)
                        else:
                            ce_dp = F.cross_entropy(l_dp, y, label_smoothing=0.02)
                            ce_ee = F.cross_entropy(l_ee, y, label_smoothing=0.02)
                        kd_dp = F.kl_div(F.log_softmax(l_dp / 3.0, dim=1), p_teacher, reduction="batchmean") * 9.0
                        kd_ee = F.kl_div(F.log_softmax(l_ee / 3.0, dim=1), p_teacher, reduction="batchmean") * 9.0
                        loss = (
                            0.45 * ce_dp + 0.55 * kd_dp
                            + 0.25 * ce_ee + 0.35 * kd_ee
                            + 0.15 * kd_loss(l_ee, l_dp, temp=2.5)
                        )
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    ema.update(student)
                scheduler.step()

                if (ep + 1) in [1, 10] or (ep + 1) % 10 == 0 or ep >= args.fp_epochs - 15:
                    eval_m = ema.ema if ep >= 15 else student
                    c_ee, c_dp = evaluate_fp_or_qat(eval_m, val_cifar[0], val_cifar[1], device)
                    s_ee, s_dp = evaluate_fp_or_qat(eval_m, val_stl[0], val_stl[1], device)
                    score = 0.35 * c_dp + 0.35 * s_dp + 0.15 * c_ee + 0.15 * s_ee
                    if score > best_fp_score:
                        best_fp_score = score
                        best_fp_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
                    if (ep + 1) in [1, 10] or (ep + 1) % 10 == 0 or (ep + 1) == args.fp_epochs:
                        print(f"  FP Ep {ep+1:03d}/{args.fp_epochs} | Val CIFAR4 EE={c_ee:5.2f}% Deep={c_dp:5.2f}% | Val STL10 EE={s_ee:5.2f}% Deep={s_dp:5.2f}% | t={time.time()-t0:.1f}s", flush=True)

            student.load_state_dict({k: v.to(device) for k, v in best_fp_state.items()})
            torch.save(student.state_dict(), fp_ckpt)
            c_ee, c_dp = evaluate_fp_or_qat(student, val_cifar[0], val_cifar[1], device)
            s_ee, s_dp = evaluate_fp_or_qat(student, val_stl[0], val_stl[1], device)
            print(f"  Best FP32 Val: CIFAR4 EE={c_ee:.2f}% Deep={c_dp:.2f}% | STL10 EE={s_ee:.2f}% Deep={s_dp:.2f}%", flush=True)

        # ---------------- Stage 2: CLE + Scale-Matched Residual Calibration ----------------
        cross_layer_equalize(student)
        student.eval()
        acts = {k: [] for k in ["conv1", "conv2", "conv3", "irb1_e", "irb1_d", "irb1_p", "res1", "irb2_e", "irb2_d", "irb2_p", "res2"]}
        with torch.no_grad():
            for start in range(0, len(cal_x_gpu), 256):
                bx = cal_x_gpu[start:start + 256]
                y1 = F.relu(student.conv1.bn(student.conv1.conv(bx))); acts["conv1"].append(y1.cpu()); f1 = F.max_pool2d(y1, 2, 2)
                y2 = F.relu(student.conv2.bn(student.conv2.conv(f1))); acts["conv2"].append(y2.cpu()); f2 = F.max_pool2d(y2, 2, 2)
                fm_ee = F.relu(student.conv3.bn(student.conv3.conv(f2))); acts["conv3"].append(fm_ee.cpu())

                e1 = F.relu(student.irb1_e.bn(student.irb1_e.conv(fm_ee))); acts["irb1_e"].append(e1.cpu())
                d1 = F.relu(student.irb1_d.bn(student.irb1_d.conv(e1))); acts["irb1_d"].append(d1.cpu())
                p1 = student.irb1_p.bn(student.irb1_p.conv(d1)); acts["irb1_p"].append(p1.cpu())
                res1 = F.relu(fm_ee + p1)
                if args.use_eca:
                    res1 = student.eca1(res1)
                acts["res1"].append(res1.cpu())

                e2 = F.relu(student.irb2_e.bn(student.irb2_e.conv(res1))); acts["irb2_e"].append(e2.cpu())
                d2 = F.relu(student.irb2_d.bn(student.irb2_d.conv(e2))); acts["irb2_d"].append(d2.cpu())
                p2 = student.irb2_p.bn(student.irb2_p.conv(d2)); acts["irb2_p"].append(p2.cpu())
                res2 = F.relu(res1 + p2)
                if args.use_eca:
                    res2 = student.eca2(res2)
                acts["res2"].append(res2.cpu())

        student.conv1.calibrate_power2_scales(1.0 / 128.0, torch.cat(acts["conv1"], dim=0))
        student.conv2.calibrate_power2_scales(float(student.conv1.act_scale.item()), torch.cat(acts["conv2"], dim=0))
        student.conv3.calibrate_power2_scales(float(student.conv2.act_scale.item()), torch.cat(acts["conv3"] + acts["res1"] + acts["res2"], dim=0))
        skip_scale = float(student.conv3.act_scale.item())
        student.res1_scale.fill_(skip_scale)
        student.res2_scale.fill_(skip_scale)
        student.fc_ee.calibrate_scale(skip_scale)

        student.irb1_e.calibrate_power2_scales(skip_scale, torch.cat(acts["irb1_e"], dim=0))
        student.irb1_d.calibrate_power2_scales(float(student.irb1_e.act_scale.item()), torch.cat(acts["irb1_d"], dim=0))
        student.irb1_p.calibrate_power2_scales(float(student.irb1_d.act_scale.item()), torch.cat(acts["irb1_p"], dim=0), forced_act_scale=skip_scale)

        student.irb2_e.calibrate_power2_scales(skip_scale, torch.cat(acts["irb2_e"], dim=0))
        student.irb2_d.calibrate_power2_scales(float(student.irb2_e.act_scale.item()), torch.cat(acts["irb2_d"], dim=0))
        student.irb2_p.calibrate_power2_scales(float(student.irb2_d.act_scale.item()), torch.cat(acts["irb2_p"], dim=0), forced_act_scale=skip_scale)
        if args.use_eca:
            student.eca1.calibrate_scale(skip_scale)
            student.eca2.calibrate_scale(skip_scale)
        student.fc_deep.calibrate_scale(skip_scale)
        del acts

        # ---------------- Stage 3: Teacher-Distilled Sparsity-Aware QAT + EMA ----------------
        student.enable_qat(True)
        ema_qat = ModelEMA(student, decay=0.992)
        opt_qat = torch.optim.AdamW(student.parameters(), lr=3.5e-4, weight_decay=1e-4)
        sched_qat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_qat, T_max=args.qat_epochs, eta_min=5e-6)
        best_qat_score, best_qat_state = -1.0, None
        print(f"\n[Stage 3] Distilled Sparsity-Aware QAT ({args.qat_epochs} epochs, L1={args.l1_sparsity}, Teacher={t_arch}, EMA=0.992)...", flush=True)
        for ep in range(args.qat_epochs):
            student.train()
            for m in student.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            batch_iter = iter_cached_batches(strong=False) if kd_cache is not None else ((bx, by, None) for bx, by in iter_gpu_batches(strong=False))
            for x, y, cached_t in batch_iter:
                opt_qat.zero_grad(set_to_none=True)
                if cached_t is None:
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        t_logits = teacher_forward_from_student_input(teacher, x, img_size=t_img_size)
                else:
                    t_logits = cached_t
                l_ee, l_dp, _, _, acts_list = student(x, return_acts=True)
                l1_act = sum(a.mean() for a in acts_list) / len(acts_list)
                loss = (
                    0.45 * F.cross_entropy(l_dp, y, label_smoothing=0.02)
                    + 0.55 * kd_loss(l_dp, t_logits, temp=3.0)
                    + 0.25 * F.cross_entropy(l_ee, y, label_smoothing=0.02)
                    + 0.35 * kd_loss(l_ee, t_logits, temp=3.0)
                    + 0.15 * kd_loss(l_ee, l_dp, temp=2.0)
                    + args.l1_sparsity * l1_act
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                opt_qat.step()
                ema_qat.update(student)
            sched_qat.step()

            if (ep + 1) % 5 == 0 or ep >= args.qat_epochs - 10:
                eval_m = ema_qat.ema if ep >= 5 else student
                eval_m.eval()
                cur_params = extract_integer_params(eval_m)
                ev_vc = eval_int_batched_exact(val_cifar[0], val_cifar[1], cur_params, device)
                ev_vs = eval_int_batched_exact(val_stl[0], val_stl[1], cur_params, device)
                vc_ee = float((ev_vc["ee_preds"] == val_cifar[1]).mean() * 100.0)
                vc_dp = float((ev_vc["dp_preds"] == val_cifar[1]).mean() * 100.0)
                vs_ee = float((ev_vs["ee_preds"] == val_stl[1]).mean() * 100.0)
                vs_dp = float((ev_vs["dp_preds"] == val_stl[1]).mean() * 100.0)
                score = 0.35 * vc_dp + 0.35 * vs_dp + 0.15 * vc_ee + 0.15 * vs_ee
                if score > best_qat_score:
                    best_qat_score = score
                    best_qat_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
                print(f"  QAT Ep {ep+1:02d}/{args.qat_epochs} | INT8 Val CIFAR4 EE={vc_ee:5.2f}% Deep={vc_dp:5.2f}% | INT8 Val STL10 EE={vs_ee:5.2f}% Deep={vs_dp:5.2f}% | t={time.time()-t0:.1f}s", flush=True)

        student.load_state_dict({k: v.to(device) for k, v in best_qat_state.items()})
        student.eval()
        params = extract_integer_params(student)

    # ---------------- Stage 4: Joint Validation Threshold Selection (EE + Tier-3 TTA) ----------------
    ev_vc0 = eval_int_batched_exact(val_cifar[0], val_cifar[1], params, device, hflip=False)
    ev_vcf = eval_int_batched_exact(val_cifar[0], val_cifar[1], params, device, hflip=True)
    ev_vs0 = eval_int_batched_exact(val_stl[0], val_stl[1], params, device, hflip=False)
    ev_vsf = eval_int_batched_exact(val_stl[0], val_stl[1], params, device, hflip=True)

    ee_threshold, tta_threshold = select_validation_thresholds(ev_vc0, ev_vcf, ev_vs0, ev_vsf)
    print(f"Selected from val (with ev_vcf/ev_vsf): EE_THRESHOLD={ee_threshold}, TTA_THRESHOLD={tta_threshold}", flush=True)

    # ---------------- Stage 5: Unbiased Full Official Test Evaluation ----------------
    ev_tc0 = eval_int_batched_exact(test_cifar[0], test_cifar[1], params, device, measure_sparsity=True, hflip=False)
    ev_tcf = eval_int_batched_exact(test_cifar[0], test_cifar[1], params, device, hflip=True)
    ev_ts0 = eval_int_batched_exact(test_stl[0], test_stl[1], params, device, measure_sparsity=True, hflip=False)
    ev_tsf = eval_int_batched_exact(test_stl[0], test_stl[1], params, device, hflip=True)

    # Bit-exact cross-check vs pure-integer NumPy RTL reference
    for idx in range(15):
        for imgs_arr, ev_arr in [(test_cifar[0], ev_tc0), (test_stl[0], ev_ts0)]:
            img_i8 = (imgs_arr[idx].astype(np.int32) - 128).transpose(2, 0, 1).astype(np.int8)
            ref = infer_int_hw_single_pass(img_i8, params)
            assert np.array_equal(ref["logits_ee"], ev_arr["ee_logits"][idx])
            assert np.array_equal(ref["logits_deep"], ev_arr["dp_logits"][idx])
    print("  Bit-exact cross-check PASSED (30/30 images).", flush=True)

    m_cifar = summarize_3tier(ev_tc0, ev_tcf, ee_threshold, tta_threshold)
    m_stl = summarize_3tier(ev_ts0, ev_tsf, ee_threshold, tta_threshold)
    print("\n=== v4-PHASE2 64-CH MOBILENETV2-IRB + QAT KD + 3-TIER TTA FULL OFFICIAL TEST RESULTS ===", flush=True)
    print(f"CIFAR-4 (4,000) @ EE={ee_threshold}, TTA={tta_threshold}: EE={m_cifar['int8_ee_only_acc_pct']}% | Deep={m_cifar['int8_deep_only_acc_pct']}% | 3-Tier Comb={m_cifar['int8_combined_acc_pct']}% (no-TTA={m_cifar['int8_combined_no_tta_acc_pct']}%) | Exit={m_cifar['ee_exit_rate_pct']}% | TTA={m_cifar['tta_rate_pct']}%", flush=True)
    print(f"  Per-class: {m_cifar['per_class_combined_acc_pct']}", flush=True)
    print(f"STL-10  (3,200) @ EE={ee_threshold}, TTA={tta_threshold}: EE={m_stl['int8_ee_only_acc_pct']}% | Deep={m_stl['int8_deep_only_acc_pct']}% | 3-Tier Comb={m_stl['int8_combined_acc_pct']}% (no-TTA={m_stl['int8_combined_no_tta_acc_pct']}%) | Exit={m_stl['ee_exit_rate_pct']}% | TTA={m_stl['tta_rate_pct']}%", flush=True)
    print(f"  Per-class: {m_stl['per_class_combined_acc_pct']}", flush=True)
    print(f"Activation Input Zero-Sparsity (CIFAR-4): {ev_tc0['input_zero_pct']}", flush=True)
    print(f"Activation Input Zero-Sparsity (STL-10):  {ev_ts0['input_zero_pct']}", flush=True)

    if args.refresh_meta_only:
        max_m = int(max(np.percentile(ev_tc0["ee_margins"], 98), np.percentile(ev_ts0["ee_margins"], 98), ee_threshold * 2))
        pareto_thrs = sorted({0, 2, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 64, 80, 100, 128, 160, 200, ee_threshold, max_m, 9999})
        pareto_thrs = [t for t in pareto_thrs if t <= max(max_m, 200) or t == 9999]
        pareto = []
        for t in pareto_thrs:
            sc = summarize_3tier(ev_tc0, ev_tcf, t, tta_threshold)
            ss = summarize_3tier(ev_ts0, ev_tsf, t, tta_threshold)
            p_ee = sc["ee_exit_rate_pct"] / 100.0
            p_tta = sc["tta_rate_pct"] / 100.0
            p_deep = max(0.0, 1.0 - p_ee - p_tta)
            avg_cyc = round(p_ee * FAST_CYCLES_RTL + p_deep * DEEP_CYCLES_RTL + p_tta * TTA_CYCLES_RTL)
            pareto.append({
                "thr": int(t), "exit_rate_pct": sc["ee_exit_rate_pct"], "tta_rate_pct": sc["tta_rate_pct"],
                "acc_pct": sc["int8_combined_acc_pct"],
                "stl10_exit_rate_pct": ss["ee_exit_rate_pct"], "stl10_tta_rate_pct": ss["tta_rate_pct"],
                "stl10_acc_pct": ss["int8_combined_acc_pct"], "avg_cycles": avg_cyc,
            })

        cycle_updates = {
            "clock_hz": CLOCK_HZ_RTL,
            "fast_cycles": FAST_CYCLES_RTL,
            "deep_cycles": DEEP_CYCLES_RTL,
            "tta_cycles": TTA_CYCLES_RTL,
            "pareto": pareto,
        }
        meta_path = export_dir / "model_meta.json"
        meta_data = json.loads(meta_path.read_text())
        meta_data.update(cycle_updates)
        meta_path.write_text(json.dumps(meta_data, indent=2))

        mock_path = root / "dashboard" / "mock_data.json"
        mock_data = json.loads(mock_path.read_text())
        mock_data.update(cycle_updates)
        mock_path.write_text(json.dumps(mock_data))
        print(f"\n[REFRESH-META-ONLY] Updated {meta_path} and {mock_path} with XSim cycles ({FAST_CYCLES_RTL}/{DEEP_CYCLES_RTL}/{TTA_CYCLES_RTL}); hex/golden untouched.", flush=True)
        return

    if args.no_export:
        if args.save_qat:
            torch.save(student.state_dict(), qat_ckpt)
            print(f"\n[NO-EXPORT] Saved QAT checkpoint to {qat_ckpt}; skipped hex/golden/mock overwrite.", flush=True)
        else:
            print("\n[NO-EXPORT] Skipping hex/golden/mock overwrite.", flush=True)
        return

    cam_shift = FC_SHIFT + int(args.cam_shift_delta)

    # Pareto sweep
    max_m = int(max(np.percentile(ev_tc0["ee_margins"], 98), np.percentile(ev_ts0["ee_margins"], 98), ee_threshold * 2))
    pareto_thrs = sorted({0, 2, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 64, 80, 100, 128, 160, 200, ee_threshold, max_m, 9999})
    pareto_thrs = [t for t in pareto_thrs if t <= max(max_m, 200) or t == 9999]
    pareto = []
    for t in pareto_thrs:
        sc = summarize_3tier(ev_tc0, ev_tcf, t, tta_threshold)
        ss = summarize_3tier(ev_ts0, ev_tsf, t, tta_threshold)
        p_ee = sc["ee_exit_rate_pct"] / 100.0
        p_tta = sc["tta_rate_pct"] / 100.0
        p_deep = max(0.0, 1.0 - p_ee - p_tta)
        avg_cyc = round(p_ee * FAST_CYCLES_RTL + p_deep * DEEP_CYCLES_RTL + p_tta * TTA_CYCLES_RTL)
        pareto.append({
            "thr": int(t), "exit_rate_pct": sc["ee_exit_rate_pct"], "tta_rate_pct": sc["tta_rate_pct"],
            "acc_pct": sc["int8_combined_acc_pct"],
            "stl10_exit_rate_pct": ss["ee_exit_rate_pct"], "stl10_tta_rate_pct": ss["tta_rate_pct"],
            "stl10_acc_pct": ss["int8_combined_acc_pct"], "avg_cycles": avg_cyc,
        })

    meta = pack_weights_and_isa_v4(params, export_dir, cam_shift_delta=args.cam_shift_delta)
    meta.update({
        "ee_threshold": ee_threshold, "tta_threshold": tta_threshold, "classes": CLASSES,
        "datasets": {
            "cifar4_train_used": 19000, "cifar4_val_from_train": 1000, "cifar4_official_test": 4000,
            "stl10_train_used": 1800, "stl10_val_from_train": 200, "stl10_official_test": 3200,
            "oxford_iiit_pet_trainval_used": len(pets_train[1]),
        },
        "activation_zero_sparsity_pct": {"cifar4": ev_tc0["input_zero_pct"], "stl10": ev_ts0["input_zero_pct"]},
        "metrics": {
            "int8_ee_only_acc_pct": m_cifar["int8_ee_only_acc_pct"],
            "int8_deep_only_acc_pct": m_cifar["int8_deep_only_acc_pct"],
            "int8_combined_acc_pct": m_cifar["int8_combined_acc_pct"],
            "ee_exit_rate_pct": m_cifar["ee_exit_rate_pct"],
            "cifar4_full_test": m_cifar, "stl10_full_test": m_stl,
        },
        "pareto": pareto,
    })

    # Pick 10 balanced samples:
    # 0..3: Fast Exit (img_0=cifar4 cat)
    # 4..6: Deep No-TTA (img_4=cifar4 deer)
    # 7..9: Tier-3 TTA (img_7 prefers natural low_conf=1 TTA sample if available)
    def grab_tier(imgs_u8, ev0, evf, source_name, tier, cls_list, want_low_conf=None):
        picked = []
        for c in cls_list:
            found = False
            for allow_wrong in (False, True):
                if found:
                    break
                for idx in range(len(ev0["labels"])):
                    if ev0["labels"][idx] != c:
                        continue
                    is_fast = ev0["ee_margins"][idx] >= ee_threshold
                    is_tta = (not is_fast) and (ev0["dp_margins"][idx] < tta_threshold)
                    if tier == "fast" and is_fast and (allow_wrong or ev0["ee_preds"][idx] == c):
                        picked.append((source_name, idx, imgs_u8[idx], int(c)))
                        found = True
                        break
                    if tier == "deep" and (not is_fast) and (not is_tta) and (allow_wrong or ev0["dp_preds"][idx] == c):
                        picked.append((source_name, idx, imgs_u8[idx], int(c)))
                        found = True
                        break
                    if tier == "tta" and is_tta:
                        avg_l = (ev0["dp_logits"][idx].astype(np.int32) + evf["dp_logits"][idx].astype(np.int32)) >> 1
                        p_tta, m_tta = top2_margin(avg_l)
                        is_lconf = (m_tta < tta_threshold)
                        if (want_low_conf is None or is_lconf == want_low_conf) and (allow_wrong or p_tta == c):
                            picked.append((source_name, idx, imgs_u8[idx], int(c)))
                            found = True
                            break
        return picked

    img7_pick = grab_tier(test_cifar[0], ev_tc0, ev_tcf, "cifar4", "tta", [0], want_low_conf=True)
    if not img7_pick:
        img7_pick = grab_tier(test_stl[0], ev_ts0, ev_tsf, "stl10", "tta", [0, 1, 2, 3], want_low_conf=True)[:1]
    if not img7_pick:
        img7_pick = grab_tier(test_cifar[0], ev_tc0, ev_tcf, "cifar4", "tta", [0])

    chosen = (
        grab_tier(test_cifar[0], ev_tc0, ev_tcf, "cifar4", "fast", [0, 1])
        + grab_tier(test_stl[0], ev_ts0, ev_tsf, "stl10", "fast", [2, 3])
        + grab_tier(test_cifar[0], ev_tc0, ev_tcf, "cifar4", "deep", [2, 3])
        + grab_tier(test_stl[0], ev_ts0, ev_tsf, "stl10", "deep", [0])
        + img7_pick
        + grab_tier(test_stl[0], ev_ts0, ev_tsf, "stl10", "tta", [1, 2])
    )
    assert len(chosen) == 10, f"Expected 10 samples, got {len(chosen)}"

    golden_lines, golden_meta_words, dashboard_samples = [], [], []
    for s_idx, (src_name, src_idx, rgb_u8_hwc, lbl) in enumerate(chosen):
        img_hwc_i8 = (rgb_u8_hwc.astype(np.int32) - 128).astype(np.int8)
        img_chw_i8 = np.transpose(img_hwc_i8, (2, 0, 1))
        p0 = infer_int_hw_single_pass(img_chw_i8, params)

        exit_flag = 1 if p0["margin_ee"] >= ee_threshold else 0
        tta_used = 0
        if exit_flag == 1:
            pred, margin, logits, fm_chw = p0["pred_ee"], p0["margin_ee"], p0["logits_ee"], p0["fm_ee"]
        elif p0["margin_deep"] < tta_threshold:
            tta_used = 1
            p1 = infer_int_hw_single_pass(img_chw_i8[:, :, ::-1].copy(), params)
            logits = ((p0["logits_deep"].astype(np.int32) + p1["logits_deep"].astype(np.int32)) >> 1).astype(np.int16)
            pred, margin = top2_margin(logits)
            fm_chw = p1["fm_deep"][:, :, ::-1].copy()
        else:
            pred, margin, logits, fm_chw = p0["pred_deep"], p0["margin_deep"], p0["logits_deep"], p0["fm_deep"]

        low_conf = (1 if margin < tta_threshold else 0) if exit_flag == 0 else 0
        fc_key = "fc_ee" if exit_flag == 1 else "fc_deep"
        cam_u8, bbox = compute_hw_cam_bbox(fm_chw, params[fc_key]["w"], pred, cam_shift)

        write_hex_bytes(export_dir / f"img_{s_idx}.hex", img_hwc_i8)
        fm_hwc = np.transpose(fm_chw, (1, 2, 0))
        write_hex_bytes(export_dir / f"golden_fm_{s_idx}.hex", fm_hwc)
        write_hex_bytes(export_dir / f"golden_cam_{s_idx}.hex", cam_u8)

        logits_list = [int(v) for v in logits]
        fm_flat = [int(v) for v in fm_hwc.reshape(-1)]
        flags_byte = (exit_flag & 1) | ((tta_used & 1) << 1) | ((low_conf & 1) << 2)
        bbox_packed = bbox[0] | (bbox[1] << 8) | (bbox[2] << 16) | (bbox[3] << 24)
        golden_meta_words.extend([int(pred), int(flags_byte)] + logits_list + [int(bbox_packed)])

        golden_lines.append(
            f"IMG {s_idx} SRC={src_name}[{src_idx}] TRUE={lbl}({CLASSES[lbl]}) "
            f"PRED={pred}({CLASSES[pred]}) EXIT={exit_flag} TTA={tta_used} LOW_CONF={low_conf} "
            f"MARGIN={margin} BBOX={bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]} "
            f"LOGITS={logits_list[0]},{logits_list[1]},{logits_list[2]},{logits_list[3]}"
        )
        golden_lines.append("CAM_HEX " + "".join(f"{int(v) & 0xFF:02x}" for v in cam_u8.reshape(-1)))
        golden_lines.append("FM_HEX " + "".join(f"{v & 0xFF:02x}" for v in fm_flat))

        dashboard_samples.append({
            "id": s_idx, "source": src_name, "source_index": int(src_idx),
            "true_class": int(lbl), "true_label": CLASSES[lbl],
            "pred_class": int(pred), "pred_label": CLASSES[pred],
            "exit_flag": int(exit_flag), "tta_used": int(tta_used), "low_conf": int(low_conf),
            "margin": int(margin), "logits": logits_list, "bbox": bbox, "hw_cam": cam_u8.reshape(-1).tolist(),
            "ee_pred": int(p0["pred_ee"]), "ee_margin": int(p0["margin_ee"]),
            "ee_logits": [int(v) for v in p0["logits_ee"]],
            "ee_fm": [int(v) for v in np.transpose(p0["fm_ee"], (1, 2, 0)).reshape(-1)],
            "deep_pred": int(p0["pred_deep"]), "deep_margin": int(p0["margin_deep"]),
            "deep_logits": [int(v) for v in p0["logits_deep"]],
            "deep_fm": [int(v) for v in np.transpose(p0["fm_deep"], (1, 2, 0)).reshape(-1)],
            "rgb": rgb_u8_hwc.reshape(-1).tolist(), "fm": fm_flat, "cam_pred": cam_u8.reshape(-1).tolist(),
        })

    write_hex_words32(export_dir / "golden_meta.hex", np.array(golden_meta_words, dtype=np.int32))
    with open(root / "sim" / "golden_outputs.txt", "w") as f:
        f.write(
            f"# EE_THRESHOLD={ee_threshold} TTA_THRESHOLD={tta_threshold} "
            f"FC_SHIFT={FC_SHIFT} CAM_SHIFT={cam_shift} FM_DIMS=8x8x64 ISA_V4=1 PHASE=2\n"
        )
        f.writelines(line + "\n" for line in golden_lines)
    with open(export_dir / "model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    with open(root / "dashboard" / "mock_data.json", "w") as f:
        json.dump({
            "classes": CLASSES, "fm_channels": 64, "fc_shift": FC_SHIFT,
            "cam_shift_delta": int(args.cam_shift_delta), "cam_shift": cam_shift,
            "ee_threshold": ee_threshold, "tta_threshold": tta_threshold,
            "clock_hz": CLOCK_HZ_RTL, "fast_cycles": FAST_CYCLES_RTL, "deep_cycles": DEEP_CYCLES_RTL, "tta_cycles": TTA_CYCLES_RTL,
            "metrics": meta["metrics"], "pareto": pareto,
            "fc_ee_weights": params["fc_ee"]["w"].tolist(), "fc_deep_weights": params["fc_deep"]["w"].tolist(),
            "samples": dashboard_samples,
        }, f)
    torch.save(student.state_dict(), qat_ckpt)
    print(f"\n[EXPORTED v4-Phase2] All hex/golden/mock files saved in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
