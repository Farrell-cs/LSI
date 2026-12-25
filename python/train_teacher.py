import argparse
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from train_export import (
    SEED,
    gpu_augment_batch,
    load_public_datasets,
    set_seed,
    teacher_forward_from_student_input,
)


def build_teacher(arch: str, device: torch.device) -> nn.Module:
    if arch == "convnext_tiny":
        model = torchvision.models.convnext_tiny(weights="DEFAULT")
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 4)
    elif arch == "resnet34":
        model = torchvision.models.resnet34(weights="DEFAULT")
        model.fc = nn.Linear(model.fc.in_features, 4)
    else:
        raise ValueError(f"Unsupported teacher arch: {arch}")
    return model.to(device)


class TeacherEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k], alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def eval_teacher(teacher: nn.Module, x_u8: np.ndarray, y_np: np.ndarray, device: torch.device, img_size: int = 128, batch_size: int = 128) -> float:
    teacher.eval()
    correct = 0
    n = len(y_np)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            b_u8 = x_u8[start:start + batch_size]
            b_y = torch.from_numpy(y_np[start:start + batch_size]).to(device)
            b_x = torch.from_numpy(((b_u8.astype(np.float32) - 128.0) / 128.0).transpose(0, 3, 1, 2)).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = teacher_forward_from_student_input(teacher, b_x, img_size=img_size)
            correct += (logits.argmax(1) == b_y).sum().item()
    return 100.0 * correct / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="convnext_tiny", choices=["convnext_tiny", "resnet34"])
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--out", type=str, default="python/teacher_phase2.pt")
    args = parser.parse_args()

    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "python" / "data"
    out_path = root / args.out

    train_cifar, train_stl, pets_train, _, val_cifar, val_stl, _, _ = load_public_datasets(data_dir)
    c_tr_x = torch.from_numpy(train_cifar[0].transpose(0, 3, 1, 2).copy()).to(device)
    c_tr_y = torch.from_numpy(train_cifar[1].copy()).to(device)
    s_tr_x = torch.from_numpy(train_stl[0].transpose(0, 3, 1, 2).copy()).to(device)
    s_tr_y = torch.from_numpy(train_stl[1].copy()).to(device)
    p_tr_x = torch.from_numpy(pets_train[0].transpose(0, 3, 1, 2).copy()).to(device)
    p_tr_y = torch.from_numpy(pets_train[1].copy()).to(device)

    stl_cls_idx = [torch.where(s_tr_y == c)[0] for c in range(4)]
    pets_cls_idx = [torch.where(p_tr_y == c)[0] for c in range(2)]
    n_c, bs_c, bs_r = len(c_tr_y), 96, 32
    steps_per_epoch = n_c // bs_c

    def sample_real_balanced(strong=True):
        xs_parts, ys_parts = [], []
        per_cls = bs_r // 4
        for c in range(4):
            if c in (0, 1):
                n_stl = per_cls // 2
                n_pet = per_cls - n_stl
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

    teacher = build_teacher(args.arch, device)
    ema = TeacherEMA(teacher, decay=0.995)
    opt = torch.optim.AdamW(teacher.parameters(), lr=args.lr, weight_decay=1e-2)

    def lr_lambda(ep):
        if ep < 2:
            return float(ep + 1) / 2.0
        prog = float(ep - 2) / float(max(1, args.epochs - 2))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score, best_state = -1.0, None
    print(f"Training {args.arch} teacher ({args.epochs} epochs, img_size={args.img_size}) on train-only splits...", flush=True)
    for ep in range(args.epochs):
        teacher.train()
        for x, y in iter_gpu_batches(strong=True):
            opt.zero_grad(set_to_none=True)
            use_mix = (torch.rand(1, device=device).item() < 0.25)
            if use_mix:
                lam = float(np.random.beta(0.2, 0.2))
                perm = torch.randperm(x.size(0), device=device)
                x_in = lam * x + (1.0 - lam) * x[perm]
                y_a, y_b = y, y[perm]
            else:
                x_in = x
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = teacher_forward_from_student_input(teacher, x_in, img_size=args.img_size)
                if use_mix:
                    loss = lam * F.cross_entropy(logits, y_a, label_smoothing=0.05) + (1.0 - lam) * F.cross_entropy(logits, y_b, label_smoothing=0.05)
                else:
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(teacher)
        sched.step()

        eval_m = ema.ema if ep >= 3 else teacher
        vc = eval_teacher(eval_m, val_cifar[0], val_cifar[1], device, img_size=args.img_size)
        vs = eval_teacher(eval_m, val_stl[0], val_stl[1], device, img_size=args.img_size)
        sc = 0.45 * vc + 0.55 * vs
        if sc > best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
        print(f"  Teacher Ep {ep+1:02d}/{args.epochs} | Val CIFAR4={vc:5.2f}% | Val STL10={vs:5.2f}% | t={time.time()-t0:.1f}s", flush=True)

    teacher.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    vc = eval_teacher(teacher, val_cifar[0], val_cifar[1], device, img_size=args.img_size)
    vs = eval_teacher(teacher, val_stl[0], val_stl[1], device, img_size=args.img_size)
    print(f"Best {args.arch} Teacher Val: CIFAR4={vc:.2f}% | STL10={vs:.2f}% -> {out_path}", flush=True)
    torch.save({
        "arch": args.arch,
        "img_size": args.img_size,
        "val_cifar4": vc,
        "val_stl10": vs,
        "state_dict": best_state,
    }, out_path)


if __name__ == "__main__":
    main()
