import argparse
import time
from pathlib import Path

import torch
from train_export import (
    SEED,
    gpu_augment_batch,
    load_public_datasets,
    load_teacher_model,
    set_seed,
    teacher_forward_from_student_input,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-ckpt", type=str, default="python/teacher_phase2.pt")
    parser.add_argument("--strong-epochs", type=int, default=8)
    parser.add_argument("--mild-epochs", type=int, default=3)
    parser.add_argument("--out", type=str, default="python/kd_cache_p2.pt")
    args = parser.parse_args()

    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "python" / "data"

    train_cifar, train_stl, pets_train, _, _, _, _, _ = load_public_datasets(data_dir)
    c_tr_x = torch.from_numpy(train_cifar[0].transpose(0, 3, 1, 2).copy()).to(device)
    c_tr_y = torch.from_numpy(train_cifar[1].copy()).to(device)
    s_tr_x = torch.from_numpy(train_stl[0].transpose(0, 3, 1, 2).copy()).to(device)
    s_tr_y = torch.from_numpy(train_stl[1].copy()).to(device)
    p_tr_x = torch.from_numpy(pets_train[0].transpose(0, 3, 1, 2).copy()).to(device)
    p_tr_y = torch.from_numpy(pets_train[1].copy()).to(device)

    stl_cls_idx = [torch.where(s_tr_y == c)[0] for c in range(4)]
    pets_cls_idx = [torch.where(p_tr_y == c)[0] for c in range(2)]
    n_c, bs_c, bs_r = len(c_tr_y), 176, 80
    steps_per_epoch = n_c // bs_c

    def sample_real_balanced(strong=True):
        xs_parts, ys_parts = [], []
        per_cls = bs_r // 4  # 20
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

    teacher, t_arch, t_img_size = load_teacher_model(root / args.teacher_ckpt, device)
    print(f"Building KD cache with {t_arch} (img_size={t_img_size}) | strong={args.strong_epochs} ep, mild={args.mild_epochs} ep", flush=True)

    def generate_split(num_epochs, strong):
        xs_list, ys_list, ts_list = [], [], []
        with torch.inference_mode():
            for ep in range(num_epochs):
                c_perm = torch.randperm(n_c, device=device)
                for step in range(steps_per_epoch):
                    ci = c_perm[step * bs_c:(step + 1) * bs_c]
                    xc = gpu_augment_batch(c_tr_x[ci].float().div_(255.0), is_highres=False, strong=strong)
                    xr, yr = sample_real_balanced(strong=strong)
                    x = torch.cat([xc, xr], dim=0)
                    y = torch.cat([c_tr_y[ci], yr], dim=0)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        tl = teacher_forward_from_student_input(teacher, x, img_size=t_img_size)
                    xs_list.append(torch.clamp(torch.round(x * 128.0), -128, 127).to(torch.int8).cpu())
                    ys_list.append(y.to(torch.uint8).cpu())
                    ts_list.append(tl.half().cpu())
                print(f"  Cached {'strong' if strong else 'mild'} ep {ep+1}/{num_epochs} | t={time.time()-t0:.1f}s", flush=True)
        return torch.cat(xs_list, dim=0), torch.cat(ys_list, dim=0), torch.cat(ts_list, dim=0)

    sx, sy, st = generate_split(args.strong_epochs, strong=True)
    mx, my, mt = generate_split(args.mild_epochs, strong=False)

    out_path = root / args.out
    torch.save({
        "arch": t_arch,
        "img_size": t_img_size,
        "strong_x_i8": sx,
        "strong_y": sy,
        "strong_t": st,
        "mild_x_i8": mx,
        "mild_y": my,
        "mild_t": mt,
    }, out_path)
    print(f"Saved KD cache to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
