import argparse
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from src.dataset import DummyWidarDataset, WidarCSIDataset
from src.model import (
    RELAYModel,
    extract_geom_descriptor,
    grad_reverse,
    hsic_loss,
    physics_augment,
)


def resolve_project_path(path, prefer_existing=False):
    if os.path.isabs(path):
        return path
    if prefer_existing and os.path.exists(path):
        return os.path.abspath(path)
    return os.path.join(PROJECT_ROOT, path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def retrieve_batch_spatial_context(rho, zd, domains, top_k=5, tau=0.02):
    """
    Simulasi Stage 2 SpatialMemory retrieval pada source batch (leave-one-out j != i):
    Mengambil Top-K tetangga spasial terdekat (beda sampel j != i, domain sumber sama)
    berdasarkan kemiripan phi_geom(x), lalu menghitung rata-rata berbobot z^d_j.detach().
    """
    B = zd.size(0)
    zd_det = zd.detach().float()
    rho_det = rho.detach().float()

    sim = torch.matmul(rho_det, rho_det.T)  # (B, B)
    eye_mask = torch.eye(B, dtype=torch.bool, device=zd.device)
    diff_dom_mask = domains.unsqueeze(0) != domains.unsqueeze(1)
    invalid_mask = eye_mask | diff_dom_mask

    valid_counts = (~invalid_mask).sum(dim=-1)
    has_peer = valid_counts > 0

    sim_masked = sim.masked_fill(invalid_mask, -1e4)
    k = min(top_k, max(1, B - 1))
    top_vals, top_idx = torch.topk(sim_masked, k=k, dim=-1)  # (B, k)
    weights = F.softmax(top_vals / tau, dim=-1)
    selected = zd_det[top_idx]  # (B, k, dim_d)
    e_ctx = (weights.unsqueeze(-1) * selected).sum(dim=1).to(dtype=zd.dtype)
    e_ctx = torch.where(has_peer.unsqueeze(-1), e_ctx, torch.zeros_like(e_ctx))
    peer_top1 = top_idx[:, 0]
    return e_ctx, peer_top1, has_peer


def main():
    parser = argparse.ArgumentParser(description="RELAY Stage 1: Self-Supervised Disentanglement Training")
    parser.add_argument("--dummy", action="store_true", help="Gunakan data sintetis untuk sanity check")
    parser.add_argument("--metadata", type=str, default=os.path.join(PROJECT_ROOT, "data", "metadata.csv"))
    parser.add_argument("--data_root", type=str, default=os.path.join(PROJECT_ROOT, "data", "widar_npy"))
    parser.add_argument("--source_rooms", type=int, nargs="+", default=[0, 1])
    parser.add_argument(
        "--split_col",
        type=str,
        default="room_id",
        help="Kolom protokol split: room_id (cross-room), loc_id (cross-loc), orient_id (cross-orient), user_id (cross-user)",
    )
    parser.add_argument(
        "--source_vals",
        type=int,
        nargs="+",
        default=None,
        help="Nilai source pada --split_col (default mengikuti --source_rooms)",
    )
    parser.add_argument(
        "--domain_col",
        type=str,
        default="room_loc",
        help="Kolom domain sumber (room_loc / room_id / loc_id / orient_id)",
    )
    parser.add_argument("--n_classes", type=int, default=6)
    parser.add_argument("--n_time", type=int, default=256)
    parser.add_argument("--dim_c", type=int, default=64)
    parser.add_argument("--dim_d", type=int, default=8, help="Information bottleneck domain code z^d (8-12 mencegah leakage)")
    parser.add_argument("--zd_noise", type=float, default=0.15, help="Noise IB pada z^d saat training")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--lambda1", type=float, default=1.5, help="Bobot L_cls")
    parser.add_argument("--lambda2", type=float, default=4.0, help="Bobot L_ind (HSIC)")
    parser.add_argument("--lambda_adv", type=float, default=2.0, help="Bobot adversarial GRL z^d->y (Eq. 3)")
    parser.add_argument("--lambda_adv_c", type=float, default=0.30, help="Bobot adversarial GRL z^c->d (halus)")
    parser.add_argument("--lambda3", type=float, default=1.0, help="Bobot L_con")
    parser.add_argument("--critic_steps", type=int, default=3, help="Jumlah langkah update critic adversarial per batch")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--tau", type=float, default=0.02, help="Softmax temperature retrieval (lebih tajam)")
    parser.add_argument("--no_cache_ram", action="store_true", help="Matikan RAM cache jika RAM sangat terbatas")
    parser.add_argument("--num_workers", type=int, default=-1, help="-1 = otomatis (0 di Windows/RAM-cache)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default=os.path.join(PROJECT_ROOT, "checkpoints"))
    parser.add_argument("--ckpt_name", type=str, default=None, help="Nama file checkpoint kustom (opsional)")
    args = parser.parse_args()

    source_vals = args.source_vals if args.source_vals is not None else args.source_rooms

    args.metadata = resolve_project_path(args.metadata, prefer_existing=True)
    args.data_root = resolve_project_path(args.data_root, prefer_existing=True)
    args.out_dir = resolve_project_path(args.out_dir, prefer_existing=False)

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "CPU"

    if use_amp:
        torch.cuda.reset_peak_memory_stats()

    cache_ram = not args.no_cache_ram
    if args.dummy:
        train_ds = DummyWidarDataset(
            n_samples=1500,
            n_classes=args.n_classes,
            rooms=args.source_rooms,
            n_time=args.n_time,
            seed=args.seed,
        )
        src_dom_vals = sorted(set(int(v) for v in train_ds.d))
    else:
        train_ds = WidarCSIDataset(
            args.metadata,
            args.data_root,
            n_time=args.n_time,
            domain_col=args.domain_col,
            cache_ram=cache_ram,
            split_col=args.split_col,
            allowed_values=source_vals,
        )
        src_dom_vals = sorted(set(int(v) for v in train_ds.d_arr))

    # Peta lokal domain sumber ke 0..(K_src - 1) agar adversarial domain head selalu valid
    src_dom_remap = torch.full((max(src_dom_vals) + 1,), 0, dtype=torch.long, device=device)
    for local_i, global_d in enumerate(src_dom_vals):
        src_dom_remap[global_d] = local_i
    n_source_domains = max(2, len(src_dom_vals))

    if args.num_workers < 0:
        num_workers = 0 if (os.name == "nt" or args.dummy or cache_ram) else 2
    else:
        num_workers = args.num_workers

    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_amp,
        drop_last=True,
    )

    model = RELAYModel(
        n_classes=args.n_classes,
        dim_c=args.dim_c,
        dim_d=args.dim_d,
        n_source_domains=n_source_domains,
        zd_noise_std=args.zd_noise,
    ).to(device)

    # Pisahkan parameter main model vs adversarial critics agar critic selalu tajam (5x LR + inner steps)
    adv_params = list(model.adv_activity_from_zd.parameters()) + list(model.adv_domain_from_zc.parameters())
    adv_param_ids = set(id(p) for p in adv_params)
    main_params = [p for p in model.parameters() if id(p) not in adv_param_ids]

    optimizer = torch.optim.AdamW(main_params, lr=args.lr, weight_decay=2e-4)
    adv_optimizer = torch.optim.AdamW(adv_params, lr=args.lr * 4.0, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    adv_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    print(
        f"[Stage 1] Device: {device} ({gpu_name}) | AMP FP16: {use_amp} | Seed: {args.seed} | "
        f"dim_c={args.dim_c}, dim_d={args.dim_d} (IB noise={args.zd_noise}) | "
        f"Samples: {len(train_ds)} | Split: {args.split_col}={source_vals} | "
        f"DomainCol: {args.domain_col} ({n_source_domains} domains)",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {"rec": 0.0, "cls": 0.0, "ind": 0.0, "adv": 0.0, "con": 0.0}
        prog_d = float(epoch - 1) / max(1.0, float(args.epochs - 1))
        grl_y = float(2.0 / (1.0 + math.exp(-8.0 * prog_d)) - 1.0)
        prog_c = max(0.0, float(epoch - 8) / max(1.0, float(args.epochs - 8)))
        grl_c = float(2.0 / (1.0 + math.exp(-6.0 * prog_c)) - 1.0)

        for x, y, d in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            d = d.to(device, non_blocking=True)
            d_local = src_dom_remap[d]
            x_aug = physics_augment(x)

            # Tahap A: Latih adversarial critics beberapa langkah pada fitur ter-detach agar selalu optimal
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                rho_det = extract_geom_descriptor(x)
                zc_det = model.encode_content(x).detach()
                zd_det = model.encode_domain(x, rho=rho_det).detach()

            for _ in range(args.critic_steps):
                adv_optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    c_loss = F.cross_entropy(model.adv_activity_from_zd(zd_det), y) + F.cross_entropy(
                        model.adv_domain_from_zc(zc_det), d_local
                    )
                adv_scaler.scale(c_loss).backward()
                adv_scaler.step(adv_optimizer)
                adv_scaler.update()

            # Tahap B: Update main encoder, decoder, & classifier (dengan gradien adversarial terbalik via GRL)
            for p in adv_params:
                p.requires_grad_(False)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                rho_target = extract_geom_descriptor(x)
                zc = model.encode_content(x)
                zd = model.encode_domain(x, rho=rho_target)
                zc_aug = model.encode_content(x_aug)

                # 1. Retrieval konteks spasial sumber (leave-one-out j != i, domain sama)
                e_ctx, peer_top1, has_peer = retrieve_batch_spatial_context(
                    rho_target, zd, d, top_k=args.top_k, tau=args.tau
                )

                # 2. Reconstruction Loss (Eq. 2):
                #    - Rekonstruksi CSI penuh dengan bobot halus (0.4) agar tidak memaksa drift gestur ke z^d
                #    - Rekonstruksi profil statis PEER j != i (gestur berbeda di zona spasial sama)
                x_hat = model.decode(zc, zd, target_hw=(x.size(2), x.size(3)))
                rho_hat = model.decode_geom(zd)
                if has_peer.any():
                    l_rec_geom = F.mse_loss(
                        rho_hat.float()[has_peer], rho_target.float()[peer_top1][has_peer].detach()
                    )
                else:
                    l_rec_geom = F.mse_loss(rho_hat.float(), rho_target.float())
                l_rec = 0.4 * F.mse_loss(x_hat, x) + l_rec_geom

                # 3. Classification Loss (kalibrasi C2: Memory-Free vs Spatial Context + View Augmentasi)
                logits_free = model.classify(zc, e_ctx=None)
                logits_cond = model.classify(zc, e_ctx=e_ctx)
                logits_aug = model.classify(zc_aug, e_ctx=e_ctx)
                l_cls = (
                    0.35 * F.cross_entropy(logits_free, y, label_smoothing=0.05)
                    + 0.45 * F.cross_entropy(logits_cond, y, label_smoothing=0.05)
                    + 0.20 * F.cross_entropy(logits_aug, y, label_smoothing=0.05)
                )

                # 4. Independence Penalty: Standardized HSIC + Adversarial GRL (Eq. 3)
                y_onehot = F.one_hot(y, num_classes=args.n_classes).float()
                l_hsic = hsic_loss(zc.detach(), zd) + 2.0 * hsic_loss(zd, y_onehot) + 0.30 * hsic_loss(zc, zd.detach())

                # GRL pada critic yang sudah terlatih optimal (menghapus info aktivitas dari z^d secara langsung)
                adv_y_logits = model.adv_activity_from_zd(grad_reverse(zd, grl_y * 1.5))
                adv_d_logits = model.adv_domain_from_zc(grad_reverse(zc, grl_c * 0.8))
                l_adv = args.lambda_adv * F.cross_entropy(adv_y_logits, y) + args.lambda_adv_c * F.cross_entropy(
                    adv_d_logits, d_local
                )

                # 5. Consistency Loss (Section III.B): tarik z^d ke peer ruangan yang sama (beda gestur)
                l_con_c = F.mse_loss(F.normalize(zc.float(), dim=-1), F.normalize(zc_aug.float(), dim=-1))
                if has_peer.any():
                    zd_norm = F.normalize(zd.float(), dim=-1)
                    l_con_d = F.mse_loss(zd_norm[has_peer], zd_norm[peer_top1][has_peer].detach())
                else:
                    l_con_d = torch.tensor(0.0, device=device)
                l_con = l_con_c + 2.0 * l_con_d

                # Total Loss (Eq. 4)
                loss = l_rec + args.lambda1 * l_cls + args.lambda2 * l_hsic + l_adv + args.lambda3 * l_con

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(main_params, max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            for p in adv_params:
                p.requires_grad_(True)

            totals["rec"] += l_rec.item()
            totals["cls"] += l_cls.item()
            totals["ind"] += l_hsic.item()
            totals["adv"] += l_adv.item()
            totals["con"] += l_con.item()

        scheduler.step()
        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            n_b = len(loader)
            print(
                f"Epoch {epoch:02d}/{args.epochs} (grl_y={grl_y:.2f}, grl_c={grl_c:.2f}) | "
                f"L_rec={totals['rec']/n_b:.4f} | L_cls={totals['cls']/n_b:.4f} | "
                f"L_hsic={totals['ind']/n_b:.5f} | L_adv={totals['adv']/n_b:.4f} | "
                f"L_con={totals['con']/n_b:.4f}",
                flush=True,
            )

    elapsed_min = (time.time() - t0) / 60.0
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if use_amp else 0.0
    ckpt_args = vars(args)
    ckpt_args["n_source_domains"] = n_source_domains
    ckpt_args["source_vals"] = source_vals
    ckpt_file = args.ckpt_name if args.ckpt_name else f"relay_seed{args.seed}.pt"
    ckpt_path = os.path.join(args.out_dir, ckpt_file)
    torch.save(
        {
            "model_state": model.state_dict(),
            "args": ckpt_args,
            "train_minutes": elapsed_min,
            "gpu_name": gpu_name,
            "peak_vram_mb": peak_vram_mb,
        },
        ckpt_path,
    )
    print(
        f"[Selesai] Bobot disimpan ke {ckpt_path} "
        f"(Durasi: {elapsed_min:.2f} menit | Peak VRAM: {peak_vram_mb:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
