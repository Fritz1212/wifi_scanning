"""
Baseline Comparison Harness untuk Proposal RELAY (Section IV.C, Tabel 1, Tabel 2, Klaim C1/C3/C5).

Membandingkan seluruh baseline pada backbone, data split, dan seed yang 100% identik:
  1. naive_cnn          : Supervised CNN standar pada source domain saja (tanpa disentanglement/augmentasi/memori)
  2. joint_ae           : Self-supervised Joint Autoencoder + Physics Augmentasi tanpa split z^c/z^d (C1 & C5)
  3. dann_inv           : Adversarially Invariant Encoder dengan GRL domain adversary tanpa memori (C1 & C3)
  4. fewshot_1shot_proto: Few-shot Prototype Matching 1-shot (butuh 1 label per kelas target, FewSense/CrossFi style)
  5. fewshot_5shot_proto: Few-shot Prototype Matching 5-shot (butuh 5 label per kelas target)
  6. fewshot_1shot_ft   : Few-shot Fine-Tuning 1-shot (adaptasi gradien pada target berlabel)
  7. fewshot_5shot_ft   : Few-shot Fine-Tuning 5-shot (adaptasi gradien pada target berlabel)

Jika --relay_ckpt diberikan, skrip juga menghitung perbandingan berpasangan (95% Paired Bootstrap CI
10.000 resamples & McNemar's Exact Test + Cohen's g) antara RELAY dan setiap baseline pada item uji identik.

Contoh:
    python experiments/run_baselines.py --split_col room_id --source_vals 1 2 --target_vals 3 --domain_col loc_id --epochs 40 --seed 42 --relay_ckpt checkpoints/relay_ib8_cross_room_seed42.pt
"""

import argparse
import copy
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from src.dataset import DummyWidarDataset, WidarCSIDataset
from src.model import RELAYModel, SpatialMemory, grad_reverse, physics_augment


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


class SharedCSIBackbone(nn.Module):
    """Backbone Conv2d + 4-Segment Temporal Pyramid identik dengan RELAY untuk perbandingan adil."""

    def __init__(self, in_antennas=3, dim_z=72, use_dc_remove=True):
        super().__init__()
        self.use_dc_remove = use_dc_remove
        in_ch = in_antennas * 2 if use_dc_remove else in_antennas
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=(3, 7), stride=(2, 2), padding=(1, 3)),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2)),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2)),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(128 * 4, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(192, dim_z),
            nn.LayerNorm(dim_z),
        )

    def forward(self, x):
        if self.use_dc_remove:
            x_dyn = x - x.mean(dim=-1, keepdim=True)
            x_dyn = x_dyn / (x_dyn.std(dim=(1, 2, 3), keepdim=True) + 1e-6)
            x_lp = F.avg_pool2d(x_dyn, kernel_size=(1, 9), stride=(1, 1), padding=(0, 4))
            x_lp = x_lp / (x_lp.std(dim=(1, 2, 3), keepdim=True) + 1e-6)
            xin = torch.cat([x_dyn, x_lp], dim=1)
        else:
            xin = x
        feat = self.conv(xin)
        pyr = F.adaptive_avg_pool2d(feat, (1, 4)).flatten(1)
        return self.proj(pyr)


class BaselineModel(nn.Module):
    """Wrapper seragam untuk Naive CNN, Joint Autoencoder (C1/C5), dan DANN-R Invariant (C1/C3)."""

    def __init__(self, mode, n_classes=6, dim_z=72, in_antennas=3, n_source_domains=10):
        super().__init__()
        self.mode = mode
        # Naive CNN memproses CSI mentah tanpa DC-removal agar merefleksikan baseline naif (Stage A)
        use_dc_remove = mode != "naive_cnn"
        self.encoder = SharedCSIBackbone(in_antennas=in_antennas, dim_z=dim_z, use_dc_remove=use_dc_remove)
        self.classifier = nn.Sequential(
            nn.Linear(dim_z, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )
        if mode == "joint_ae":
            self.dec_fc = nn.Linear(dim_z, 128 * 4 * 16)
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.ConvTranspose2d(32, in_antennas, kernel_size=4, stride=2, padding=1),
            )
        elif mode == "dann_inv":
            self.dom_disc = nn.Sequential(
                nn.Linear(dim_z, 64),
                nn.GELU(),
                nn.Linear(64, max(2, n_source_domains)),
            )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z, target_hw):
        h = self.dec_fc(z).view(-1, 128, 4, 16)
        x_hat = self.decoder(h)
        return F.interpolate(x_hat, size=target_hw, mode="bilinear", align_corners=False)

    def classify(self, z):
        return self.classifier(z)


def run_linear_probe(X, target, seed=42):
    if len(np.unique(target)) < 2:
        return float("nan")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, target, test_size=0.3, random_state=seed, stratify=target
    )
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    clf.fit(X_tr, y_tr)
    return float(accuracy_score(y_te, clf.predict(X_te)))


def paired_bootstrap_ci(y_true, pred_a, pred_b, n_resamples=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    corr_a = (pred_a == y_true).astype(np.float64)
    corr_b = (pred_b == y_true).astype(np.float64)
    diff_obs = float(corr_a.mean() - corr_b.mean())
    idx = rng.integers(0, n, size=(n_resamples, n))
    diffs = corr_a[idx].mean(axis=1) - corr_b[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return diff_obs, float(ci_lo), float(ci_hi)


def mcnemar_test(y_true, pred_a, pred_b):
    ca = pred_a == y_true
    cb = pred_b == y_true
    n11 = int(np.sum(ca & cb))
    n10 = int(np.sum(ca & ~cb))
    n01 = int(np.sum(~ca & cb))
    n00 = int(np.sum(~ca & ~cb))
    disc = n10 + n01
    if disc == 0:
        return 1.0, (n10, n01), 0.0
    res = mcnemar([[n11, n10], [n01, n00]], exact=True)
    cohens_g = (n10 / disc) - 0.5
    return float(res.pvalue), (n10, n01), float(cohens_g)


def train_baseline(mode, train_ds, src_dom_remap, n_classes, n_source_domains, args, device, ckpt_path):
    use_amp = device.type == "cuda"
    model = BaselineModel(
        mode=mode,
        n_classes=n_classes,
        dim_z=72,
        n_source_domains=n_source_domains,
    ).to(device)

    if os.path.exists(ckpt_path) and not args.force:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        print(f"[{mode}] Memuat checkpoint tersimpan: {ckpt_path}", flush=True)
        return model, ckpt.get("train_minutes", 0.0)

    seed_everything(args.seed)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    print(f"\n>>> Training Baseline [{mode}] | Epochs={args.epochs} | Samples={len(train_ds)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        prog = float(epoch - 1) / max(1.0, float(args.epochs - 1))
        grl_alpha = float(2.0 / (1.0 + math.exp(-8.0 * prog)) - 1.0)

        for x, y, d in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            d_local = src_dom_remap[d.to(device, non_blocking=True)]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                z = model.encode(x)
                logits = model.classify(z)
                l_cls = F.cross_entropy(logits, y, label_smoothing=0.05)

                if mode == "naive_cnn":
                    loss = l_cls
                elif mode == "joint_ae":
                    x_aug = physics_augment(x)
                    z_aug = model.encode(x_aug)
                    x_hat = model.decode(z, target_hw=(x.size(2), x.size(3)))
                    l_rec = F.mse_loss(x_hat, x)
                    l_con = F.mse_loss(F.normalize(z.float(), dim=-1), F.normalize(z_aug.float(), dim=-1))
                    l_cls_aug = F.cross_entropy(model.classify(z_aug), y, label_smoothing=0.05)
                    loss = 0.5 * l_rec + 1.5 * (0.7 * l_cls + 0.3 * l_cls_aug) + 0.5 * l_con
                elif mode == "dann_inv":
                    x_aug = physics_augment(x)
                    z_aug = model.encode(x_aug)
                    l_cls_aug = F.cross_entropy(model.classify(z_aug), y, label_smoothing=0.05)
                    dom_logits = model.dom_disc(grad_reverse(z, grl_alpha * 1.0))
                    l_dom = F.cross_entropy(dom_logits, d_local)
                    loss = 1.5 * (0.7 * l_cls + 0.3 * l_cls_aug) + 0.5 * l_dom
                else:
                    raise ValueError(f"Mode baseline tidak dikenal: {mode}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            tot_loss += loss.item()

        scheduler.step()
        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"  [{mode}] Epoch {epoch:02d}/{args.epochs} | Loss={tot_loss/len(loader):.4f}", flush=True)

    elapsed_min = (time.time() - t0) / 60.0
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save({"model_state": model.state_dict(), "mode": mode, "train_minutes": elapsed_min}, ckpt_path)
    print(f"  [{mode}] Selesai ({elapsed_min:.2f} menit) -> {ckpt_path}", flush=True)
    model.eval()
    return model, elapsed_min


@torch.no_grad()
def extract_z_and_preds(model, X_all, device):
    model.eval()
    zs, preds = [], []
    for i in range(0, len(X_all), 64):
        xb = X_all[i : i + 64].to(device)
        zb = model.encode(xb)
        pb = model.classify(zb).argmax(dim=-1)
        zs.append(zb.cpu().numpy())
        preds.append(pb.cpu().numpy())
    return np.concatenate(zs, axis=0), np.concatenate(preds, axis=0)


def eval_fewshot(base_model, X_all, y_all, eval_indices, n_classes, k_shot, seed, device):
    """
    Evaluasi Few-Shot Prototype Matching & Few-Shot Fine-Tuning pada anggaran k-shot label target
    (diambil dari pool di luar eval_indices agar perbandingan pada eval_indices 100% berpasangan & adil).
    """
    rng = np.random.default_rng(seed + k_shot * 17)
    eval_mask = np.zeros(len(y_all), dtype=bool)
    eval_mask[eval_indices] = True
    # Pool support diambil dari sampel non-eval terlebih dahulu; jika kurang, ambil subset stratified kecil & catat
    support_pool = np.where(~eval_mask)[0]
    support_idx = []
    for c in range(n_classes):
        cand = support_pool[y_all[support_pool] == c]
        if len(cand) >= k_shot:
            chosen = rng.choice(cand, size=k_shot, replace=False)
        else:
            # Jika ref pool (tanpa label) tidak cukup memuat k_shot per kelas, ambil dari target di luar eval
            all_c = np.where(y_all == c)[0]
            chosen = rng.choice(all_c, size=k_shot, replace=False)
        support_idx.extend(chosen.tolist())
    support_idx = np.array(support_idx, dtype=np.int64)
    # Evaluasi strictly pada sampel yang TIDAK termasuk support_idx (anti-leakage mutlak!)
    sup_mask = np.zeros(len(y_all), dtype=bool)
    sup_mask[support_idx] = True
    fs_eval_idx = np.array([i for i in eval_indices if not sup_mask[i]], dtype=np.int64)

    # 1. Prototype Matching (cosine similarity terhadap k-shot class prototypes, tanpa backprop)
    t0 = time.time()
    base_model.eval()
    with torch.no_grad():
        z_sup = base_model.encode(X_all[support_idx].to(device))
        z_sup_n = F.normalize(z_sup.float(), dim=-1)
        y_sup = torch.from_numpy(y_all[support_idx]).to(device)
        protos = []
        for c in range(n_classes):
            protos.append(F.normalize(z_sup_n[y_sup == c].mean(dim=0, keepdim=True), dim=-1))
        protos = torch.cat(protos, dim=0)  # (C, D)

        preds_proto = []
        for i in range(0, len(fs_eval_idx), 64):
            zb = F.normalize(base_model.encode(X_all[fs_eval_idx[i : i + 64]].to(device)).float(), dim=-1)
            preds_proto.append(torch.matmul(zb, protos.T).argmax(dim=-1).cpu().numpy())
        pred_proto = np.concatenate(preds_proto)
    proto_sec = time.time() - t0

    # 2. Few-Shot Fine-Tuning (30 langkah AdamW pada classifier + lapisan akhir encoder dengan k-shot label)
    t1 = time.time()
    ft_model = copy.deepcopy(base_model).to(device)
    ft_model.train()
    ft_opt = torch.optim.AdamW(ft_model.parameters(), lr=5e-4, weight_decay=1e-4)
    sup_ds = TensorDataset(X_all[support_idx], torch.from_numpy(y_all[support_idx]))
    sup_loader = DataLoader(sup_ds, batch_size=min(32, len(support_idx)), shuffle=True)
    for _ in range(30):
        for xs, ys in sup_loader:
            xs, ys = xs.to(device), ys.to(device)
            ft_opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(ft_model.classify(ft_model.encode(xs)), ys)
            loss.backward()
            ft_opt.step()

    ft_model.eval()
    preds_ft = []
    with torch.no_grad():
        for i in range(0, len(fs_eval_idx), 64):
            xb = X_all[fs_eval_idx[i : i + 64]].to(device)
            preds_ft.append(ft_model.classify(ft_model.encode(xb)).argmax(dim=-1).cpu().numpy())
    pred_ft = np.concatenate(preds_ft)
    ft_sec = time.time() - t1

    y_fs = y_all[fs_eval_idx]
    return {
        "n_target_labels": int(len(support_idx)),
        "n_eval": int(len(fs_eval_idx)),
        "eval_indices": fs_eval_idx,
        "proto": {
            "acc": float(accuracy_score(y_fs, pred_proto)),
            "macro_f1": float(f1_score(y_fs, pred_proto, average="macro")),
            "adapt_seconds": float(proto_sec),
            "preds": pred_proto,
        },
        "finetune": {
            "acc": float(accuracy_score(y_fs, pred_ft)),
            "macro_f1": float(f1_score(y_fs, pred_ft, average="macro")),
            "adapt_seconds": float(ft_sec),
            "preds": pred_ft,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="RELAY Baseline Comparison Harness (Table 1 & Table 2)")
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--metadata", type=str, default=os.path.join(PROJECT_ROOT, "data", "metadata.csv"))
    parser.add_argument("--data_root", type=str, default=os.path.join(PROJECT_ROOT, "data", "widar_npy"))
    parser.add_argument("--split_col", type=str, default="room_id")
    parser.add_argument("--source_vals", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--target_vals", type=int, nargs="+", default=[3])
    parser.add_argument("--src_domain_col", type=str, default="room_loc")
    parser.add_argument("--domain_col", type=str, default="loc_id", help="Kolom domain probe C1 pada target")
    parser.add_argument("--n_classes", type=int, default=6)
    parser.add_argument("--n_time", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--n_ref_per_room", type=int, default=10)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--relay_ckpt", type=str, default=None, help="Checkpoint RELAY untuk paired McNemar test")
    parser.add_argument("--force", action="store_true", help="Latih ulang baseline meski checkpoint sudah ada")
    args = parser.parse_args()

    args.metadata = resolve_project_path(args.metadata, prefer_existing=True)
    args.data_root = resolve_project_path(args.data_root, prefer_existing=True)
    if args.relay_ckpt:
        args.relay_ckpt = resolve_project_path(args.relay_ckpt, prefer_existing=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    seed_everything(args.seed)

    # Muat source & target dataset SEKALI saja ke RAM untuk dipakai bersama seluruh baseline
    if args.dummy:
        train_ds = DummyWidarDataset(n_samples=1500, n_classes=args.n_classes, rooms=args.source_vals, seed=args.seed)
        target_ds = DummyWidarDataset(n_samples=800, n_classes=args.n_classes, rooms=args.target_vals, seed=args.seed + 999)
        src_dom_vals = sorted(set(int(v) for v in train_ds.d))
    else:
        train_ds = WidarCSIDataset(
            args.metadata,
            args.data_root,
            n_time=args.n_time,
            domain_col=args.src_domain_col,
            cache_ram=True,
            split_col=args.split_col,
            allowed_values=args.source_vals,
        )
        target_ds = WidarCSIDataset(
            args.metadata,
            args.data_root,
            n_time=args.n_time,
            domain_col=args.domain_col,
            cache_ram=True,
            split_col=args.split_col,
            allowed_values=args.target_vals,
        )
        src_dom_vals = sorted(set(int(v) for v in train_ds.d_arr))

    src_dom_remap = torch.full((max(src_dom_vals) + 1,), 0, dtype=torch.long, device=device)
    for local_i, g_d in enumerate(src_dom_vals):
        src_dom_remap[g_d] = local_i
    n_source_domains = max(2, len(src_dom_vals))

    # Siapkan tensor target & indeks evaluasi identik dengan eval_c1_c2.py
    t_loader = DataLoader(target_ds, batch_size=128, shuffle=False)
    all_x, all_y, all_d = [], [], []
    for x, y, d in t_loader:
        all_x.append(x)
        all_y.append(y.numpy())
        all_d.append(d.numpy())
    X_all = torch.cat(all_x, dim=0)
    y_all = np.concatenate(all_y)
    d_all = np.concatenate(all_d)

    rng = np.random.default_rng(args.seed)
    ref_indices = []
    for dom in np.unique(d_all):
        dom_idx = np.where(d_all == dom)[0]
        chosen = rng.choice(dom_idx, size=min(args.n_ref_per_room, max(1, len(dom_idx) // 4)), replace=False)
        ref_indices.extend(chosen.tolist())
    ref_mask = np.zeros(len(y_all), dtype=bool)
    ref_mask[ref_indices] = True
    eval_indices = np.where(~ref_mask)[0]
    y_eval = y_all[eval_indices]

    # Jika checkpoint RELAY diberikan, hitung prediksi RELAY pada eval_indices untuk paired statistical tests
    relay_preds_all = None
    relay_summary = None
    if args.relay_ckpt and os.path.exists(args.relay_ckpt):
        ckpt = torch.load(args.relay_ckpt, map_location=device, weights_only=False)
        ca = ckpt.get("args", {})
        relay_model = RELAYModel(
            n_classes=ca.get("n_classes", args.n_classes),
            dim_c=ca.get("dim_c", 64),
            dim_d=ca.get("dim_d", 8),
            n_source_domains=ca.get("n_source_domains", n_source_domains),
        ).to(device)
        relay_model.load_state_dict(ckpt["model_state"])
        relay_model.eval()
        mem = SpatialMemory(device=device)
        mem.insert(relay_model, X_all[ref_indices])
        r_preds_full = np.zeros(len(y_all), dtype=np.int64)
        with torch.no_grad():
            for i in range(0, len(y_all), 64):
                xb = X_all[i : i + 64].to(device)
                zc = relay_model.encode_content(xb)
                ctx, _, _ = mem.retrieve(xb, top_k=args.top_k, tau=args.tau)
                r_preds_full[i : i + 64] = relay_model.classify(zc, e_ctx=ctx).argmax(dim=-1).cpu().numpy()
        relay_preds_all = r_preds_full
        r_ev = r_preds_full[eval_indices]
        relay_summary = {
            "target_labels_required": 0,
            "unlabeled_ref_windows": int(len(ref_indices)),
            "train_minutes": ckpt.get("train_minutes", None),
            "acc": float(accuracy_score(y_eval, r_ev)),
            "macro_f1": float(f1_score(y_eval, r_ev, average="macro")),
        }

    tag = "dummy" if args.dummy else f"widar_{args.split_col}"
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints", "baselines")
    os.makedirs(ckpt_dir, exist_ok=True)

    results = {
        "split_col": args.split_col,
        "source_vals": args.source_vals,
        "target_vals": args.target_vals,
        "domain_col": args.domain_col,
        "seed": args.seed,
        "gpu_name": gpu_name,
        "n_eval": int(len(eval_indices)),
        "relay": relay_summary,
        "baselines": {},
    }

    trained_models = {}
    for mode in ["naive_cnn", "joint_ae", "dann_inv"]:
        ckpt_path = os.path.join(ckpt_dir, f"{mode}_{tag}_seed{args.seed}.pt")
        model, train_min = train_baseline(
            mode, train_ds, src_dom_remap, args.n_classes, n_source_domains, args, device, ckpt_path
        )
        trained_models[mode] = model
        z_all, preds_all = extract_z_and_preds(model, X_all, device)
        p_ev = preds_all[eval_indices]

        acc = float(accuracy_score(y_eval, p_ev))
        f1 = float(f1_score(y_eval, p_ev, average="macro"))
        probe_y = run_linear_probe(z_all, y_all, seed=args.seed)
        probe_d = run_linear_probe(z_all, d_all, seed=args.seed)

        paired = None
        if relay_preds_all is not None:
            r_ev = relay_preds_all[eval_indices]
            diff, ci_lo, ci_hi = paired_bootstrap_ci(y_eval, r_ev, p_ev, n_resamples=10000, seed=args.seed)
            pval, (n10, n01), cg = mcnemar_test(y_eval, r_ev, p_ev)
            paired = {
                "relay_minus_baseline": diff,
                "bootstrap_95ci": [ci_lo, ci_hi],
                "mcnemar_p_value": pval,
                "relay_wins_n10": n10,
                "baseline_wins_n01": n01,
                "cohens_g": cg,
            }

        results["baselines"][mode] = {
            "target_labels_required": 0,
            "train_minutes": float(train_min),
            "acc": acc,
            "macro_f1": f1,
            "c1_probe_z_to_activity": probe_y,
            "c1_probe_z_to_domain": None if np.isnan(probe_d) else probe_d,
            "paired_vs_relay": paired,
        }

    # Evaluasi Few-Shot (1-shot & 5-shot, memakai pretrained joint_ae encoder sebagai backbone)
    fs_backbone = trained_models["joint_ae"]
    for k_shot in [1, 5]:
        fs_out = eval_fewshot(fs_backbone, X_all, y_all, eval_indices, args.n_classes, k_shot, args.seed, device)
        fs_idx = fs_out["eval_indices"]
        y_fs = y_all[fs_idx]
        for sub_name, sub_key in [(f"fewshot_{k_shot}shot_proto", "proto"), (f"fewshot_{k_shot}shot_ft", "finetune")]:
            sub = fs_out[sub_key]
            paired = None
            if relay_preds_all is not None:
                r_fs = relay_preds_all[fs_idx]
                diff, ci_lo, ci_hi = paired_bootstrap_ci(y_fs, r_fs, sub["preds"], n_resamples=10000, seed=args.seed)
                pval, (n10, n01), cg = mcnemar_test(y_fs, r_fs, sub["preds"])
                paired = {
                    "relay_minus_baseline": diff,
                    "bootstrap_95ci": [ci_lo, ci_hi],
                    "mcnemar_p_value": pval,
                    "relay_wins_n10": n10,
                    "baseline_wins_n01": n01,
                    "cohens_g": cg,
                }
            results["baselines"][sub_name] = {
                "target_labels_required": fs_out["n_target_labels"],
                "adapt_seconds": sub["adapt_seconds"],
                "acc": sub["acc"],
                "macro_f1": sub["macro_f1"],
                "paired_vs_relay": paired,
            }

    # Cetak tabel perbandingan bersih siap baca
    print("\n==================================================================================")
    print(f" TABEL PERBANDINGAN BASELINE vs RELAY ({args.split_col}: {args.source_vals} -> {args.target_vals} | Seed {args.seed})")
    print("==================================================================================")
    print(f"{'Metode':<22} | {'Label Tgt':>9} | {'Acc (%)':>8} | {'F1 (%)':>8} | {'Probe z->y':>10} | {'Probe z->d':>10} | {'RELAY - Base (p-val)':>22}")
    print("-" * 105)
    for name, info in results["baselines"].items():
        py = f"{info['c1_probe_z_to_activity']*100:.2f}%" if "c1_probe_z_to_activity" in info else "-"
        pd_val = info.get("c1_probe_z_to_domain")
        pd_s = f"{pd_val*100:.2f}%" if pd_val is not None else "-"
        pv = info.get("paired_vs_relay")
        cmp_s = f"{pv['relay_minus_baseline']*100:+.2f}% (p={pv['mcnemar_p_value']:.4f})" if pv else "-"
        print(
            f"{name:<22} | {info['target_labels_required']:>9d} | {info['acc']*100:>7.2f}% | "
            f"{info['macro_f1']*100:>7.2f}% | {py:>10} | {pd_s:>10} | {cmp_s:>22}"
        )
    if relay_summary is not None:
        print("-" * 105)
        print(
            f"{'RELAY (Proposed)':<22} | {'0 (ref)':>9} | {relay_summary['acc']*100:>7.2f}% | "
            f"{relay_summary['macro_f1']*100:>7.2f}% | {'(lihat C1)':>10} | {'(lihat C1)':>10} | {'[REFERENCE]':>22}"
        )

    out_dir = os.path.join(PROJECT_ROOT, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, f"baselines_{tag}_seed{args.seed}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Audit] Hasil perbandingan baseline disimpan ke {out_json}", flush=True)


if __name__ == "__main__":
    main()
