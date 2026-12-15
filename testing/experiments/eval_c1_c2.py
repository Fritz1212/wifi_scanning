import argparse
import json
import os
import sys
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from src.dataset import DummyWidarDataset, WidarCSIDataset
from src.model import RELAYModel, SpatialMemory, hsic_loss


def resolve_project_path(path, prefer_existing=False):
    if os.path.isabs(path):
        return path
    if prefer_existing and os.path.exists(path):
        return os.path.abspath(path)
    return os.path.join(PROJECT_ROOT, path)


def run_linear_probe(X, target, seed=42):
    """Latih linear probe pada held-out target domain (split 70/30 stratified)."""
    if len(np.unique(target)) < 2:
        return float("nan")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, target, test_size=0.3, random_state=seed, stratify=target
    )
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    clf.fit(X_tr, y_tr)
    return float(accuracy_score(y_te, clf.predict(X_te)))


def paired_bootstrap_ci(y_true, pred_a, pred_b, n_resamples=10000, seed=42):
    """Hitung selisih akurasi (A - B) beserta 95% CI dengan paired bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    corr_a = (pred_a == y_true).astype(np.float64)
    corr_b = (pred_b == y_true).astype(np.float64)
    diff_obs = float(corr_a.mean() - corr_b.mean())

    idx = rng.integers(0, n, size=(n_resamples, n))
    diffs = corr_a[idx].mean(axis=1) - corr_b[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return diff_obs, float(ci_low), float(ci_high)


def mcnemar_test(y_true, pred_mem, pred_free):
    """McNemar's exact test + Cohen's g effect size untuk sampel uji identik (Section IV.D)."""
    c_mem = pred_mem == y_true
    c_free = pred_free == y_true
    n11 = int(np.sum(c_mem & c_free))
    n10 = int(np.sum(c_mem & ~c_free))  # Memori benar, Free salah
    n01 = int(np.sum(~c_mem & c_free))  # Memori salah, Free benar
    n00 = int(np.sum(~c_mem & ~c_free))

    discordant = n10 + n01
    if discordant == 0:
        return 1.0, (n10, n01), 0.0
    res = mcnemar([[n11, n10], [n01, n00]], exact=True)
    # Cohen's g = (n10 / (n10 + n01)) - 0.5, rentang [-0.5, +0.5]
    cohens_g = (n10 / discordant) - 0.5
    return float(res.pvalue), (n10, n01), float(cohens_g)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="RELAY Evaluation: C1 (Linear Probe) & C2 (Memory Ablation)")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--metadata", type=str, default=os.path.join(PROJECT_ROOT, "data", "metadata.csv"))
    parser.add_argument("--data_root", type=str, default=os.path.join(PROJECT_ROOT, "data", "widar_npy"))
    parser.add_argument(
        "--target_rooms",
        type=int,
        nargs="+",
        default=[2, 3],
        help="Minimal 2 ruang agar probe domain C1 berjalan (atau ganti --domain_col)",
    )
    parser.add_argument(
        "--split_col",
        type=str,
        default="room_id",
        help="Kolom protokol split: room_id (cross-room), loc_id (cross-loc), orient_id (cross-orient), user_id (cross-user)",
    )
    parser.add_argument(
        "--target_vals",
        type=int,
        nargs="+",
        default=None,
        help="Nilai target pada --split_col (default mengikuti --target_rooms)",
    )
    parser.add_argument(
        "--domain_col",
        type=str,
        default="room_id",
        help="Kolom domain untuk probe C1 (room_id / loc_id / orient_id / user_id / room_loc)",
    )
    parser.add_argument(
        "--n_ref_per_room",
        type=int,
        default=10,
        help="Jumlah window referensi tanpa label per domain/ruangan untuk memori M",
    )
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument(
        "--delta",
        type=float,
        default=-1.0,
        help="Threshold Out-of-Memory (Algorithm 1); < 0 = kalibrasi konformal otomatis dari memori M",
    )
    parser.add_argument("--no_cache_ram", action="store_true")
    parser.add_argument(
        "--oom_rooms",
        type=int,
        nargs="*",
        default=None,
        help="Opsional (C4): daftar ruangan yang sengaja ditahan dari memori M untuk uji deteksi OOM",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=str, default=None, help="Simpan hasil JSON ke testing/analysis/")
    args = parser.parse_args()

    target_vals = args.target_vals if args.target_vals is not None else args.target_rooms
    args.ckpt = resolve_project_path(args.ckpt, prefer_existing=True)
    args.metadata = resolve_project_path(args.metadata, prefer_existing=True)
    args.data_root = resolve_project_path(args.data_root, prefer_existing=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    n_classes = ckpt_args.get("n_classes", 6)
    dim_c = ckpt_args.get("dim_c", 64)
    dim_d = ckpt_args.get("dim_d", 64)
    n_time = ckpt_args.get("n_time", 256)
    n_source_domains = ckpt_args.get("n_source_domains", 12)

    model = RELAYModel(
        n_classes=n_classes,
        dim_c=dim_c,
        dim_d=dim_d,
        n_source_domains=n_source_domains,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()  # Bobot dibekukan sepenuhnya (Algorithm 1)

    if args.dummy:
        target_ds = DummyWidarDataset(
            n_samples=800,
            n_classes=n_classes,
            rooms=target_vals,
            n_time=n_time,
            seed=args.seed + 999,
        )
    else:
        target_ds = WidarCSIDataset(
            args.metadata,
            args.data_root,
            n_time=n_time,
            domain_col=args.domain_col,
            cache_ram=not args.no_cache_ram,
            split_col=args.split_col,
            allowed_values=target_vals,
        )

    loader = DataLoader(target_ds, batch_size=64, shuffle=False)

    # Kumpulkan semua sampel target
    all_x, all_y, all_d, all_zc, all_zd = [], [], [], [], []
    for x, y, d in loader:
        zc, zd = model.encode(x.to(device))
        all_x.append(x)
        all_y.append(y.numpy())
        all_d.append(d.numpy())
        all_zc.append(zc.cpu().numpy())
        all_zd.append(zd.cpu().numpy())

    X_all = torch.cat(all_x, dim=0)
    y_all = np.concatenate(all_y)
    d_all = np.concatenate(all_d)
    zc_all = np.concatenate(all_zc)
    zd_all = np.concatenate(all_zd)

    # ==========================================================
    # EKSPERIMEN C1: DISENTANGLEMENT DIAGNOSTICS (TABEL 2)
    # ==========================================================
    acc_zc_y = run_linear_probe(zc_all, y_all, seed=args.seed)
    acc_zd_y = run_linear_probe(zd_all, y_all, seed=args.seed)
    acc_zd_d = run_linear_probe(zd_all, d_all, seed=args.seed)
    acc_zc_d = run_linear_probe(zc_all, d_all, seed=args.seed)

    n_domains = max(len(np.unique(d_all)), 1)
    # Estimasi HSIC empiris pada subset target (maks 512 sampel agar cepat)
    n_sub = min(512, len(zc_all))
    emp_hsic = hsic_loss(
        torch.from_numpy(zc_all[:n_sub]),
        torch.from_numpy(zd_all[:n_sub]),
    ).item()

    print("\n================ HASIL C1 (DISENTANGLEMENT) ================")
    print(f"Probe z^c -> Aktivitas (Target: TINGGI) : {acc_zc_y*100:.2f}%")
    print(
        f"Probe z^d -> Aktivitas (Target: RENDAH) : {acc_zd_y*100:.2f}% "
        f"(Chance: {100.0/n_classes:.2f}%)"
    )
    if np.isnan(acc_zd_d):
        print("Probe Domain dilewati (hanya 1 domain di target; gunakan >=2 ruang atau --domain_col loc_id)")
    else:
        print(f"Probe z^d -> Domain    (Target: TINGGI) : {acc_zd_d*100:.2f}% (Chance: {100.0/n_domains:.2f}%)")
        print(f"Probe z^c -> Domain    (Target: RENDAH) : {acc_zc_d*100:.2f}%")
    print(f"Empirical HSIC(z^c, z^d)                : {emp_hsic:.6f}")

    # ==========================================================
    # EKSPERIMEN C2: MEMORY-FREE ABLATION (FIGURE 2)
    # ==========================================================
    # Pisahkan sampel referensi tanpa label (untuk isi memori M) dari sampel evaluasi (anti-leakage)
    rng = np.random.default_rng(args.seed)
    ref_indices = []
    for room in np.unique(d_all):
        room_idx = np.where(d_all == room)[0]
        chosen = rng.choice(
            room_idx,
            size=min(args.n_ref_per_room, max(1, len(room_idx) // 4)),
            replace=False,
        )
        ref_indices.extend(chosen.tolist())

    ref_mask = np.zeros(len(y_all), dtype=bool)
    ref_mask[ref_indices] = True
    eval_indices = np.where(~ref_mask)[0]

    # Populasi Memori Spasial M tanpa label aktivitas
    memory = SpatialMemory(device=device)
    memory.insert(model, X_all[ref_indices])
    eff_delta = memory.calibrate_threshold(quantile=0.02, margin=0.02) if args.delta < 0 else args.delta

    # Inferensi pada eval_indices: (A) RELAY + Memory vs (B) Memory-Free Ablation
    preds_mem, preds_free, oom_flags_in, max_sims_in = [], [], [], []
    for i in range(0, len(eval_indices), 64):
        idx_b = eval_indices[i : i + 64]
        xb = X_all[idx_b].to(device)
        zc_b, _ = model.encode(xb)

        # Mode 1: Tanpa Memori (C2 Ablation)
        logits_free = model.classify(zc_b, e_ctx=None)
        preds_free.append(logits_free.argmax(dim=-1).cpu().numpy())

        # Mode 2: Dengan Spatial Retrieval Memory (Algorithm 1)
        ctx_b, oom_b, sim_b = memory.retrieve(
            xb, top_k=args.top_k, tau=args.tau, delta=eff_delta
        )
        logits_mem = model.classify(zc_b, e_ctx=ctx_b)
        preds_mem.append(logits_mem.argmax(dim=-1).cpu().numpy())
        oom_flags_in.append(oom_b.cpu().numpy())
        max_sims_in.append(sim_b.cpu().numpy())

    y_eval = y_all[eval_indices]
    d_eval = d_all[eval_indices]
    pred_free = np.concatenate(preds_free)
    pred_mem = np.concatenate(preds_mem)
    oom_in = np.concatenate(oom_flags_in)
    sim_in = np.concatenate(max_sims_in)

    acc_free = float(accuracy_score(y_eval, pred_free))
    f1_free = float(f1_score(y_eval, pred_free, average="macro"))
    acc_mem = float(accuracy_score(y_eval, pred_mem))
    f1_mem = float(f1_score(y_eval, pred_mem, average="macro"))

    diff, ci_lo, ci_hi = paired_bootstrap_ci(
        y_eval, pred_mem, pred_free, n_resamples=10000, seed=args.seed
    )
    p_val, (n10, n01), cohens_g = mcnemar_test(y_eval, pred_mem, pred_free)

    # Breakdown per-lingkungan (untuk Figure 2)
    per_room = {}
    for room in np.unique(d_eval):
        m_r = d_eval == room
        per_room[int(room)] = {
            "n_eval": int(m_r.sum()),
            "acc_free": float(accuracy_score(y_eval[m_r], pred_free[m_r])),
            "acc_mem": float(accuracy_score(y_eval[m_r], pred_mem[m_r])),
            "f1_free": float(f1_score(y_eval[m_r], pred_free[m_r], average="macro")),
            "f1_mem": float(f1_score(y_eval[m_r], pred_mem[m_r], average="macro")),
        }

    print("\n================ HASIL C2 (MEMORY ABLATION) ================")
    print(f"Memory-Free (Disabled)  -> Acc: {acc_free*100:.2f}% | Macro-F1: {f1_free*100:.2f}%")
    print(f"RELAY (With Memory)     -> Acc: {acc_mem*100:.2f}% | Macro-F1: {f1_mem*100:.2f}%")
    print(
        f"Delta Acc (Mem - Free)  -> {diff*100:+.2f}% "
        f"(95% CI: [{ci_lo*100:+.2f}%, {ci_hi*100:+.2f}%])"
    )
    print(
        f"McNemar's Exact Test    -> p = {p_val:.5f} "
        f"(Menang={n10}, Kalah={n01}, Cohen's g={cohens_g:+.3f})"
    )
    print(
        f"In-Memory OOM False Alarm (delta={eff_delta:.3f}): "
        f"{oom_in.mean()*100:.2f}% (Mean MaxSim={sim_in.mean():.3f})"
    )

    # Opsional C4: Uji ruangan asing yang sengaja tidak dimasukkan ke memori M
    c4_result = None
    if args.oom_rooms:
        if args.dummy:
            oom_ds = DummyWidarDataset(
                n_samples=300,
                n_classes=n_classes,
                rooms=args.oom_rooms,
                n_time=n_time,
                seed=args.seed + 2026,
            )
        else:
            oom_ds = WidarCSIDataset(
                args.metadata,
                args.data_root,
                allowed_rooms=args.oom_rooms,
                n_time=n_time,
                domain_col=args.domain_col,
                cache_ram=not args.no_cache_ram,
            )
        oom_loader = DataLoader(oom_ds, batch_size=64, shuffle=False)
        oom_flags_out, oom_sims_out = [], []
        for xo, _, _ in oom_loader:
            _, flag_o, sim_o = memory.retrieve(
                xo.to(device), top_k=args.top_k, tau=args.tau, delta=eff_delta
            )
            oom_flags_out.append(flag_o.cpu().numpy())
            oom_sims_out.append(sim_o.cpu().numpy())
        flags_out = np.concatenate(oom_flags_out)
        sims_out = np.concatenate(oom_sims_out)
        c4_result = {
            "withheld_rooms": args.oom_rooms,
            "delta": eff_delta,
            "oom_flag_rate": float(flags_out.mean()),
            "in_memory_false_alarm_rate": float(oom_in.mean()),
            "withheld_mean_max_sim": float(sims_out.mean()),
            "in_memory_mean_max_sim": float(sim_in.mean()),
        }
        print("\n================ HASIL C4 (OUT-OF-MEMORY) ==================")
        print(
            f"Withheld Rooms {args.oom_rooms} Flag Rate : {flags_out.mean()*100:.2f}% "
            f"(Mean MaxSim={sims_out.mean():.3f})"
        )
        print(
            f"In-Memory False Alarm Rate     : {oom_in.mean()*100:.2f}% "
            f"(Mean MaxSim={sim_in.mean():.3f})"
        )

    out_json = args.out_json
    if out_json is None:
        analysis_dir = os.path.join(PROJECT_ROOT, "analysis")
        os.makedirs(analysis_dir, exist_ok=True)
        tag = "dummy" if args.dummy else f"widar_{args.split_col}"
        out_json = os.path.join(analysis_dir, f"eval_c1_c2_{tag}_seed{args.seed}.json")
    else:
        out_json = resolve_project_path(out_json, prefer_existing=False)
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)

    summary = {
        "seed": args.seed,
        "dummy": args.dummy,
        "split_col": args.split_col,
        "target_vals": target_vals,
        "checkpoint": args.ckpt,
        "gpu_name": ckpt.get("gpu_name", "unknown"),
        "train_minutes": ckpt.get("train_minutes", None),
        "peak_vram_mb": ckpt.get("peak_vram_mb", None),
        "target_rooms": args.target_rooms,
        "n_ref_per_room": args.n_ref_per_room,
        "effective_delta": eff_delta,
        "c1_disentanglement": {
            "probe_zc_to_activity": acc_zc_y,
            "probe_zd_to_activity": acc_zd_y,
            "activity_chance_level": 1.0 / n_classes,
            "probe_zd_to_domain": None if np.isnan(acc_zd_d) else acc_zd_d,
            "probe_zc_to_domain": None if np.isnan(acc_zc_d) else acc_zc_d,
            "empirical_hsic": emp_hsic,
        },
        "c2_memory_ablation": {
            "acc_memory_free": acc_free,
            "f1_memory_free": f1_free,
            "acc_with_memory": acc_mem,
            "f1_with_memory": f1_mem,
            "delta_acc": diff,
            "bootstrap_95ci": [ci_lo, ci_hi],
            "mcnemar_p_value": p_val,
            "mcnemar_wins_n10": n10,
            "mcnemar_losses_n01": n01,
            "cohens_g": cohens_g,
            "per_room": per_room,
        },
        "c4_out_of_memory": c4_result,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Audit] Ringkasan metrik disimpan ke {out_json}")


if __name__ == "__main__":
    main()
