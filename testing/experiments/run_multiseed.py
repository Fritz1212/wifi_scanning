"""
Runner & Agregator Multi-Seed (Langkah 6 Tahap 4 & Section IV.D Proposal RELAY).

Menjalankan train_stage1.py + eval_c1_c2.py pada >= 5 random seeds, melewati seed yang
sudah selesai secara default (crash-recoverable sesuai HANDOFF.md), lalu melaporkan
mean ± std untuk seluruh metrik C1 dan C2 ke terminal dan analysis/multiseed_summary.json.

Contoh:
    # Mode sanity check multi-seed (dummy):
    python experiments/run_multiseed.py --dummy --epochs 20 --seeds 0 1 2 3 4

    # Mode eksperimen Widar3.0 penuh:
    python experiments/run_multiseed.py --source_rooms 1 2 --target_rooms 3 --domain_col loc_id --epochs 50 --seeds 0 1 2 3 4
"""

import argparse
import json
import os
import subprocess
import sys
import numpy as np


def fmt_mean_std(vals, pct=True):
    arr = np.array([v for v in vals if v is not None and not np.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return "N/A"
    scale = 100.0 if pct else 1.0
    suffix = "%" if pct else ""
    mean = float(arr.mean() * scale)
    std = float(arr.std(ddof=1) * scale) if len(arr) > 1 else 0.0
    return f"{mean:.2f} ± {std:.2f}{suffix}"


def main():
    parser = argparse.ArgumentParser(description="RELAY Multi-Seed Runner & Aggregator (>= 5 seeds)")
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--source_rooms", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--target_rooms", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--domain_col", type=str, default="room_id")
    parser.add_argument("--metadata", type=str, default="data/metadata.csv")
    parser.add_argument("--data_root", type=str, default="data/widar_npy")
    parser.add_argument("--n_classes", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda1", type=float, default=1.0)
    parser.add_argument("--lambda2", type=float, default=10.0)
    parser.add_argument("--lambda3", type=float, default=1.0)
    parser.add_argument("--n_ref_per_room", type=int, default=10)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--delta", type=float, default=0.5)
    parser.add_argument("--oom_rooms", type=int, nargs="*", default=None)
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    parser.add_argument("--force", action="store_true", help="Latih ulang meski checkpoint seed sudah ada")
    args = parser.parse_args()

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    train_script = os.path.join(project_root, "experiments", "train_stage1.py")
    eval_script = os.path.join(project_root, "experiments", "eval_c1_c2.py")

    def resolve_path(p, prefer_existing=False):
        if os.path.isabs(p):
            return p
        if prefer_existing and os.path.exists(p):
            return os.path.abspath(p)
        return os.path.join(project_root, p)

    metadata_path = resolve_path(args.metadata, prefer_existing=True)
    data_root_path = resolve_path(args.data_root, prefer_existing=True)
    out_dir_path = resolve_path(args.out_dir, prefer_existing=False)
    analysis_dir = os.path.join(project_root, "analysis")
    os.makedirs(out_dir_path, exist_ok=True)
    os.makedirs(analysis_dir, exist_ok=True)

    tag = "dummy" if args.dummy else "widar"
    per_seed_results = []

    for seed in args.seeds:
        ckpt_path = os.path.join(out_dir_path, f"relay_{tag}_seed{seed}.pt")
        json_path = os.path.join(analysis_dir, f"eval_c1_c2_{tag}_seed{seed}.json")

        if not os.path.exists(ckpt_path) or args.force:
            seed_ckpt_default = os.path.join(out_dir_path, f"relay_seed{seed}.pt")
            cmd_train = [
                sys.executable,
                train_script,
                "--metadata",
                metadata_path,
                "--data_root",
                data_root_path,
                "--source_rooms",
                *[str(r) for r in args.source_rooms],
                "--domain_col",
                args.domain_col,
                "--n_classes",
                str(args.n_classes),
                "--epochs",
                str(args.epochs),
                "--batch_size",
                str(args.batch_size),
                "--lr",
                str(args.lr),
                "--lambda1",
                str(args.lambda1),
                "--lambda2",
                str(args.lambda2),
                "--lambda3",
                str(args.lambda3),
                "--seed",
                str(seed),
                "--out_dir",
                out_dir_path,
            ]
            if args.dummy:
                cmd_train.append("--dummy")
            print(f"\n>>> [Seed {seed}] Menjalankan Stage 1 Training...")
            subprocess.run(cmd_train, cwd=project_root, check=True)
            if os.path.exists(seed_ckpt_default) and seed_ckpt_default != ckpt_path:
                os.replace(seed_ckpt_default, ckpt_path)
        else:
            print(f"\n>>> [Seed {seed}] Checkpoint sudah ada ({ckpt_path}), lanjut evaluasi.")

        cmd_eval = [
            sys.executable,
            eval_script,
            "--ckpt",
            ckpt_path,
            "--metadata",
            metadata_path,
            "--data_root",
            data_root_path,
            "--target_rooms",
            *[str(r) for r in args.target_rooms],
            "--domain_col",
            args.domain_col,
            "--n_ref_per_room",
            str(args.n_ref_per_room),
            "--top_k",
            str(args.top_k),
            "--tau",
            str(args.tau),
            "--delta",
            str(args.delta),
            "--seed",
            str(seed),
            "--out_json",
            json_path,
        ]
        if args.dummy:
            cmd_eval.append("--dummy")
        if args.oom_rooms:
            cmd_eval.extend(["--oom_rooms", *[str(r) for r in args.oom_rooms]])

        print(f">>> [Seed {seed}] Menjalankan Evaluasi C1 & C2...")
        subprocess.run(cmd_eval, cwd=project_root, check=True)

        with open(json_path, "r", encoding="utf-8") as f:
            per_seed_results.append(json.load(f))

    # Agregasi lintas seed
    zc_y = [r["c1_disentanglement"]["probe_zc_to_activity"] for r in per_seed_results]
    zd_y = [r["c1_disentanglement"]["probe_zd_to_activity"] for r in per_seed_results]
    zd_d = [r["c1_disentanglement"]["probe_zd_to_domain"] for r in per_seed_results]
    zc_d = [r["c1_disentanglement"]["probe_zc_to_domain"] for r in per_seed_results]
    hsics = [r["c1_disentanglement"]["empirical_hsic"] for r in per_seed_results]

    acc_free = [r["c2_memory_ablation"]["acc_memory_free"] for r in per_seed_results]
    f1_free = [r["c2_memory_ablation"]["f1_memory_free"] for r in per_seed_results]
    acc_mem = [r["c2_memory_ablation"]["acc_with_memory"] for r in per_seed_results]
    f1_mem = [r["c2_memory_ablation"]["f1_with_memory"] for r in per_seed_results]
    deltas = [r["c2_memory_ablation"]["delta_acc"] for r in per_seed_results]
    train_mins = [r.get("train_minutes") or 0.0 for r in per_seed_results]
    total_gpu_hours = float(sum(train_mins) / 60.0)

    print("\n==============================================================")
    print(f" RINGKASAN MULTI-SEED ({len(args.seeds)} SEEDS: {args.seeds}) | MODE: {tag.upper()}")
    print("==============================================================")
    print(f"[C1] Probe z^c -> Aktivitas : {fmt_mean_std(zc_y)}")
    print(f"[C1] Probe z^d -> Aktivitas : {fmt_mean_std(zd_y)}")
    print(f"[C1] Probe z^d -> Domain    : {fmt_mean_std(zd_d)}")
    print(f"[C1] Probe z^c -> Domain    : {fmt_mean_std(zc_d)}")
    print(f"[C1] Empirical HSIC         : {fmt_mean_std(hsics, pct=False)}")
    print("--------------------------------------------------------------")
    print(f"[C2] Memory-Free Acc        : {fmt_mean_std(acc_free)} | Macro-F1: {fmt_mean_std(f1_free)}")
    print(f"[C2] RELAY (Memory) Acc     : {fmt_mean_std(acc_mem)} | Macro-F1: {fmt_mean_std(f1_mem)}")
    print(f"[C2] Delta Acc (Mem - Free) : {fmt_mean_std(deltas)}")
    print(f"[HW] Total GPU Hours        : {total_gpu_hours:.4f} jam ({per_seed_results[0].get('gpu_name')})")

    summary_out = os.path.join(analysis_dir, f"multiseed_summary_{tag}.json")
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": tag,
                "seeds": args.seeds,
                "gpu_name": per_seed_results[0].get("gpu_name"),
                "total_gpu_hours": total_gpu_hours,
                "c1_summary": {
                    "probe_zc_to_activity": fmt_mean_std(zc_y),
                    "probe_zd_to_activity": fmt_mean_std(zd_y),
                    "probe_zd_to_domain": fmt_mean_std(zd_d),
                    "probe_zc_to_domain": fmt_mean_std(zc_d),
                    "empirical_hsic": fmt_mean_std(hsics, pct=False),
                },
                "c2_summary": {
                    "acc_memory_free": fmt_mean_std(acc_free),
                    "f1_memory_free": fmt_mean_std(f1_free),
                    "acc_with_memory": fmt_mean_std(acc_mem),
                    "f1_with_memory": fmt_mean_std(f1_mem),
                    "delta_acc": fmt_mean_std(deltas),
                },
                "per_seed": per_seed_results,
            },
            f,
            indent=2,
        )
    print(f"[Audit] Ringkasan multi-seed disimpan ke {summary_out}")


if __name__ == "__main__":
    main()
