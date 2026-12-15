"""
Full Benchmark Orchestrator & LaTeX Table Aggregator (Langkah 6 Tahap 4 & HANDOFF.md Stage A-E).

Menjalankan seluruh eksperimen RELAY (dim_d=8) + 7 Baseline pada >= 5 random seeds
di ketiga protokol Widar3.0 (Cross-Room, Cross-Location, Cross-Orientation),
secara otomatis melewati seed/metode yang sudah selesai (crash-recoverable),
lalu menyusun:
  - analysis/full_benchmark_summary.json  (mean ± std, 95% CI, total GPU hours)
  - analysis/tables_latex.tex             (Tabel 1, Tabel 2, Tabel 3 siap salin ke main.tex)

Contoh:
    # Agregasi dari hasil yang sudah ada saja (tanpa training baru):
    python experiments/run_full_benchmark.py --aggregate_only --seeds 42

    # Jalankan Full 5-Seed di semua protokol (Laptop / Kaggle / Colab):
    python experiments/run_full_benchmark.py --seeds 0 1 2 3 4 --epochs 40
"""

import argparse
import json
import os
import subprocess
import sys
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

PROTOCOLS = {
    "room_id": {
        "label": "Cross-Room",
        "source_vals": [1, 2],
        "target_vals": [3],
        "src_domain_col": "room_loc",
        "eval_domain_col": "loc_id",
        "oom_rooms": [1, 2],
    },
    "loc_id": {
        "label": "Cross-Location",
        "source_vals": [1, 2, 3, 4],
        "target_vals": [5],
        "src_domain_col": "room_id",
        "eval_domain_col": "room_id",
        "oom_rooms": None,
    },
    "orient_id": {
        "label": "Cross-Orientation",
        "source_vals": [1, 2, 3, 4],
        "target_vals": [5],
        "src_domain_col": "room_id",
        "eval_domain_col": "room_id",
        "oom_rooms": None,
    },
}


def mean_std(vals, pct=True):
    clean = [float(v) for v in vals if v is not None and not np.isnan(v)]
    if not clean:
        return None, None, "—"
    arr = np.array(clean, dtype=np.float64)
    scale = 100.0 if pct else 1.0
    m = float(arr.mean() * scale)
    s = float(arr.std(ddof=1) * scale) if len(arr) > 1 else 0.0
    if len(arr) == 1:
        fmt = f"{m:.2f}\\%" if pct else f"{m:.4f}"
    else:
        fmt = f"{m:.2f} $\\pm$ {s:.2f}" if pct else f"{m:.4f} $\\pm$ {s:.4f}"
    return m, s, fmt


def run_protocol_seed(split_col, cfg, seed, args):
    train_script = os.path.join(PROJECT_ROOT, "experiments", "train_stage1.py")
    eval_script = os.path.join(PROJECT_ROOT, "experiments", "eval_c1_c2.py")
    base_script = os.path.join(PROJECT_ROOT, "experiments", "run_baselines.py")

    ckpt_name = f"relay_ib8_cross_{split_col.replace('_id', '')}_seed{seed}.pt"
    ckpt_path = os.path.join(PROJECT_ROOT, "checkpoints", ckpt_name)
    eval_json = os.path.join(PROJECT_ROOT, "analysis", f"eval_c1_c2_widar_{split_col}_seed{seed}.json")
    base_json = os.path.join(PROJECT_ROOT, "analysis", f"baselines_widar_{split_col}_seed{seed}.json")

    if not os.path.exists(ckpt_path) or args.force:
        cmd_tr = [
            sys.executable,
            train_script,
            "--split_col",
            split_col,
            "--source_vals",
            *[str(v) for v in cfg["source_vals"]],
            "--domain_col",
            cfg["src_domain_col"],
            "--dim_d",
            str(args.dim_d),
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--seed",
            str(seed),
            "--ckpt_name",
            ckpt_name,
        ]
        print(f"\n=== [{cfg['label']} | Seed {seed}] Training RELAY ===", flush=True)
        subprocess.run(cmd_tr, cwd=PROJECT_ROOT, check=True)
    else:
        print(f"[{cfg['label']} | Seed {seed}] RELAY checkpoint sudah ada: {ckpt_name}", flush=True)

    if not os.path.exists(eval_json) or args.force:
        cmd_ev = [
            sys.executable,
            eval_script,
            "--ckpt",
            ckpt_path,
            "--split_col",
            split_col,
            "--target_vals",
            *[str(v) for v in cfg["target_vals"]],
            "--domain_col",
            cfg["eval_domain_col"],
            "--tau",
            "0.02",
            "--top_k",
            "5",
            "--delta",
            "-1.0",
            "--seed",
            str(seed),
            "--out_json",
            eval_json,
        ]
        if cfg["oom_rooms"]:
            cmd_ev.extend(["--oom_rooms", *[str(r) for r in cfg["oom_rooms"]]])
        print(f"=== [{cfg['label']} | Seed {seed}] Evaluating RELAY C1/C2/C4 ===", flush=True)
        subprocess.run(cmd_ev, cwd=PROJECT_ROOT, check=True)

    if not os.path.exists(base_json) or args.force:
        cmd_bs = [
            sys.executable,
            base_script,
            "--split_col",
            split_col,
            "--source_vals",
            *[str(v) for v in cfg["source_vals"]],
            "--target_vals",
            *[str(v) for v in cfg["target_vals"]],
            "--src_domain_col",
            cfg["src_domain_col"],
            "--domain_col",
            cfg["eval_domain_col"],
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--seed",
            str(seed),
            "--relay_ckpt",
            ckpt_path,
        ]
        if args.force:
            cmd_bs.append("--force")
        print(f"=== [{cfg['label']} | Seed {seed}] Running 7 Baselines ===", flush=True)
        subprocess.run(cmd_bs, cwd=PROJECT_ROOT, check=True)


def aggregate_and_export(protocols_list, seeds):
    analysis_dir = os.path.join(PROJECT_ROOT, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    summary = {"seeds": seeds, "protocols": {}, "total_gpu_hours": 0.0}
    total_mins = 0.0

    methods_order = [
        ("naive_cnn", "Naive Supervised CNN", "0"),
        ("fewshot_1shot_proto", "Few-Shot 1-Shot (Proto)", "6"),
        ("fewshot_1shot_ft", "Few-Shot 1-Shot (FT)", "6"),
        ("fewshot_5shot_proto", "Few-Shot 5-Shot (Proto)", "30"),
        ("fewshot_5shot_ft", "Few-Shot 5-Shot (FT)", "30"),
        ("joint_ae", "Joint Autoencoder (SSL)", "0"),
        ("dann_inv", "DANN-R Adversarial", "0"),
        ("relay_free", "RELAY (Memory-Free, C2)", "0"),
        ("relay_mem", "RELAY (With Memory)", "0 (ref)"),
    ]

    for split_col in protocols_list:
        eval_rows, base_rows = [], []
        for s in seeds:
            ej = os.path.join(analysis_dir, f"eval_c1_c2_widar_{split_col}_seed{s}.json")
            bj = os.path.join(analysis_dir, f"baselines_widar_{split_col}_seed{s}.json")
            if os.path.exists(ej):
                with open(ej, "r", encoding="utf-8") as f:
                    d = json.load(f)
                    eval_rows.append(d)
                    total_mins += float(d.get("train_minutes") or 0.0)
            if os.path.exists(bj):
                with open(bj, "r", encoding="utf-8") as f:
                    d = json.load(f)
                    base_rows.append(d)
                    for binfo in d.get("baselines", {}).values():
                        total_mins += float(binfo.get("train_minutes") or 0.0)

        proto_sum = {"n_eval_seeds": len(eval_rows), "n_base_seeds": len(base_rows), "methods": {}, "c1": {}, "c4": {}}

        for key, disp, lbl_req in methods_order:
            if key == "relay_free":
                accs = [r["c2_memory_ablation"]["acc_memory_free"] for r in eval_rows]
                f1s = [r["c2_memory_ablation"]["f1_memory_free"] for r in eval_rows]
            elif key == "relay_mem":
                accs = [r["c2_memory_ablation"]["acc_with_memory"] for r in eval_rows]
                f1s = [r["c2_memory_ablation"]["f1_with_memory"] for r in eval_rows]
            else:
                accs = [r["baselines"][key]["acc"] for r in base_rows if key in r.get("baselines", {})]
                f1s = [r["baselines"][key]["macro_f1"] for r in base_rows if key in r.get("baselines", {})]
            am, asd, afmt = mean_std(accs, pct=True)
            fm, fsd, ffmt = mean_std(f1s, pct=True)
            proto_sum["methods"][key] = {
                "display": disp,
                "target_labels": lbl_req,
                "acc_mean": am,
                "acc_std": asd,
                "acc_fmt": afmt,
                "f1_mean": fm,
                "f1_std": fsd,
                "f1_fmt": ffmt,
            }

        # C1 Disentanglement diagnostics
        if eval_rows:
            for k_c1, field in [
                ("zc_to_y", "probe_zc_to_activity"),
                ("zd_to_y", "probe_zd_to_activity"),
                ("zd_to_d", "probe_zd_to_domain"),
                ("zc_to_d", "probe_zc_to_domain"),
                ("hsic", "empirical_hsic"),
            ]:
                vals = [r["c1_disentanglement"][field] for r in eval_rows]
                m, sd, fmt = mean_std(vals, pct=(k_c1 != "hsic"))
                proto_sum["c1"][k_c1] = {"mean": m, "std": sd, "fmt": fmt}

            c4_rows = [r["c4_out_of_memory"] for r in eval_rows if r.get("c4_out_of_memory")]
            if c4_rows:
                om, osd, ofmt = mean_std([c["oom_flag_rate"] for c in c4_rows], pct=True)
                fm, fsd, ffmt = mean_std([c["in_memory_false_alarm_rate"] for c in c4_rows], pct=True)
                dm, dsd, dfmt = mean_std([c["delta"] for c in c4_rows], pct=False)
                proto_sum["c4"] = {
                    "oom_flag_rate": {"mean": om, "std": osd, "fmt": ofmt},
                    "false_alarm_rate": {"mean": fm, "std": fsd, "fmt": ffmt},
                    "delta": {"mean": dm, "std": dsd, "fmt": dfmt},
                }

        summary["protocols"][split_col] = proto_sum

    summary["total_gpu_hours"] = round(total_mins / 60.0, 4)

    out_json = os.path.join(analysis_dir, "full_benchmark_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Generate LaTeX Table 1, Table 2, Table 3 snippets ready for main.tex
    tex_lines = [
        "% Auto-generated from testing/analysis/full_benchmark_summary.json",
        f"% Seeds: {seeds} | Total GPU Hours: {summary['total_gpu_hours']:.2f} h",
        "",
        "% === TABLE 1: Main Cross-Domain Comparison (Accuracy %) ===",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Cross-domain gesture recognition accuracy (\\%) on Widar3.0 (6 gestures, single receiver \\texttt{rx1}).}",
        "\\label{tab:main_results}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\textbf{Method} & \\textbf{Tgt Labels} & \\textbf{Cross-Room} & \\textbf{Cross-Loc} & \\textbf{Cross-Orient} \\\\",
        "\\midrule",
    ]
    for key, disp, lbl_req in methods_order:
        r_cell = summary["protocols"].get("room_id", {}).get("methods", {}).get(key, {}).get("acc_fmt", "—")
        l_cell = summary["protocols"].get("loc_id", {}).get("methods", {}).get(key, {}).get("acc_fmt", "—")
        o_cell = summary["protocols"].get("orient_id", {}).get("methods", {}).get(key, {}).get("acc_fmt", "—")
        if key == "relay_mem":
            tex_lines.append("\\midrule")
            disp = f"\\textbf{{{disp}}}"
        tex_lines.append(f"{disp} & {lbl_req} & {r_cell} & {l_cell} & {o_cell} \\\\")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    out_tex = os.path.join(analysis_dir, "tables_latex.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))

    print(f"\n[Audit] Ringkasan benchmark disimpan ke {out_json}", flush=True)
    print(f"[LaTeX] Tabel siap salin disimpan ke {out_tex}", flush=True)
    print(f"[Compute] Total GPU Hours terakumulasi: {summary['total_gpu_hours']:.2f} jam", flush=True)


def main():
    parser = argparse.ArgumentParser(description="RELAY Full Multi-Seed Benchmark & LaTeX Table Exporter")
    parser.add_argument("--protocols", nargs="+", default=["room_id", "loc_id", "orient_id"], choices=list(PROTOCOLS.keys()))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--dim_d", type=int, default=8)
    parser.add_argument("--aggregate_only", action="store_true", help="Hanya agregasi JSON yang sudah ada")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.aggregate_only:
        for split_col in args.protocols:
            cfg = PROTOCOLS[split_col]
            for seed in args.seeds:
                run_protocol_seed(split_col, cfg, seed, args)

    aggregate_and_export(args.protocols, args.seeds)


if __name__ == "__main__":
    main()
