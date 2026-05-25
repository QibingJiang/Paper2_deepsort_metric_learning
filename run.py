"""
Cell Tracking Pipeline — single entry point.

Runs ground-truth visualisation and/or Deep SORT tracking + evaluation
on the two CTC fluorescence datasets.

Usage
-----
  python run.py                                 # everything on both datasets
  python run.py --dataset GOWT1                 # only Fluo-N2DH-GOWT1
  python run.py --dataset HeLa                  # only Fluo-N2DL-HeLa
  python run.py --task gt                       # only ground-truth videos
  python run.py --task deepsort                 # tracker + result video + eval
  python run.py --seq 01                        # only sequence 01
  python run.py --dataset GOWT1 --task deepsort --seq 02

Tasks
-----
  gt        Render ground-truth tracking video.
            Boundaries from ST/SEG, colours / IDs from GT/TRA.
            Cyan ring marks dividing cells.

  deepsort  Run Deep SORT tracker on ST/SEG detections ->
            write CTC RES masks + res_track.txt ->
            render coloured-contour result video ->
            evaluate with py-ctcmetrics (DET / SEG / TRA / AOGM).

Outputs (written to ./outputs/)
--------------------------------
  <dataset>_gt_<seq>.mp4          ground-truth video
  <dataset>_deepsort_<seq>.mp4    Deep SORT result video
  RES masks written in-place:     <dataset>/<seq>_RES/
  Detections cache:               <dataset>/<seq>_DET/detections.npy
  CTC metrics printed to console.
"""

import argparse
import datetime
from pathlib import Path
import pipeline as P

# -- dataset registry ----------------------------------------------------------
ROOT = Path(__file__).parent

DATASETS = {
    "GOWT1": ROOT / "Fluo-N2DH-GOWT1",
    "HeLa":  ROOT / "Fluo-N2DL-HeLa",
}

SEQUENCES  = ["01", "02"]
OUTPUT_DIR = ROOT / "outputs"


# ══════════════════════════════════════════════════════════════════════════════
# Per-task runners
# ══════════════════════════════════════════════════════════════════════════════

def run_gt(dataset_name: str, dataset_dir: Path, seq: str):
    print(f"\n{'-'*60}")
    print(f"  GT video  |  {dataset_name}  seq {seq}")
    print(f"{'-'*60}")
    out = OUTPUT_DIR / f"{dataset_name}_gt_{seq}.mp4"
    P.make_gt_video(dataset_dir, seq, out)


def run_deepsort(dataset_name: str, dataset_dir: Path, seq: str) -> dict:
    print(f"\n{'-'*60}")
    print(f"  DeepSORT  |  {dataset_name}  seq {seq}")
    print(f"{'-'*60}")

    print("  [1/4]  Running tracker …")
    results = P.run_deepsort(dataset_dir, seq)
    print(f"         -> {len(results)} track-frame entries")

    print("  [2/4]  Building CTC RES directory …")
    res_dir = P.build_res_dir(dataset_dir, seq, results)

    print("  [3/4]  Rendering result video …")
    out = OUTPUT_DIR / f"{dataset_name}_deepsort_{seq}.mp4"
    P.render_deepsort_video(dataset_dir, seq, res_dir, out)

    print("  [4/4]  Evaluating with py-ctcmetrics …")
    metrics = P.evaluate_ctc(dataset_dir, seq, res_dir)
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# Summary table
# ══════════════════════════════════════════════════════════════════════════════

def _build_metrics_text(all_metrics: dict) -> str:
    """Return the metrics summary table as a plain string."""
    METRIC_KEYS = ["DET", "SEG", "TRA",
                   "AOGM", "AOGM_NS", "AOGM_FN",
                   "AOGM_FP", "AOGM_ED", "AOGM_EA", "AOGM_EC"]

    col_w  = 14
    cols   = list(all_metrics.keys())
    header = f"{'Metric':<12}" + "".join(f"  {c:>{col_w}}" for c in cols)
    sep    = "=" * len(header)
    lines  = [sep, header, "-" * len(header)]

    for key in METRIC_KEYS:
        row = f"{key:<12}"
        for col in cols:
            val = all_metrics[col].get(key)
            if val is None:
                row += f"  {'N/A':>{col_w}}"
            elif isinstance(val, float):
                row += f"  {val:>{col_w}.4f}"
            else:
                row += f"  {val:>{col_w}d}"
        lines.append(row)

    lines += [sep,
              "  ^ higher is better:  DET  SEG  TRA",
              "  v lower  is better:  AOGM (graph edit distance, 0 = perfect)"]
    return "\n".join(lines)


def print_metrics(all_metrics: dict):
    if not any(all_metrics.values()):
        return
    print(f"\n{_build_metrics_text(all_metrics)}")


def save_results(all_metrics: dict, args):
    """Write metrics table + run info to outputs/results_<timestamp>.txt."""
    if not any(all_metrics.values()):
        return

    ts      = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_txt = OUTPUT_DIR / f"results_{ts}.txt"

    header = (
        f"Run time : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Dataset  : {args.dataset}\n"
        f"Task     : {args.task}\n"
        f"Sequence : {args.seq}\n"
    )

    out_txt.write_text(header + "\n" + _build_metrics_text(all_metrics) + "\n",
                       encoding="utf-8")
    print(f"\nResults saved -> {out_txt}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="CTC cell-tracking pipeline — GT video + DeepSORT + evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument(
        "--dataset", default="all",
        choices=["all"] + list(DATASETS.keys()),
        help="Dataset to process  (default: all)",
    )
    ap.add_argument(
        "--task", default="all",
        choices=["all", "gt", "deepsort"],
        help="Task to run  (default: all)",
    )
    ap.add_argument(
        "--seq", default="all",
        choices=["all"] + SEQUENCES,
        help="Sequence to process  (default: all)",
    )
    args = ap.parse_args()

    datasets = (DATASETS
                if args.dataset == "all"
                else {args.dataset: DATASETS[args.dataset]})
    seqs     = SEQUENCES if args.seq == "all" else [args.seq]
    tasks    = ["gt", "deepsort"] if args.task == "all" else [args.task]

    OUTPUT_DIR.mkdir(exist_ok=True)

    all_metrics: dict = {}

    for ds_name, ds_dir in datasets.items():
        for seq in seqs:
            for task in tasks:
                if task == "gt":
                    run_gt(ds_name, ds_dir, seq)
                elif task == "deepsort":
                    m = run_deepsort(ds_name, ds_dir, seq)
                    if m:
                        all_metrics[f"{ds_name} {seq}"] = m

    print_metrics(all_metrics)
    save_results(all_metrics, args)
    print("\nAll done.")


if __name__ == "__main__":
    main()
