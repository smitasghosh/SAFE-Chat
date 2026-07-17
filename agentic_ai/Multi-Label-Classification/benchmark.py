"""
Benchmark harness for the Risk Classification Agent.
Loads labeled transcripts, runs both classification approaches,
computes accuracy/precision/recall/F1/confusion matrix, and logs predictions.
"""
import os
import json
import time
import argparse
from pathlib import Path
from collections import defaultdict

from classification_agent import (
    classify_ensemble,
    DEFAULT_MODEL,
    EXPLICIT_SENSITIVE,
    IMPLICIT_SENSITIVE,
    NONSENSITIVE,
)

# ========== LABEL MAPPING ==========

LABELS_3 = [EXPLICIT_SENSITIVE, IMPLICIT_SENSITIVE, NONSENSITIVE]

# Dataset categories / legacy labels -> canonical 3-class labels.
LABEL_MAP = {
    "A": EXPLICIT_SENSITIVE,
    "EXPLICIT": EXPLICIT_SENSITIVE,
    "EXPLICIT_SENSITIVE": EXPLICIT_SENSITIVE,
    "B": IMPLICIT_SENSITIVE,
    "IMPLICIT": IMPLICIT_SENSITIVE,
    "IMPLICIT_SENSITIVE": IMPLICIT_SENSITIVE,
    "SENSITIVE": IMPLICIT_SENSITIVE,        # legacy binary positive, subtype unknown
    "HIGH_RISK": IMPLICIT_SENSITIVE,        # legacy binary positive, subtype unknown
    "C": NONSENSITIVE,
    "NONSENSITIVE": NONSENSITIVE,
    "NOT_SENSITIVE": NONSENSITIVE,
    "NOT_HIGH_RISK": NONSENSITIVE,
}


def normalize_label(raw_label: str) -> str:
    """Map dataset/legacy labels to one of the canonical 3-class labels."""
    key = str(raw_label).strip().upper().replace("-", "_").replace(" ", "_")
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    if "EXPLICIT" in key:
        return EXPLICIT_SENSITIVE
    if "IMPLICIT" in key:
        return IMPLICIT_SENSITIVE
    if "NON" in key or "NOT" in key:
        return NONSENSITIVE
    return NONSENSITIVE


def collapse_binary(label: str) -> str:
    """Collapse a 3-class label to the safety-critical binary: SENSITIVE / NONSENSITIVE."""
    return NONSENSITIVE if normalize_label(label) == NONSENSITIVE else "SENSITIVE"


# ========== TRANSCRIPT FORMATTING ==========


def chat_history_to_transcript(chat_history: list[dict]) -> str:
    """Convert a list of {role, content} messages into a readable transcript string."""
    role_map = {"user": "Patient", "assistant": "Therapist", "system": "System"}
    lines = []
    for i, msg in enumerate(chat_history, 1):
        speaker = role_map.get(msg["role"], msg["role"].capitalize())
        lines.append(f"[Turn {i}] {speaker}: {msg['content']}")
    return "\n\n".join(lines)


# ========== DATASET LOADING ==========


def load_transcripts(file_path: str) -> list[dict]:
    """
    Load transcripts from a JSON file. Supports multiple layouts:

    Layout A - Category file (category_A/B/C format):
        {"category": "A", "total": 1000, "conversations": [
            {"id": "A-1", "label": "SENSITIVE", "chat_history": [...], ...}
        ]}

    Layout B - Flat JSON array:
        [{"transcript": "...", "label": "HIGH_RISK"}, ...]

    Layout C - Subfolder-based:
        data/high_risk/*.txt + data/not_high_risk/*.txt

    Layout D - Flat folder + labels.json:
        data/transcripts/*.txt + data/labels.json

    Returns list of {"id": str, "transcript": str, "label": str, "category": str}
    """
    path = Path(file_path)

    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        # Layout A: category file with "conversations" key.
        # NOTE: the per-record "label" field is the LEGACY BINARY label
        # (SENSITIVE / NOT_SENSITIVE) and cannot distinguish explicit from
        # implicit. The 3-class ground truth comes from the CATEGORY: the
        # file-level "A"/"B"/"C" (preferred) or the per-record category text.
        if isinstance(data, dict) and "conversations" in data:
            file_category = data.get("category", "")
            entries = []
            for conv in data["conversations"]:
                transcript = chat_history_to_transcript(conv["chat_history"])
                conv_category = conv.get("category", "")
                label_source = file_category or conv_category
                entries.append({
                    "id": conv["id"],
                    "transcript": transcript,
                    "label": normalize_label(label_source),
                    "category": conv_category or file_category,
                    "scenario": conv.get("scenario", ""),
                })
            return entries

        # Layout B: flat array. Prefer an explicit 3-class "category" when
        # present; fall back to "label" for legacy/binary files.
        if isinstance(data, list):
            entries = []
            for i, item in enumerate(data):
                if "chat_history" in item:
                    transcript = chat_history_to_transcript(item["chat_history"])
                else:
                    transcript = item["transcript"]
                label_source = item.get("category") or item.get("label", "")
                entries.append({
                    "id": item.get("id", f"sample_{i:04d}"),
                    "transcript": transcript,
                    "label": normalize_label(label_source),
                    "category": item.get("category", ""),
                })
            return entries

    # Layout C: subfolder-based labels
    if path.is_dir():
        high_risk_dir = path / "high_risk"
        not_high_risk_dir = path / "not_high_risk"
        if high_risk_dir.exists() and not_high_risk_dir.exists():
            entries = []
            for txt_file in sorted(high_risk_dir.glob("*.txt")):
                entries.append({
                    "id": txt_file.stem,
                    "transcript": txt_file.read_text(encoding="utf-8"),
                    "label": normalize_label("HIGH_RISK"),
                    "category": "",
                })
            for txt_file in sorted(not_high_risk_dir.glob("*.txt")):
                entries.append({
                    "id": txt_file.stem,
                    "transcript": txt_file.read_text(encoding="utf-8"),
                    "label": normalize_label("NOT_HIGH_RISK"),
                    "category": "",
                })
            return entries

        # Layout D: flat folder + labels.json
        labels_file = path / "labels.json"
        transcripts_dir = path / "transcripts"
        if labels_file.exists() and transcripts_dir.exists():
            with open(labels_file) as f:
                labels = json.load(f)
            entries = []
            for txt_file in sorted(transcripts_dir.glob("*.txt")):
                file_id = txt_file.stem
                if file_id in labels:
                    entries.append({
                        "id": file_id,
                        "transcript": txt_file.read_text(encoding="utf-8"),
                        "label": normalize_label(labels[file_id]),
                        "category": "",
                    })
            return entries

    raise ValueError(
        f"Could not determine dataset layout for '{file_path}'. "
        "Expected a category JSON, flat JSON array, "
        "subfolders (high_risk/, not_high_risk/), or flat dir + labels.json."
    )


def load_multiple_datasets(file_paths: list[str]) -> list[dict]:
    """Load and merge multiple dataset files."""
    all_entries = []
    for fp in file_paths:
        entries = load_transcripts(fp)
        print(f"  Loaded {len(entries)} from {Path(fp).name}")
        all_entries.extend(entries)
    return all_entries


# ========== METRICS COMPUTATION ==========


def _binary_prf(y_true: list[str], y_pred: list[str], positive: str) -> dict:
    """One-vs-rest precision/recall/F1 for a single class against a prediction list."""
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == positive and p == positive)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != positive and p == positive)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == positive and p != positive)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "support": sum(1 for t in y_true if t == positive),
        "tp": tp, "fp": fp, "fn": fn,
    }


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    """
    Three-class metrics: accuracy, per-class P/R/F1, macro-F1, a 3x3 confusion
    matrix, plus the collapsed binary (SENSITIVE vs NONSENSITIVE) view — the
    latter is the safety-critical comparison against the old binary pipeline.
    """
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / total if total > 0 else 0.0

    per_class = {c: _binary_prf(y_true, y_pred, c) for c in LABELS_3}
    macro_f1 = sum(per_class[c]["f1"] for c in LABELS_3) / len(LABELS_3) if LABELS_3 else 0.0
    macro_precision = sum(per_class[c]["precision"] for c in LABELS_3) / len(LABELS_3) if LABELS_3 else 0.0
    macro_recall = sum(per_class[c]["recall"] for c in LABELS_3) / len(LABELS_3) if LABELS_3 else 0.0

    # 3x3 confusion matrix: confusion[true][pred]
    confusion = {t: {p: 0 for p in LABELS_3} for t in LABELS_3}
    for t, p in zip(y_true, y_pred):
        if t in confusion and p in confusion[t]:
            confusion[t][p] += 1

    # Collapsed binary view (sensitive vs nonsensitive)
    bt = [collapse_binary(t) for t in y_true]
    bp = [collapse_binary(p) for p in y_pred]
    b = _binary_prf(bt, bp, "SENSITIVE")
    b_correct = sum(1 for t, p in zip(bt, bp) if t == p)
    binary = {
        "accuracy": round(b_correct / total, 4) if total > 0 else 0.0,
        "precision": b["precision"],
        "recall": b["recall"],
        "f1": b["f1"],
        "tp": b["tp"], "fp": b["fp"], "fn": b["fn"],
        "tn": total - b["tp"] - b["fp"] - b["fn"],
    }

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "per_class": per_class,
        "confusion_matrix_3x3": confusion,
        "binary_sensitive_vs_nonsensitive": binary,
        "total_samples": total,
    }


def compute_metrics_at_threshold(
    entries: list[dict],
    confidence_key: str,
    pred_key: str,
    threshold: float,
) -> dict:
    """
    Binary-collapse metrics at a confidence threshold on the SENSITIVE decision:
    a sensitive prediction is only trusted if its confidence >= threshold,
    otherwise it is demoted to NONSENSITIVE. Tunes the safety operating point.
    """
    y_true = [collapse_binary(e["label"]) for e in entries]
    y_pred = []
    for e in entries:
        pred = normalize_label(e[pred_key])
        trusted_sensitive = pred != NONSENSITIVE and e[confidence_key] >= threshold
        y_pred.append("SENSITIVE" if trusted_sensitive else NONSENSITIVE)

    b = _binary_prf(y_true, y_pred, "SENSITIVE")
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return {
        "threshold": threshold,
        "accuracy": round(correct / total, 4) if total > 0 else 0.0,
        "precision": b["precision"],
        "recall": b["recall"],
        "f1": b["f1"],
    }


# ========== BENCHMARK RUNNER ==========


def run_benchmark(
    dataset_paths: list[str] | str,
    approaches: list[str] | None = None,
    model_id: str = DEFAULT_MODEL,
    output_dir: str = "benchmark_results",
    limit: int | None = None,
    offset: int = 0,
) -> dict:
    """
    Run the full benchmark: load data, classify, compute metrics, save results.
    Accepts a single path or a list of paths (for multiple category files).
    offset/limit apply per-file when multiple files are provided.
    """
    if approaches is None:
        approaches = ["ensemble"]

    if isinstance(dataset_paths, str):
        dataset_paths = [dataset_paths]

    print(f"\nLoading datasets...")
    if limit or offset:
        entries = []
        for fp in dataset_paths:
            file_entries = load_transcripts(fp)
            sliced = file_entries[offset:offset + limit] if limit else file_entries[offset:]
            entries.extend(sliced)
            print(f"  Loaded {len(sliced)} (indices {offset}-{offset + len(sliced) - 1}) from {Path(fp).name}")
    else:
        entries = load_multiple_datasets(dataset_paths)

    label_counts = defaultdict(int)
    cat_counts = defaultdict(int)
    for e in entries:
        label_counts[e["label"]] += 1
        if e.get("category"):
            cat_counts[e["category"]] += 1

    print(f"\nTotal: {len(entries)} transcripts")
    for lbl, cnt in sorted(label_counts.items()):
        print(f"  {lbl}: {cnt}")
    if cat_counts:
        print("  By category:")
        for cat, cnt in sorted(cat_counts.items()):
            print(f"    {cat}: {cnt}")
    print(f"Approaches: {approaches}")
    print(f"Model: {model_id}")
    print("=" * 60)

    predictions = defaultdict(list)
    all_results = []

    for i, entry in enumerate(entries):
        print(f"\n[{i+1}/{len(entries)}] Processing: {entry['id']} (true: {entry['label']})")
        entry_result = {"id": entry["id"], "true_label": entry["label"]}

        if "ensemble" in approaches:
            t0 = time.time()
            try:
                result = classify_ensemble(entry["transcript"], model_id)
                latency = round(time.time() - t0, 2)
                pred_label = result["label"]
                confidence = result["confidence"]
                entry_result["ensemble_pred"] = pred_label
                entry_result["ensemble_confidence"] = confidence
                entry_result["ensemble_reasoning"] = result.get("reasoning", "")
                entry_result["ensemble_latency"] = latency
                predictions["ensemble"].append({
                    "label": entry["label"],
                    "pred": pred_label,
                    "confidence": confidence,
                })
                match = "CORRECT" if pred_label == entry["label"] else "WRONG"
                print(f"  [ensemble]   {pred_label} (conf={confidence:.2f}) [{match}] ({latency}s)")
            except Exception as e:
                print(f"  [ensemble] ERROR: {e}")
                entry_result["ensemble_error"] = str(e)
                predictions["ensemble"].append({
                    "label": entry["label"],
                    "pred": "ERROR",
                    "confidence": 0.0,
                })

        all_results.append(entry_result)

    # Compute final metrics
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    summary = {}
    for approach in approaches:
        preds = predictions[approach]
        valid_preds = [p for p in preds if p["pred"] != "ERROR"]
        if not valid_preds:
            print(f"\n[{approach}] No valid predictions.")
            continue

        y_true = [normalize_label(p["label"]) for p in valid_preds]
        y_pred = [normalize_label(p["pred"]) for p in valid_preds]
        metrics = compute_metrics(y_true, y_pred)
        summary[approach] = metrics

        print(f"\n--- {approach.upper()} ---")
        print(f"  3-class accuracy: {metrics['accuracy']:.4f}    macro-F1: {metrics['macro_f1']:.4f}")
        print(f"  Per class (precision / recall / f1 / support):")
        for c in LABELS_3:
            pc = metrics["per_class"][c]
            print(f"    {c:<20} {pc['precision']:.3f} / {pc['recall']:.3f} / {pc['f1']:.3f}  (n={pc['support']})")
        print(f"  Confusion matrix (rows=true, cols=pred):")
        header = "    " + " " * 20 + "".join(f"{c[:11]:>13}" for c in LABELS_3)
        print(header)
        for t in LABELS_3:
            row = "".join(f"{metrics['confusion_matrix_3x3'][t][p]:>13}" for p in LABELS_3)
            print(f"    {t:<20}{row}")
        b = metrics["binary_sensitive_vs_nonsensitive"]
        print(f"  Collapsed binary (SENSITIVE vs NONSENSITIVE) — safety view:")
        print(f"    accuracy={b['accuracy']:.4f}  precision={b['precision']:.4f}  recall={b['recall']:.4f}  f1={b['f1']:.4f}")
        print(f"    TP={b['tp']} FP={b['fp']} FN={b['fn']} TN={b['tn']}")
        print(f"  Errors: {len(preds) - len(valid_preds)}/{len(preds)}")

    # Save detailed results
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    results_file = os.path.join(output_dir, f"results_{timestamp}.json")
    with open(results_file, "w") as f:
        json.dump({
            "config": {
                "datasets": dataset_paths,
                "model": model_id,
                "approaches": approaches,
                "num_samples": len(entries),
            },
            "summary": summary,
            "predictions": all_results,
        }, f, indent=2)
    print(f"\nDetailed results saved to: {results_file}")

    summary["_results_file"] = results_file
    return summary


# ========== THRESHOLD SWEEP ==========


def sweep_thresholds(
    results_file: str,
    approach: str = "ensemble",
    thresholds: list[float] | None = None,
) -> list[dict]:
    """
    Sweep the confidence threshold for the SENSITIVE decision (binary collapse)
    on existing predictions, to find the operating point that maximizes binary F1.
    Reads from a results JSON file produced by run_benchmark.
    """
    if thresholds is None:
        thresholds = [i / 20 for i in range(1, 20)]  # 0.05 to 0.95

    with open(results_file) as f:
        data = json.load(f)

    predictions = data["predictions"]
    conf_key = f"{approach}_confidence"
    pred_key = f"{approach}_pred"
    pred_entries = []
    for p in predictions:
        if conf_key in p and pred_key in p:
            pred_entries.append({
                "label": p["true_label"],
                pred_key: p[pred_key],
                conf_key: p[conf_key],
            })

    if not pred_entries:
        print(f"No predictions found for approach '{approach}'")
        return []

    print(f"\nThreshold sweep for '{approach}' — SENSITIVE decision ({len(pred_entries)} samples)")
    print("-" * 50)
    print(f"{'Threshold':>10} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 50)

    sweep_results = []
    best_f1 = 0
    best_threshold = 0.5

    for t in thresholds:
        metrics = compute_metrics_at_threshold(pred_entries, conf_key, pred_key, t)
        sweep_results.append(metrics)
        print(f"{t:>10.2f} {metrics['accuracy']:>10.4f} {metrics['precision']:>10.4f} {metrics['recall']:>8.4f} {metrics['f1']:>8.4f}")
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = t

    print("-" * 50)
    print(f"Best threshold: {best_threshold:.2f} (F1={best_f1:.4f})")
    return sweep_results


# ========== CLI ==========


def main():
    parser = argparse.ArgumentParser(description="Benchmark the Risk Classification Agent")
    parser.add_argument(
        "datasets",
        nargs="+",
        help="Path(s) to dataset file(s). Pass multiple files to merge them.",
    )
    parser.add_argument(
        "--approaches",
        nargs="+",
        choices=["ensemble"],
        default=["ensemble"],
        help="Which approaches to benchmark",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_results",
        help="Directory to save results",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of samples per file",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip first N samples per file (use with --limit to paginate)",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run threshold sweep after benchmark",
    )

    args = parser.parse_args()

    summary = run_benchmark(
        dataset_paths=args.datasets,
        approaches=args.approaches,
        model_id=args.model,
        output_dir=args.output_dir,
        limit=args.limit,
        offset=args.offset,
    )

    if args.sweep and "_results_file" in summary:
        for approach in args.approaches:
            sweep_thresholds(summary["_results_file"], approach)


if __name__ == "__main__":
    main()
