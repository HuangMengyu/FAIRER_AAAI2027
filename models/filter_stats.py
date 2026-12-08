import csv
import os
import re

import torch


FN_ANALYSIS_KEY = "__fn_analysis__"
FN_ANALYSIS_THRESHOLD = 0.5


def format_branch_label(branch):
    """Convert internal modality keys into readable branch labels for CSV output."""
    if branch is None:
        return branch

    label = str(branch)
    label = re.sub(r"\bmod(\d+)\b", r"sensor\1", label)
    label = re.sub(
        r"inter:pair_sensor(\d+)_sensor(\d+)",
        r"inter:sensor\1 to sensor\2",
        label,
    )
    return label


def init_fn_analysis_stats(stats, epoch):
    """Start one offline label-based analysis window for a filtering epoch."""
    if stats is None:
        return
    stats[FN_ANALYSIS_KEY] = {
        "epoch": epoch,
        "branches": {},
    }


def fn_analysis_enabled(stats):
    return isinstance(stats, dict) and FN_ANALYSIS_KEY in stats


def _safe_div(numerator, denominator):
    if denominator == 0:
        return ""
    return numerator / denominator


def _default_signal_counts():
    return {
        "different_class_pairs": 0,
        "attracted_pairs": 0,
        "true_positive_attractions": 0,
        "false_positive_attractions": 0,
    }


def _get_fn_branch(stats, branch):
    analysis = stats[FN_ANALYSIS_KEY]
    branches = analysis["branches"]
    if branch not in branches:
        branches[branch] = {
            "signals": {},
        }
    return branches[branch]


def _update_signal_counts(branch_stats, signal, decision, true_same, non_diag_mask):
    decision = decision.bool() & non_diag_mask
    true_same = true_same.bool() & non_diag_mask
    different_class = (~true_same) & non_diag_mask

    counts = branch_stats["signals"].setdefault(signal, _default_signal_counts())
    counts["different_class_pairs"] += int(different_class.sum().item())
    counts["attracted_pairs"] += int(decision.sum().item())
    counts["true_positive_attractions"] += int((decision & true_same).sum().item())
    counts["false_positive_attractions"] += int((decision & different_class).sum().item())


def update_fn_analysis_stats(
    stats,
    branch,
    labels,
    diag_mask,
    binary_output=None,
    prior_prob=None,
    prior_decision=None,
):
    """Accumulate precision/FAR counts without feeding labels back into training."""
    if not fn_analysis_enabled(stats) or labels is None:
        return

    with torch.no_grad():
        labels = labels.reshape(-1)
        non_diag_mask = ~diag_mask
        if int(non_diag_mask.sum().item()) == 0:
            return

        true_same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & non_diag_mask
        branch_stats = _get_fn_branch(stats, branch)

        binary_decision = None
        if binary_output is not None:
            binary_decision = binary_output > FN_ANALYSIS_THRESHOLD
            _update_signal_counts(branch_stats, "binary", binary_decision, true_same, non_diag_mask)

        if prior_decision is None and prior_prob is not None:
            prior_decision = prior_prob > FN_ANALYSIS_THRESHOLD
        if prior_decision is not None:
            _update_signal_counts(branch_stats, "prior", prior_decision, true_same, non_diag_mask)

        if binary_decision is not None and prior_decision is not None:
            combined_decision = binary_decision & prior_decision
            _update_signal_counts(branch_stats, "combined", combined_decision, true_same, non_diag_mask)


def build_fn_analysis_rows(stats, context=None):
    if not fn_analysis_enabled(stats):
        return []
    context = context or {}
    analysis = stats[FN_ANALYSIS_KEY]
    base = {
        "epoch": analysis["epoch"] + 1,
        **context,
    }
    attraction_rows = []
    for branch, branch_stats in sorted(analysis["branches"].items()):
        branch_label = format_branch_label(branch)
        for signal, counts in sorted(branch_stats["signals"].items()):
            # Only paper-facing metrics are exported; counts remain internal for computation.
            precision = _safe_div(counts["true_positive_attractions"], counts["attracted_pairs"])
            attraction_rows.append({
                **base,
                "branch": branch_label,
                "signal": signal,
                "precision": precision,
                "false_attraction_rate": _safe_div(
                    counts["false_positive_attractions"],
                    counts["different_class_pairs"],
                ),
            })
    return attraction_rows


def _write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_fn_analysis_outputs(output_dir, attraction_rows):
    """Write final-epoch FAR/precision analysis artifacts for the supplement."""
    os.makedirs(output_dir, exist_ok=True)
    attraction_fields = [
        "dataset_name", "fold", "seed", "epoch", "branch", "signal",
        "precision", "false_attraction_rate",
    ]
    _write_csv(os.path.join(output_dir, "fn_attraction_epoch_summary.csv"), attraction_rows, attraction_fields)
