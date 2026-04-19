import os
import csv
import math
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
CSV_FILE = "/home/dinu/1RESEARCH_WORK/captures/run33_15k/full_cema_results_run33.csv"
OUT_DIR = "/home/dinu/1RESEARCH_WORK/plots/figures_pge_repeated_run33"

WINDOWS_TO_USE = [
    (3200, 6200),
    (3600, 5200),
]

MAIN_WINDOW = (3200, 6200)

THRESHOLDS = [10, 50, 100]


# ============================================================
# HELPERS
# ============================================================
def ensure_out_dir(path):
    os.makedirs(path, exist_ok=True)


def parse_int_maybe_hex(x):
    x = str(x).strip()
    if x.startswith("0x") or x.startswith("0X"):
        return int(x, 16)
    return int(float(x))


def parse_float(x):
    return float(str(x).strip())


def load_csv_rows(csv_file):
    rows = []
    with open(csv_file, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            row = {
                "trace_count": parse_int_maybe_hex(r["trace_count"]),
                "window_start": parse_int_maybe_hex(r["window_start"]),
                "window_end": parse_int_maybe_hex(r["window_end"]),
                "byte_index": parse_int_maybe_hex(r["byte_index"]),
                "true_key": parse_int_maybe_hex(r["true_key"]),
                "best_guess": parse_int_maybe_hex(r["best_guess"]),
                "true_rank": parse_int_maybe_hex(r["true_rank"]),
                "true_corr": parse_float(r["true_corr"]),
                "best_corr": parse_float(r["best_corr"]),
                "gap": parse_float(r["gap"]),
            }
            rows.append(row)
    return rows


def subset_window(rows, window):
    ws, we = window
    return [r for r in rows if r["window_start"] == ws and r["window_end"] == we]


def unique_trace_counts(rows):
    return sorted(set(r["trace_count"] for r in rows))


def unique_byte_indices(rows):
    return sorted(set(r["byte_index"] for r in rows))


def group_by_trace_count(rows):
    out = {}
    for r in rows:
        tc = r["trace_count"]
        out.setdefault(tc, []).append(r)
    return out


def group_by_byte(rows):
    out = {}
    for r in rows:
        b = r["byte_index"]
        out.setdefault(b, []).append(r)
    return out


def mean_true_rank(rows):
    if not rows:
        return math.nan
    vals = [r["true_rank"] for r in rows]
    return float(np.mean(vals))


# ============================================================
# (A) Rank vs Trace Count
# ============================================================
def plot_rank_vs_trace_count(rows, out_dir, window):
    rows_w = subset_window(rows, window)
    by_byte = group_by_byte(rows_w)

    plt.figure(figsize=(12, 7))

    for byte_idx in sorted(by_byte.keys()):
        d = sorted(by_byte[byte_idx], key=lambda r: r["trace_count"])
        x = [r["trace_count"] for r in d]
        y = [r["true_rank"] for r in d]
        plt.plot(x, y, marker="o", linewidth=1.4, label=f"Byte {byte_idx}")

    plt.xlabel("Trace count")
    plt.ylabel("True rank")
    plt.title(f"True rank vs trace count for all bytes ({window[0]}-{window[1]})")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=4, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"rank_vs_trace_count_{window[0]}_{window[1]}.png"), dpi=300)
    plt.close()

def plot_rank_vs_trace_count_split(rows, out_dir, window, groups=None):
    rows_w = subset_window(rows, window)
    by_byte = group_by_byte(rows_w)

    if groups is None:
        groups = [
            list(range(0, 8)),
            list(range(8, 16)),
        ]

    for gi, group in enumerate(groups, start=1):
        plt.figure(figsize=(11, 6.5))

        for byte_idx in group:
            if byte_idx not in by_byte:
                continue

            d = sorted(by_byte[byte_idx], key=lambda r: r["trace_count"])
            x = [r["trace_count"] for r in d]
            y = [r["true_rank"] for r in d]

            plt.plot(x, y, marker="o", linewidth=1.8, label=f"Byte {byte_idx}")

        plt.xlabel("Trace count")
        plt.ylabel("True rank")
        plt.title(
            f"True rank vs trace count for bytes {group[0]}–{group[-1]} "
            f"({window[0]}-{window[1]})"
        )
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=2, fontsize=10)
        plt.tight_layout()

        out_name = f"rank_vs_trace_count_{window[0]}_{window[1]}_group{gi}.png"
        plt.savefig(os.path.join(out_dir, out_name), dpi=300)
        plt.close()


# ============================================================
# (B) Average Rank vs Trace Count
# ============================================================
def plot_average_rank_vs_trace_count(rows, out_dir):
    plt.figure(figsize=(10, 6))

    for window in WINDOWS_TO_USE:
        rows_w = subset_window(rows, window)
        grouped = group_by_trace_count(rows_w)

        x = sorted(grouped.keys())
        y = [mean_true_rank(grouped[tc]) for tc in x]

        plt.plot(x, y, marker="o", linewidth=2, label=f"{window[0]}-{window[1]}")

    plt.xlabel("Trace count")
    plt.ylabel("Average true rank across 16 bytes")
    plt.title("Average true rank vs trace count")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "average_rank_vs_trace_count.png"), dpi=300)
    plt.close()


# ============================================================
# (C) Threshold counts
# ============================================================
def plot_threshold_counts(rows, out_dir, window):
    rows_w = subset_window(rows, window)
    grouped = group_by_trace_count(rows_w)
    trace_counts = sorted(grouped.keys())

    plt.figure(figsize=(10, 6))

    for thr in THRESHOLDS:
        y = []
        for tc in trace_counts:
            count = sum(1 for r in grouped[tc] if r["true_rank"] <= thr)
            y.append(count)
        plt.plot(trace_counts, y, marker="o", linewidth=2, label=f"Rank ≤ {thr}")

    plt.xlabel("Trace count")
    plt.ylabel("Number of bytes")
    plt.title(f"Threshold counts vs trace count ({window[0]}-{window[1]})")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"threshold_counts_{window[0]}_{window[1]}.png"), dpi=300)
    plt.close()


# ============================================================
# (D) Window comparison
# ============================================================
def plot_window_comparison(rows, out_dir):
    plt.figure(figsize=(10, 6))

    for window in WINDOWS_TO_USE:
        rows_w = subset_window(rows, window)
        grouped = group_by_trace_count(rows_w)

        x = sorted(grouped.keys())
        y = [mean_true_rank(grouped[tc]) for tc in x]

        plt.plot(x, y, marker="o", linewidth=2, label=f"{window[0]}-{window[1]}")

    plt.xlabel("Trace count")
    plt.ylabel("Average true rank")
    plt.title("Window comparison: average rank vs trace count")
    plt.grid(True, alpha=0.3)
    plt.legend(title="Window")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "window_comparison_average_rank.png"), dpi=300)
    plt.close()


# ============================================================
# (E1) Per-byte best rank bar chart
# ============================================================
def plot_per_byte_best_rank(rows, out_dir, window):
    rows_w = subset_window(rows, window)
    by_byte = group_by_byte(rows_w)

    byte_indices = []
    best_ranks = []

    for b in sorted(by_byte.keys()):
        best_rank = min(r["true_rank"] for r in by_byte[b])
        byte_indices.append(str(b))
        best_ranks.append(best_rank)

    plt.figure(figsize=(11, 6))
    plt.bar(byte_indices, best_ranks)
    plt.xlabel("Byte index")
    plt.ylabel("Best (lowest) true rank achieved")
    plt.title(f"Best rank achieved per byte ({window[0]}-{window[1]})")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"per_byte_best_rank_{window[0]}_{window[1]}.png"), dpi=300)
    plt.close()


# ============================================================
# (E2) Per-byte best-rank table CSV
# ============================================================
def save_per_byte_best_rank_table(rows, out_dir, window):
    rows_w = subset_window(rows, window)
    by_byte = group_by_byte(rows_w)

    out_file = os.path.join(out_dir, f"per_byte_best_rank_table_{window[0]}_{window[1]}.csv")

    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "byte_index", "trace_count", "window_start", "window_end",
            "true_key", "best_guess", "true_rank", "true_corr", "best_corr", "gap"
        ])

        for b in sorted(by_byte.keys()):
            best_row = min(by_byte[b], key=lambda r: r["true_rank"])
            writer.writerow([
                best_row["byte_index"],
                best_row["trace_count"],
                best_row["window_start"],
                best_row["window_end"],
                f"0x{best_row['true_key']:02x}",
                f"0x{best_row['best_guess']:02x}",
                best_row["true_rank"],
                best_row["true_corr"],
                best_row["best_corr"],
                best_row["gap"],
            ])


# ============================================================
# Optional summary CSV
# ============================================================
def save_average_rank_summary(rows, out_dir):
    out_file = os.path.join(out_dir, "average_rank_summary.csv")

    combos = sorted(set((r["window_start"], r["window_end"], r["trace_count"]) for r in rows))

    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["window_start", "window_end", "trace_count", "average_true_rank"])

        for ws, we, tc in combos:
            subset = [
                r for r in rows
                if r["window_start"] == ws and r["window_end"] == we and r["trace_count"] == tc
            ]
            avg_rank = mean_true_rank(subset)
            writer.writerow([ws, we, tc, avg_rank])


# ============================================================
# MAIN
# ============================================================
def main():
    ensure_out_dir(OUT_DIR)
    rows = load_csv_rows(CSV_FILE)

    print("Loaded rows:", len(rows))
    print("Trace counts:", unique_trace_counts(rows))
    print("Windows:", sorted(set((r["window_start"], r["window_end"]) for r in rows)))

    plot_rank_vs_trace_count_split(rows, OUT_DIR, MAIN_WINDOW)
    # plot_average_rank_vs_trace_count(rows, OUT_DIR)
    # plot_threshold_counts(rows, OUT_DIR, MAIN_WINDOW)
    # plot_window_comparison(rows, OUT_DIR)
    # plot_per_byte_best_rank(rows, OUT_DIR, MAIN_WINDOW)
    # save_per_byte_best_rank_table(rows, OUT_DIR, MAIN_WINDOW)
    # save_average_rank_summary(rows, OUT_DIR)

    print("Saved all plots and tables to:", OUT_DIR)


if __name__ == "__main__":
    main()