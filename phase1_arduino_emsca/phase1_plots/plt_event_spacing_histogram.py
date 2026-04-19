import os
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
INDICES_FILE = "/home/dinu/1RESEARCH_WORK/captures/run32_15k/estimated_indices_run32.npy"
OUT_FILE = "figures/event_spacing_histogram.png"
SAMPLE_RATE = 10_000_000


def main():
    os.makedirs("figures", exist_ok=True)

    indices = np.load(INDICES_FILE)
    diffs = np.diff(indices)

    print("Indices shape:", indices.shape)
    print("Spacing count:", diffs.shape)
    print("Mean spacing (samples):", np.mean(diffs))
    print("Std spacing  (samples):", np.std(diffs))
    print("Min spacing  (samples):", np.min(diffs))
    print("Max spacing  (samples):", np.max(diffs))

    print("Mean spacing (ms):", np.mean(diffs) / SAMPLE_RATE * 1000.0)

    plt.figure(figsize=(12, 5))
    plt.hist(diffs, bins=60, alpha=0.8)
    plt.xlabel("Event spacing (samples)")
    plt.ylabel("Count")
    plt.title("Histogram of spacing between detected events")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(OUT_FILE, dpi=300, bbox_inches="tight")
    plt.show()

    print("Saved:", OUT_FILE)


if __name__ == "__main__":
    main()