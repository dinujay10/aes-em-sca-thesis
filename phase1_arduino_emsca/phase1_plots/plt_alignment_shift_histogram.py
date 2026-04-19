import os
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
COARSE_FILE = "/home/dinu/1RESEARCH_WORK/captures/run32_15k/coarse_shifts_run32.npy"
FINE_FILE   = "/home/dinu/1RESEARCH_WORK/captures/run32_15k/fine_shifts_run32.npy"
TOTAL_FILE  = "/home/dinu/1RESEARCH_WORK/captures/run32_15k/total_shifts_run32.npy"

OUT_FILE = "figures/alignment_shift_histogram.png"


def main():
    os.makedirs("figures", exist_ok=True)

    coarse = np.load(COARSE_FILE)
    fine = np.load(FINE_FILE)
    total = np.load(TOTAL_FILE)

    print("Coarse:", coarse.shape, "mean=", np.mean(coarse), "std=", np.std(coarse))
    print("Fine  :", fine.shape, "mean=", np.mean(fine), "std=", np.std(fine))
    print("Total :", total.shape, "mean=", np.mean(total), "std=", np.std(total))

    bins = 60

    plt.figure(figsize=(12, 5))
    plt.hist(coarse, bins=80, alpha=0.4, label="Coarse shifts", color="blue")
    plt.hist(fine,   bins=80, alpha=0.5, label="Fine shifts",   color="orange")
    plt.hist(total,  bins=80, alpha=0.3, label="Total shifts",  color="green")
    plt.xlabel("Shift (samples)")
    plt.ylabel("Count")
    plt.title("Histogram of alignment shifts")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_FILE, dpi=300, bbox_inches="tight")
    plt.show()

    print("Saved:", OUT_FILE)


if __name__ == "__main__":
    main()