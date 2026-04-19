import os
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
TRACES_FILE = "/home/dinu/1RESEARCH_WORK/captures/run32_15k/traces_run32_15k.npy"
OUT_FILE = "figures/variance_mad_scores.png"

START_SAMPLE = 0
END_SAMPLE = 80000
SMOOTH_WINDOW = 1000
NUM_TRACES = 1000
SAMPLE_RATE = 10_000_000


def moving_average(x, w):
    if w <= 1:
        return x.copy()
    kernel = np.ones(w, dtype=np.float32) / w
    return np.convolve(x, kernel, mode="same")


def main():
    os.makedirs("figures", exist_ok=True)

    traces = np.load(TRACES_FILE, mmap_mode="r")
    n_total, n_samples = traces.shape

    n_use = min(NUM_TRACES, n_total)
    end = min(END_SAMPLE, n_samples)
    length = end - START_SAMPLE

    # memory-safe accumulation
    sum_x = np.zeros(length, dtype=np.float64)
    sum_x2 = np.zeros(length, dtype=np.float64)

    for i in range(n_use):
        mag = np.abs(traces[i, START_SAMPLE:end]).astype(np.float32)
        sum_x += mag
        sum_x2 += mag * mag

        if (i + 1) % 200 == 0 or (i + 1) == n_use:
            print(f"Processed {i+1}/{n_use} traces")

    mean_x = sum_x / n_use
    var_curve = (sum_x2 / n_use) - (mean_x ** 2)

    mad_curve = np.zeros(length, dtype=np.float64)
    for i in range(n_use):
        mag = np.abs(traces[i, START_SAMPLE:end]).astype(np.float32)
        mad_curve += np.abs(mag - mean_x)

        if (i + 1) % 200 == 0 or (i + 1) == n_use:
            print(f"MAD pass {i+1}/{n_use} traces")

    mad_curve /= n_use

    var_s = moving_average(var_curve.astype(np.float32), SMOOTH_WINDOW)
    mad_s = moving_average(mad_curve.astype(np.float32), SMOOTH_WINDOW)

    var_peak = int(np.argmax(var_s))
    mad_peak = int(np.argmax(mad_s))

    print("Variance peak sample:", var_peak + START_SAMPLE)
    print("MAD peak sample     :", mad_peak + START_SAMPLE)

    t = np.arange(length) / SAMPLE_RATE * 1000.0

    plt.figure(figsize=(12, 5))
    plt.plot(t, var_s, linewidth=1.5, label="Smoothed variance")
    plt.plot(t, mad_s, linewidth=1.5, label="Smoothed mean absolute deviation")
    plt.xlabel("Time within extracted trace (ms)")
    plt.ylabel("Score")
    plt.title("Variance and MAD score curves")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_FILE, dpi=300, bbox_inches="tight")
    plt.show()

    print("Saved:", OUT_FILE)


if __name__ == "__main__":
    main()