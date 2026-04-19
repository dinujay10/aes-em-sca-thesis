import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
TRACES_FILE = "/home/dinu/1RESEARCH_WORK/captures/run32_15k/traces_run32_aligned_v2.npy"
SAMPLE_RATE = 10_000_000

NUM_AVG_TRACES = 200

# wider context
PLOT_START = 2900
PLOT_END   = 7000

WINDOW_1 = (3200, 6200)   # exploratory
WINDOW_2 = (3600, 5200)   # refined

SMOOTH = True
SMOOTH_WINDOW = 80   # increased smoothing


def moving_average(x, w):
    if w <= 1:
        return x.copy()
    kernel = np.ones(w, dtype=np.float32) / w
    return np.convolve(x, kernel, mode="same")


def main():
    traces = np.load(TRACES_FILE, mmap_mode="r")
    n_traces, n_samples = traces.shape

    start = max(0, PLOT_START)
    end = min(PLOT_END, n_samples)

    num_avg = min(NUM_AVG_TRACES, n_traces)

    # ============================================================
    # Compute average trace
    # ============================================================
    avg_mag = np.zeros(end - start, dtype=np.float64)

    for i in range(num_avg):
        avg_mag += np.abs(traces[i, start:end])

    avg_mag /= num_avg
    avg_mag = avg_mag.astype(np.float32)

    if SMOOTH:
        avg_plot = moving_average(avg_mag, SMOOTH_WINDOW)
    else:
        avg_plot = avg_mag

    t = np.arange(start, end) / SAMPLE_RATE * 1000.0

    # ============================================================
    # Plot
    # ============================================================
    plt.figure(figsize=(12, 5))

    # main trace
    plt.plot(t, avg_plot, linewidth=1.6, color="blue", label="Average aligned trace")

    # ------------------------------------------------------------
    # Window 1 (exploratory - lighter)
    # ------------------------------------------------------------
    w1s, w1e = WINDOW_1
    plt.axvspan(
        w1s / SAMPLE_RATE * 1000.0,
        w1e / SAMPLE_RATE * 1000.0,
        color="orange",
        alpha=0.25,
        label="Window 1: 3200–6200"
    )

    # ------------------------------------------------------------
    # Window 2 (refined - darker)
    # ------------------------------------------------------------
    w2s, w2e = WINDOW_2
    plt.axvspan(
        w2s / SAMPLE_RATE * 1000.0,
        w2e / SAMPLE_RATE * 1000.0,
        color="green",
        alpha=0.35,
        label="Window 2: 3600–5200"
    )

    # ============================================================
    # Labels & style
    # ============================================================
    plt.title(f"Leakage windows on average aligned EM trace (first {num_avg} traces)")
    plt.xlabel("Time within extracted trace (ms)")
    plt.ylabel("Average |IQ|")

    plt.grid(alpha=0.2)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()