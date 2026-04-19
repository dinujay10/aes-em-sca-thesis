import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
UNALIGNED_FILE = "/home/dinu/1RESEARCH_WORK/captures/run32_15k/traces_run32_15k.npy"
ALIGNED_FILE   = "/home/dinu/1RESEARCH_WORK/captures/run32_15k/traces_run32_aligned_v2.npy"

SAMPLE_RATE = 10_000_000

# zoom into the region you want to show
ZOOM_START = 3800
ZOOM_END   = 4800

# choose a few traces spread out a bit
# TRACE_INDICES = [0, 50, 100, 150, 200]
TRACE_INDICES = [0, 200, 400, 600, 800]

# display-only smoothing
# DISPLAY_SMOOTH = 40
DISPLAY_SMOOTH = 60

# vertical spacing between traces
# STACK_OFFSET = 4.5
STACK_OFFSET = 5.5

# average comparison
NUM_AVG_TRACES = 200
AVG_SMOOTH = 50


def moving_average(x, w):
    if w <= 1:
        return x.copy()
    kernel = np.ones(w, dtype=np.float32) / w
    return np.convolve(x, kernel, mode="same")


def normalize_trace(x):
    x = x.astype(np.float32)
    s = np.std(x)
    if s < 1e-12:
        return x - np.mean(x)
    return (x - np.mean(x)) / s


def main():
    unaligned = np.load(UNALIGNED_FILE, mmap_mode="r")
    aligned = np.load(ALIGNED_FILE, mmap_mode="r")

    if unaligned.shape != aligned.shape:
        raise ValueError("Unaligned and aligned files do not have the same shape")

    n_traces, n_samples = unaligned.shape

    start = max(0, ZOOM_START)
    end = min(ZOOM_END, n_samples)
    if start >= end:
        raise ValueError("Invalid zoom window")

    t = np.arange(start, end) / SAMPLE_RATE * 1000.0

    print("=== FILE INFO ===")
    print("Unaligned:", unaligned.shape, unaligned.dtype)
    print("Aligned  :", aligned.shape, aligned.dtype)
    print(f"Zoom window: {start}:{end} ({(end-start)/SAMPLE_RATE*1000:.3f} ms)")
    print("Trace indices shown:", TRACE_INDICES)

    # --------------------------------------------------------
    # Figure 5A: stacked traces before vs after alignment
    # --------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    for plot_i, idx in enumerate(TRACE_INDICES):
        if idx >= n_traces:
            continue

        mag_u = np.abs(unaligned[idx, start:end]).astype(np.float32)
        mag_a = np.abs(aligned[idx, start:end]).astype(np.float32)

        mag_u = moving_average(mag_u, DISPLAY_SMOOTH)
        mag_a = moving_average(mag_a, DISPLAY_SMOOTH)

        mag_u = normalize_trace(mag_u)
        mag_a = normalize_trace(mag_a)

        offset = plot_i * STACK_OFFSET

        axes[0].plot(t, mag_u + offset, linewidth=1.2)
        axes[1].plot(t, mag_a + offset, linewidth=1.2)

    axes[0].set_title("Extracted traces before alignment")
    axes[0].set_ylabel("Normalized |IQ| + offset")

    axes[1].set_title("Extracted traces after alignment")
    axes[1].set_xlabel("Time within extracted trace (ms)")
    axes[1].set_ylabel("Normalized |IQ| + offset")

    # optional guide lines for the shown region edges
    for ax in axes:
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # Figure 5B: average trace before vs after alignment
    # --------------------------------------------------------
    num_avg = min(NUM_AVG_TRACES, n_traces)

    avg_u = np.zeros(end - start, dtype=np.float64)
    avg_a = np.zeros(end - start, dtype=np.float64)

    for i in range(num_avg):
        avg_u += np.abs(unaligned[i, start:end])
        avg_a += np.abs(aligned[i, start:end])

    avg_u /= num_avg
    avg_a /= num_avg

    avg_u = avg_u.astype(np.float32)
    avg_a = avg_a.astype(np.float32)

    avg_u_plot = moving_average(avg_u, AVG_SMOOTH)
    avg_a_plot = moving_average(avg_a, AVG_SMOOTH)

    plt.figure(figsize=(11, 4))
    plt.plot(t, avg_u_plot, label="Before alignment", linewidth=1.3)
    plt.plot(t, avg_a_plot, label="After alignment", linewidth=1.3)
    plt.xlabel("Time within extracted trace (ms)")
    plt.ylabel("Average |IQ|")
    plt.title(f"Average of first {num_avg} extracted traces")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()