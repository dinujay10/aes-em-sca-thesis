import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIG (OPTIMIZED)
# ============================================================
TRACES_FILE = "path/to/traces/traces_run_15ktraces.npy"
SAMPLE_RATE = 10_000_000

NUM_TRACE_PLOTS = 8          # ↓ reduce plotting load
TRACE_START_INDEX = 0

SMOOTH_WINDOW = 200          # ↓ smaller window (500 is too heavy)

ZOOM_START = None
ZOOM_END = None

NUM_AVG_TRACES = 300         # VERY IMPORTANT (was 1000)

CHUNK_SIZE = 50              # process in batches

# ============================================================

def moving_average(x, w):
    if w <= 1:
        return x
    kernel = np.ones(w, dtype=np.float32) / w
    return np.convolve(x, kernel, mode="same")


def main():
    traces = np.load(TRACES_FILE, mmap_mode="r")
    n_traces, n_samples = traces.shape

    print("=== TRACE FILE INFO ===")
    print(f"Shape: {traces.shape}")
    print(f"Dtype: {traces.dtype}")

    start = 0 if ZOOM_START is None else ZOOM_START
    end = n_samples if ZOOM_END is None else ZOOM_END
    end = min(end, n_samples)

    t = np.arange(start, end) / SAMPLE_RATE * 1000.0

    # ============================================================
    # 1. RAW TRACE PLOTS (LIMITED)
    # ============================================================
    plt.figure(figsize=(12, 6))
    for i in range(NUM_TRACE_PLOTS):
        idx = TRACE_START_INDEX + i
        if idx >= n_traces:
            break
        mag = np.abs(traces[idx, start:end])
        plt.plot(t, mag, linewidth=0.7, alpha=0.7)

    plt.title("Raw Trace Magnitudes")
    plt.xlabel("Time (ms)")
    plt.ylabel("|IQ|")
    plt.tight_layout()
    plt.show()

    # ============================================================
    # 2. SMOOTHED TRACE PLOTS
    # ============================================================
    plt.figure(figsize=(12, 6))
    for i in range(NUM_TRACE_PLOTS):
        idx = TRACE_START_INDEX + i
        if idx >= n_traces:
            break
        mag = np.abs(traces[idx, start:end])
        mag_s = moving_average(mag, SMOOTH_WINDOW)
        plt.plot(t, mag_s, linewidth=1.0, alpha=0.8)

    plt.title(f"Smoothed Traces (window={SMOOTH_WINDOW})")
    plt.xlabel("Time (ms)")
    plt.ylabel("|IQ|")
    plt.tight_layout()
    plt.show()

    # ============================================================
    # 3. AVERAGE TRACE (CHUNKED)
    # ============================================================
    num_avg = min(NUM_AVG_TRACES, n_traces)

    print(f"\nAveraging {num_avg} traces in chunks of {CHUNK_SIZE}...")

    avg_mag = np.zeros(end - start, dtype=np.float64)

    processed = 0
    while processed < num_avg:
        chunk_end = min(processed + CHUNK_SIZE, num_avg)

        chunk = traces[processed:chunk_end, start:end]
        chunk_mag = np.abs(chunk)

        avg_mag += np.sum(chunk_mag, axis=0)

        processed = chunk_end
        print(f"Processed {processed}/{num_avg}")

    avg_mag /= num_avg
    avg_mag = avg_mag.astype(np.float32)

    avg_mag_s = moving_average(avg_mag, SMOOTH_WINDOW)

    # ============================================================
    # 4. PLOT AVERAGE
    # ============================================================
    plt.figure(figsize=(12, 6))
    plt.plot(t, avg_mag, label="Average")
    plt.plot(t, avg_mag_s, label="Smoothed", linewidth=1.5)

    plt.title(f"Average of {num_avg} Traces")
    plt.xlabel("Time (ms)")
    plt.ylabel("|IQ|")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ============================================================
    # 5. PEAK DETECTION
    # ============================================================
    peak_idx = int(np.argmax(avg_mag_s))
    peak_time_ms = t[peak_idx]

    print("\n=== SUMMARY ===")
    print(f"Peak sample index : {peak_idx + start}")
    print(f"Peak time (ms)    : {peak_time_ms:.6f}")


if __name__ == "__main__":
    main()
