import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
TRACES_FILE = "path/to/traces/traces_run_15ktraces.npy"

START_SAMPLE = 0
END_SAMPLE = 80000

SMOOTH_WINDOW = 500       # reduced from 1000 for lighter processing
NUM_TRACES = 1000         # can increase later if stable
CHUNK_SIZE = 50           # process traces in small batches

SAMPLE_RATE = 10_000_000


def moving_average(x, w):
    if w <= 1:
        return x
    kernel = np.ones(w, dtype=np.float32) / w
    return np.convolve(x, kernel, mode="same")


def main():
    traces = np.load(TRACES_FILE, mmap_mode="r")
    n_total, n_samples = traces.shape

    n_use = min(NUM_TRACES, n_total)
    end = min(END_SAMPLE, n_samples)
    win_len = end - START_SAMPLE

    print("=== TRACE FILE INFO ===")
    print(f"Trace file          : {TRACES_FILE}")
    print(f"Shape total         : {traces.shape}")
    print(f"Using traces        : {n_use}")
    print(f"Using samples       : {START_SAMPLE}:{end}")
    print(f"Window length       : {win_len}")
    print(f"Chunk size          : {CHUNK_SIZE}")

    # --------------------------------------------------------
    # PASS 1: compute mean trace magnitude
    # --------------------------------------------------------
    print("\n=== PASS 1: COMPUTING MEAN TRACE ===")
    mean_curve = np.zeros(win_len, dtype=np.float64)

    processed = 0
    while processed < n_use:
        chunk_end = min(processed + CHUNK_SIZE, n_use)
        chunk = traces[processed:chunk_end, START_SAMPLE:end]
        chunk_mag = np.abs(chunk).astype(np.float32)

        mean_curve += np.sum(chunk_mag, axis=0)
        processed = chunk_end

        print(f"Processed {processed}/{n_use} for mean")

    mean_curve /= n_use
    mean_curve = mean_curve.astype(np.float32)

    # --------------------------------------------------------
    # PASS 2: compute variance and MAD
    # --------------------------------------------------------
    print("\n=== PASS 2: COMPUTING VARIANCE + MAD ===")
    var_accum = np.zeros(win_len, dtype=np.float64)
    mad_accum = np.zeros(win_len, dtype=np.float64)

    processed = 0
    while processed < n_use:
        chunk_end = min(processed + CHUNK_SIZE, n_use)
        chunk = traces[processed:chunk_end, START_SAMPLE:end]
        chunk_mag = np.abs(chunk).astype(np.float32)

        diff = chunk_mag - mean_curve[None, :]
        var_accum += np.sum(diff ** 2, axis=0)
        mad_accum += np.sum(np.abs(diff), axis=0)

        processed = chunk_end
        print(f"Processed {processed}/{n_use} for variance/MAD")

    var_curve = (var_accum / n_use).astype(np.float32)
    mad_curve = (mad_accum / n_use).astype(np.float32)

    # --------------------------------------------------------
    # SMOOTHING
    # --------------------------------------------------------
    var_s = moving_average(var_curve, SMOOTH_WINDOW)
    mad_s = moving_average(mad_curve, SMOOTH_WINDOW)

    var_score = float(np.max(var_s))
    mad_score = float(np.max(mad_s))

    var_peak = int(np.argmax(var_s))
    mad_peak = int(np.argmax(mad_s))

    print("\n=== SUMMARY SCORES ===")
    print(f"Variance score      : {var_score:.10f}")
    print(f"MAD score           : {mad_score:.10f}")
    print(f"Variance peak idx   : {var_peak + START_SAMPLE}")
    print(f"Variance peak time  : {(var_peak + START_SAMPLE)/SAMPLE_RATE*1000:.6f} ms")
    print(f"MAD peak idx        : {mad_peak + START_SAMPLE}")
    print(f"MAD peak time       : {(mad_peak + START_SAMPLE)/SAMPLE_RATE*1000:.6f} ms")

    # --------------------------------------------------------
    # PLOT
    # --------------------------------------------------------
    t = np.arange(win_len) / SAMPLE_RATE * 1000.0

    plt.figure(figsize=(12, 5))
    plt.plot(t, var_s, label="Smoothed variance")
    plt.plot(t, mad_s, label="Smoothed mean abs deviation")
    plt.title("Capture candidate score curves")
    plt.xlabel("Time within extracted window (ms)")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
