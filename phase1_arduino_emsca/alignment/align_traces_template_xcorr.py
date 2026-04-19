import numpy as np
from numpy.lib.format import open_memmap

# ============================================================
# CONFIG
# ============================================================
TRACES_FILE = "path/to/traces/traces_run_15ktraces.npy"
OUT_FILE = "path/to/aligned/traces/traces_run_aligned.npy"
COARSE_OUT = "path/to/course/shifts/coarse_shifts_run.npy"
FINE_OUT   = "path/to/fine/shifts/fine_shifts_run.npy"
TOTAL_OUT  = "path/to/total/shifts/total_shifts_run.npy"

ALIGN_START = 3200
ALIGN_END = 6200

COARSE_MAX_SHIFT = 120 #80
FINE_MAX_SHIFT = 50 #30

TEMPLATE_TRACES = 200


# ============================================================

def zero_pad_shift(trace, shift):
    out = np.zeros_like(trace)

    if shift == 0:
        out[:] = trace
    elif shift > 0:
        out[shift:] = trace[:-shift]
    else:
        s = -shift
        out[:-s] = trace[s:]

    return out


def best_shift_xcorr(x, ref, max_shift):
    x0 = x - np.mean(x)
    r0 = ref - np.mean(ref)

    corr = np.correlate(x0, r0, mode="full")
    lags = np.arange(-len(x0) + 1, len(x0))

    mask = (lags >= -max_shift) & (lags <= max_shift)
    return int(lags[mask][np.argmax(corr[mask])])


def main():
    traces = np.load(TRACES_FILE, mmap_mode="r")
    n_traces, n_samples = traces.shape

    print("Loaded:", traces.shape)
    print(f"Alignment window: {ALIGN_START}:{ALIGN_END}")

    # --------------------------------------------------------
    # Prepare output memmap (final aligned traces)
    # --------------------------------------------------------
    aligned_out = open_memmap(
        OUT_FILE,
        mode="w+",
        dtype=np.complex64,
        shape=(n_traces, n_samples),
    )

    # --------------------------------------------------------
    # PASS 1: COARSE ALIGNMENT (reference = trace 0)
    # --------------------------------------------------------
    print("\n=== PASS 1: COARSE ALIGNMENT ===")

    ref1 = np.abs(traces[0, ALIGN_START:ALIGN_END]).astype(np.float32)

    coarse_shifts = np.zeros(n_traces, dtype=np.int32)

    for i in range(n_traces):
        x = np.abs(traces[i, ALIGN_START:ALIGN_END]).astype(np.float32)

        shift = best_shift_xcorr(x, ref1, COARSE_MAX_SHIFT)
        coarse_shifts[i] = shift

        aligned_trace = zero_pad_shift(traces[i], shift)
        aligned_out[i] = aligned_trace

        if i % 100 == 0:
            print(f"{i}/{n_traces} coarse aligned (shift={shift})")

    print("\nCoarse shift stats:")
    print("Mean:", float(np.mean(coarse_shifts)))
    print("Std :", float(np.std(coarse_shifts)))

    # --------------------------------------------------------
    # BUILD TEMPLATE (from already aligned data on disk)
    # --------------------------------------------------------
    print("\n=== BUILDING TEMPLATE ===")

    use_n = min(TEMPLATE_TRACES, n_traces)
    template = np.zeros(ALIGN_END - ALIGN_START, dtype=np.float64)

    for i in range(use_n):
        template += np.abs(aligned_out[i, ALIGN_START:ALIGN_END])

    template /= use_n
    template = template.astype(np.float32)

    print(f"Template built from {use_n} traces")

    # --------------------------------------------------------
    # PASS 2: FINE ALIGNMENT (in-place update)
    # --------------------------------------------------------
    print("\n=== PASS 2: FINE ALIGNMENT ===")

    fine_shifts = np.zeros(n_traces, dtype=np.int32)

    for i in range(n_traces):
        x = np.abs(aligned_out[i, ALIGN_START:ALIGN_END]).astype(np.float32)

        shift = best_shift_xcorr(x, template, FINE_MAX_SHIFT)
        fine_shifts[i] = shift

        aligned_out[i] = zero_pad_shift(aligned_out[i], shift)

        if i % 100 == 0:
            print(f"{i}/{n_traces} fine aligned (shift={shift})")

    total_shifts = coarse_shifts + fine_shifts

    print("\nFinal shift stats:")
    print("Mean:", float(np.mean(total_shifts)))
    print("Std :", float(np.std(total_shifts)))

    print("\nDone.")
    # --------------------------------------------------------
    # SAVE SHIFT ARRAYS
    # --------------------------------------------------------
    np.save(COARSE_OUT, coarse_shifts)
    np.save(FINE_OUT, fine_shifts)
    np.save(TOTAL_OUT, total_shifts)

    print("\nSaved shift arrays:")
    print("Coarse:", COARSE_OUT)
    print("Fine  :", FINE_OUT)
    print("Total :", TOTAL_OUT)
    print("Saved:", OUT_FILE)


if __name__ == "__main__":
    main()
