import os
import gc
import time
import numpy as np
from numpy.lib.format import open_memmap

# ============================================================
# CONFIG
# ============================================================
IQ_FILE = "path/to/captures/run_15ktraces.iq"
INDICES_FILE = "path/to/estimated/indices/estimated_indices_run.npy"

OUT_TRACES_FILE = "path/to/traces/traces_run3_15ktraces.npy"
OUT_CENTERS_FILE = "path/to/centers/centers_run_15traces.npy"
PRE_SAMPLES = 20_000
POST_SAMPLES = 60_000
OFFSET_SAMPLES = 0

# flush every N extracted traces
FLUSH_EVERY = 250


def main():
    indices = np.load(INDICES_FILE, mmap_mode="r")
    print("=== LOADING INDICES ===")
    print(f"Number of indices: {len(indices)}")

    iq = np.memmap(IQ_FILE, dtype=np.complex64, mode="r")
    total_samples = len(iq)

    print("\n=== MAPPING IQ FILE ===")
    print(f"Total samples in file: {total_samples}")

    win_len = PRE_SAMPLES + POST_SAMPLES
    print("\n=== EXTRACTION CONFIG ===")
    print(f"PRE samples     : {PRE_SAMPLES}")
    print(f"POST samples    : {POST_SAMPLES}")
    print(f"Window length   : {win_len}")
    print(f"Offset applied  : {OFFSET_SAMPLES}")
    print(f"Flush every     : {FLUSH_EVERY}")

    # --------------------------------------------------------
    # First pass: count valid traces only
    # --------------------------------------------------------
    n_valid = 0
    skipped = 0
    for idx in indices:
        center = int(idx) + OFFSET_SAMPLES
        start = center - PRE_SAMPLES
        end = center + POST_SAMPLES
        if start < 0 or end > total_samples:
            skipped += 1
        else:
            n_valid += 1

    print("\n=== VALIDITY CHECK ===")
    print(f"Total requested traces : {len(indices)}")
    print(f"Valid traces           : {n_valid}")
    print(f"Skipped traces         : {skipped}")

    if n_valid == 0:
        print("ERROR: No valid traces to extract.")
        return

    # --------------------------------------------------------
    # Create output memmap
    # --------------------------------------------------------
    traces_out = open_memmap(
        OUT_TRACES_FILE,
        mode="w+",
        dtype=np.complex64,
        shape=(n_valid, win_len),
    )
    centers_out = np.memmap(
        OUT_CENTERS_FILE + ".tmp",
        mode="w+",
        dtype=np.int64,
        shape=(n_valid,),
    )

    print("\n=== EXTRACTING TO DISK ===")
    out_i = 0

    for i, idx in enumerate(indices):
        center = int(idx) + OFFSET_SAMPLES
        start = center - PRE_SAMPLES
        end = center + POST_SAMPLES

        if start < 0 or end > total_samples:
            continue

        # direct slice copy
        traces_out[out_i, :] = iq[start:end]
        centers_out[out_i] = center
        out_i += 1

        if out_i % 100 == 0:
            print(f"Processed {out_i}/{n_valid}")

        if out_i % FLUSH_EVERY == 0:
            traces_out.flush()
            centers_out.flush()
            gc.collect()
            time.sleep(0.05)

    # final flush
    traces_out.flush()
    centers_out.flush()

    # convert centers tmp memmap into .npy cleanly
    centers_arr = np.array(centers_out, dtype=np.int64)
    np.save(OUT_CENTERS_FILE, centers_arr)

    # cleanup temp memmap
    del traces_out
    del centers_out
    os.remove(OUT_CENTERS_FILE + ".tmp")

    print("\n=== EXTRACTION SUMMARY ===")
    print(f"Extracted traces       : {out_i}")
    print(f"Final shape            : ({out_i}, {win_len})")

    print("\n=== SAVING FILES ===")
    print(f"Saved traces to  : {OUT_TRACES_FILE}")
    print(f"Saved centers to : {OUT_CENTERS_FILE}")


if __name__ == "__main__":
    main()
