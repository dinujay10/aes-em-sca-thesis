import numpy as np
import os

# ============================================================
# CONFIG
# ============================================================
IQ_FILE = "path/to/captures/run_15ktraces.iq"
TS_FILE = "path/to/timestamp/timestamps_run.npy"
OUT_FILE = "path/to/destination/estimated_indices_run.npy"

SAMPLE_RATE = 10_000_000  # 10 MHz

def main():
    file_size = os.path.getsize(IQ_FILE)
    total_complex64_samples = file_size // 8
    duration_s = total_complex64_samples / SAMPLE_RATE

    timestamps = np.load(TS_FILE)
    est_idx = np.round(timestamps * SAMPLE_RATE).astype(np.int64)

    print("=== CAPTURE INFO ===")
    print(f"IQ file                     : {IQ_FILE}")
    print(f"Timestamps file             : {TS_FILE}")
    print(f"File size (bytes)           : {file_size}")
    print(f"Total complex64 samples     : {total_complex64_samples}")
    print(f"Capture duration (s)        : {duration_s:.6f}")

    print("\n=== TIMESTAMP INFO ===")
    print(f"Number of timestamps        : {len(timestamps)}")
    print(f"First timestamp (s)         : {timestamps[0]:.6f}")
    print(f"Last timestamp (s)          : {timestamps[-1]:.6f}")
    print(f"Timestamp span (s)          : {timestamps[-1]-timestamps[0]:.6f}")

    if len(timestamps) > 1:
        dt = np.diff(timestamps)
        print(f"Mean dt (s)                 : {dt.mean():.6f}")
        print(f"Min dt (s)                  : {dt.min():.6f}")
        print(f"Max dt (s)                  : {dt.max():.6f}")
        print(f"Avg samples per event       : {dt.mean() * SAMPLE_RATE:.2f}")

    valid = np.sum((est_idx >= 0) & (est_idx < total_complex64_samples))
    print("\n=== ESTIMATED SAMPLE INDICES ===")
    print(f"Valid estimated indices     : {valid} / {len(est_idx)}")
    print(f"First 10 estimated indices  : {est_idx[:10]}")

    if len(est_idx) > 1:
        ds = np.diff(est_idx)
        print(f"Mean spacing (samples)      : {ds.mean():.2f}")
        print(f"Min spacing (samples)       : {ds.min()}")
        print(f"Max spacing (samples)       : {ds.max()}")

    np.save(OUT_FILE, est_idx)
    print(f"\nSaved estimated indices to: {OUT_FILE}")

if __name__ == "__main__":
    main()
