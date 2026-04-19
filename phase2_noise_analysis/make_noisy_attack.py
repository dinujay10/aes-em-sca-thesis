import os
import glob
import shutil
import numpy as np

# ========= CONFIG =========
SRC_DIR = "path/to/profiling/dataset/directory"  # Update this to your profiling dataset directory
DST_DIR = "path/to/noisy/dataset/directory"  # Update this to your desired noisy dataset destination directory

SNR_DB = 10.0
RNG_SEED = 333
COPY_EXTRA_FILES = ["key_.txt", "pt_.txt", "nohup50kpdfattack.out"]
# ==========================

np.random.seed(RNG_SEED)

if not os.path.exists(DST_DIR):
    os.makedirs(DST_DIR)

# Copy metadata files unchanged
for fname in COPY_EXTRA_FILES:
    src_path = os.path.join(SRC_DIR, fname)
    dst_path = os.path.join(DST_DIR, fname)
    if os.path.exists(src_path):
        shutil.copy2(src_path, dst_path)
        print("Copied metadata:", fname)

trace_files = sorted(glob.glob(os.path.join(SRC_DIR, "avg__*.npy")))

if not trace_files:
    raise RuntimeError("No avg__*.npy files found in source directory.")

print("Found", len(trace_files), "trace files.")

for idx, trace_path in enumerate(trace_files, start=1):
    trace = np.load(trace_path)

    # Convert to float64 for safe noise addition
    trace = trace.astype(np.float64, copy=False)

    # Signal power
    signal_power = np.mean(trace ** 2)

    # Avoid division problems for zero-power traces
    if signal_power == 0:
        noise = np.zeros_like(trace)
    else:
        snr_linear = 10 ** (SNR_DB / 10.0)
        noise_power = signal_power / snr_linear
        noise_std = np.sqrt(noise_power)
        noise = np.random.normal(loc=0.0, scale=noise_std, size=trace.shape)

    noisy_trace = trace + noise

    out_path = os.path.join(DST_DIR, os.path.basename(trace_path))
    np.save(out_path, noisy_trace)

    if idx % 5000 == 0 or idx == len(trace_files):
        print("Processed", idx, "/", len(trace_files))

print("\nDone. Noisy dataset saved to:\n", DST_DIR)
print("Applied AWGN at", SNR_DB, "dB")