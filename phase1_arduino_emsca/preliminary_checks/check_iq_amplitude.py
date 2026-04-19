import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# CONFIG
# ============================================================
IQ_FILE = "path/to/the/captures/run_15ktraces.iq"
SAMP_RATE = 10e6

# Read only first N complex samples for quick amplitude check
NUM_SAMPLES_TO_READ = 5_000_000   # 5 million complex64 samples


def main():
    filesize = os.path.getsize(IQ_FILE)
    total_complex_samples = filesize // np.dtype(np.complex64).itemsize

    print(f"File size (bytes): {filesize}")
    print(f"Total complex samples in file: {total_complex_samples}")
    print(f"Approximate duration: {total_complex_samples / SAMP_RATE:.2f} seconds")

    n = min(NUM_SAMPLES_TO_READ, total_complex_samples)
    print(f"\nReading first {n} complex samples only...")

    data = np.fromfile(IQ_FILE, dtype=np.complex64, count=n)

    if len(data) == 0:
        print("ERROR: File is empty or path is wrong!")
        return

    magnitude = np.abs(data)

    print(f"Max amplitude: {magnitude.max():.4f}")
    print(f"Mean amplitude: {magnitude.mean():.4f}")
    print(f"Std amplitude: {magnitude.std():.4f}")

    saturation_threshold = 0.9
    saturated = np.sum(magnitude > saturation_threshold)

    print(f"Saturated samples: {saturated} ({saturated/len(magnitude)*100:.4f}%)")

    if saturated > 0:
        print("WARNING: Signal is saturating! Reduce gains.")
    elif magnitude.max() < 0.01:
        print("WARNING: Signal very weak. Increase gains.")
    else:
        print("Gain levels look OK.")

    plt.figure(figsize=(10, 4))
    plt.hist(magnitude, bins=100, alpha=0.7)
    plt.xlabel("Amplitude")
    plt.ylabel("Count")
    plt.title("Amplitude distribution - sampled check")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
