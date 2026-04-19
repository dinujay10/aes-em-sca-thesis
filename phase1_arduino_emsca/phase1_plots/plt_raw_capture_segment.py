import numpy as np
import matplotlib.pyplot as plt
import os

# ============================================================
# CONFIG
# ============================================================
IQ_FILE = "/home/dinu/1RESEARCH_WORK/captures/run32_15k/run32_15k.iq"
SAMPLE_RATE = 10_000_000  # 10 MHz

# choose a small raw segment to display
START_SAMPLE = 0
NUM_SAMPLES = 80000   # 200k samples = 20 ms

# optional: smoothing for prettier figure
SMOOTH = True
SMOOTH_WINDOW = 300

def moving_average(x, w):
    if w <= 1:
        return x
    kernel = np.ones(w, dtype=np.float32) / w
    return np.convolve(x, kernel, mode="same")

def main():
    file_size = os.path.getsize(IQ_FILE)
    total_complex = file_size // np.dtype(np.complex64).itemsize

    print("=== RAW IQ INFO ===")
    print("File:", IQ_FILE)
    print("Total complex samples:", total_complex)

    end_sample = min(START_SAMPLE + NUM_SAMPLES, total_complex)

    iq = np.memmap(IQ_FILE, dtype=np.complex64, mode="r")
    seg = iq[START_SAMPLE:end_sample]

    mag = np.abs(seg).astype(np.float32)
    if SMOOTH:
        mag = moving_average(mag, SMOOTH_WINDOW)

    t_ms = np.arange(len(mag)) / SAMPLE_RATE * 1000.0

    plt.figure(figsize=(10, 3))
    plt.plot(t_ms, mag, linewidth=1.0)
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude |IQ|")
    plt.title("Example raw capture segment before trace extraction")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()