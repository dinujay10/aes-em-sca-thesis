import gc
import numpy as np

# ============================================================
# CONFIG
# ============================================================
TRACES_FILE = "path/to/aligned/traces/traces_run_aligned.npy"
PT_FILE = "path/to/plaintexts/plaintexts_run.txt"

NUM_TRACES = 15000

WINDOWS = [
    (3200, 6200),
    (3600, 5200),
    (3900, 4700),
]

BYTE_INDICES = [0, 4, 8, 12]

KEY = [
    0x1a, 0x93, 0xc0, 0x57,
    0x03, 0xc0, 0x21, 0x05,
    0xb8, 0x78, 0x66, 0x39,
    0x70, 0x90, 0xdd, 0xcb
]

SBOX = np.array([
0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
], dtype=np.uint8)


def hw(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x[:, None], axis=1).sum(axis=1).astype(np.float32)


def load_plaintexts(pt_file: str, n: int) -> np.ndarray:
    pts = []
    with open(pt_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                pts.append(bytes.fromhex(line))
    pts = pts[:n]
    return np.array([list(p) for p in pts], dtype=np.uint8)


def corr_1d_vs_2d(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    Y = Y.astype(np.float32, copy=False)

    x_center = x - x.mean()
    Y_center = Y - Y.mean(axis=0, keepdims=True)

    num = x_center @ Y_center
    den = np.sqrt(np.sum(x_center ** 2) * np.sum(Y_center ** 2, axis=0)) + 1e-12
    return num / den


def attack_one_byte(X: np.ndarray, pts: np.ndarray, byte_index: int):
    true_key = KEY[byte_index]
    pt_byte = pts[:, byte_index]

    max_corrs = np.zeros(256, dtype=np.float32)

    for kguess in range(256):
        inter = SBOX[np.bitwise_xor(pt_byte, kguess)]
        leakage = hw(inter)
        corr = corr_1d_vs_2d(leakage, X)
        max_corrs[kguess] = np.max(np.abs(corr))

    ranked = np.argsort(max_corrs)[::-1]
    true_rank = int(np.where(ranked == true_key)[0][0]) + 1
    best_guess = int(ranked[0])
    true_corr = float(max_corrs[true_key])
    best_corr = float(max_corrs[best_guess])
    gap = best_corr - true_corr

    return {
        "byte": byte_index,
        "true_key": true_key,
        "best_guess": best_guess,
        "true_rank": true_rank,
        "true_corr": true_corr,
        "best_corr": best_corr,
        "gap": gap,
    }


def print_table(window, results):
    start, end = window
    print("\n" + "=" * 78)
    print(f"WINDOW: {start}:{end}")
    print("=" * 78)
    print("{:>4}  {:>7}  {:>9}  {:>6}  {:>10}  {:>10}  {:>10}".format(
        "Byte", "TrueKey", "BestGuess", "Rank", "TrueCorr", "BestCorr", "Gap"
    ))
    print("-" * 78)
    for r in results:
        print("{:>4}  0x{:02x}     0x{:02x}       {:>6}  {:>10.6f}  {:>10.6f}  {:>10.6f}".format(
            r["byte"], r["true_key"], r["best_guess"], r["true_rank"],
            r["true_corr"], r["best_corr"], r["gap"]
        ))


def build_window_matrix(traces, n_use, start, end):
    win_len = end - start
    X = np.empty((n_use, win_len), dtype=np.float32)

    for i in range(n_use):
        X[i] = np.abs(traces[i, start:end])

        if (i + 1) % 500 == 0:
            print(f"  Loaded {i+1}/{n_use} traces for window {start}:{end}")

    return X


def main():
    traces = np.load(TRACES_FILE, mmap_mode="r")
    n_total, n_samples = traces.shape
    n_use = min(NUM_TRACES, n_total)

    pts = load_plaintexts(PT_FILE, n_use)
    if len(pts) != n_use:
        raise ValueError(f"Plaintext count ({len(pts)}) does not match requested traces ({n_use})")

    print("=== LOADING DATA ===")
    print("Trace file         :", TRACES_FILE)
    print("Plaintext file     :", PT_FILE)
    print("Using traces       :", n_use)
    print("Trace shape total  :", traces.shape)
    print("Byte indices       :", BYTE_INDICES)
    print("Windows            :", WINDOWS)

    for window in WINDOWS:
        start, end = window
        if start < 0 or end > n_samples or start >= end:
            print(f"\nSkipping invalid window {start}:{end}")
            continue

        print(f"\nPreparing window matrix for {start}:{end} ...")
        X = build_window_matrix(traces, n_use, start, end)

        results = []
        for byte_index in BYTE_INDICES:
            print(f"  Attacking byte {byte_index} ...")
            results.append(attack_one_byte(X, pts, byte_index))

        print_table(window, results)

        del X
        gc.collect()


if __name__ == "__main__":
    main()
