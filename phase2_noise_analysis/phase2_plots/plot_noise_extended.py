import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Data (Add your actual data that is taken from the summarize_noise_results.py here. The following is just an example.)
# -----------------------------
trace_counts = [15000, 30000, 50000]
snr_labels = ["30 dB", "20 dB", "15 dB", "10 dB"]
snr_numeric = [30, 20, 15, 10]

means = {
    "30 dB": [9.00, 8.33, 12.00],
    "20 dB": [5.00, 5.67, 6.33],
    "15 dB": [4.67, 5.00, 5.67],
    "10 dB": [4.67, 4.67, 5.33],
}

stds = {
    "30 dB": [1.63, 1.70, 1.41],
    "20 dB": [2.16, 0.94, 2.05],
    "15 dB": [2.05, 1.63, 1.70],
    "10 dB": [2.05, 1.25, 2.05],
}

# -----------------------------
# Plot 1: Mean ± std vs traces
# -----------------------------
plt.figure(figsize=(8, 5))

for snr in snr_labels:
    plt.errorbar(
        trace_counts,
        means[snr],
        yerr=stds[snr],
        marker='o',
        capsize=4,
        label=snr
    )

plt.xlabel("Number of Traces")
plt.ylabel("Mean Correct Key Bytes")
plt.title("AES Key Recovery Under Noise: Mean ± Standard Deviation")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("figures/noise_vs_traces_errorbars.png", dpi=300)
plt.close()

# -----------------------------
# Plot 2: Heatmap
# -----------------------------
heatmap_data = np.array([
    means["30 dB"],
    means["20 dB"],
    means["15 dB"],
    means["10 dB"],
])

plt.figure(figsize=(8, 5))
im = plt.imshow(heatmap_data, aspect='auto')

plt.xticks(range(len(trace_counts)), trace_counts)
plt.yticks(range(len(snr_labels)), snr_labels)
plt.xlabel("Number of Traces")
plt.ylabel("SNR")
plt.title("Heatmap of Mean Correct Key Bytes")

# annotate cells
for i in range(heatmap_data.shape[0]):
    for j in range(heatmap_data.shape[1]):
        plt.text(
            j, i,
            "{:.2f}".format(heatmap_data[i, j]),
            ha='center',
            va='center'
        )

plt.colorbar(im, label="Mean Correct Key Bytes")
plt.tight_layout()
plt.savefig("figures/noise_heatmap.png", dpi=300)
plt.close()

print("Saved:")
print(" - figures/noise_vs_traces_errorbars.png")
print(" - figures/noise_heatmap.png")