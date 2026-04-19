import matplotlib.pyplot as plt

# Add the actual data (trace count and mean values) from your results here. The following is just an example.
data = {
    "30dB": ([15000, 30000, 50000], [9.00, 8.33, 12.00]),
    "20dB": ([15000, 30000, 50000], [5.00, 5.67, 6.33]),
    "15dB": ([15000, 30000, 50000], [4.67, 5.00, 5.67]),
    "10dB": ([15000, 30000, 50000], [4.67, 4.67, 5.33]),
}

# Create plot
plt.figure()

for snr in sorted(data.keys(), reverse=True):
    traces, means = data[snr]
    plt.plot(traces, means, marker='o', label=snr)

# Labels and title
plt.xlabel("Number of Traces")
plt.ylabel("Mean Correct Key Bytes")
plt.title("Effect of Noise on AES Key Recovery")

# Legend
plt.legend()

# Grid
plt.grid()

# Save figure
plt.savefig("noise_analysis_plot.png")

# Show plot
plt.show()