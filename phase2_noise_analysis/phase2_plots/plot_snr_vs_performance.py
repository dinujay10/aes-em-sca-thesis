import matplotlib.pyplot as plt

# Add the actual data (SNR and mean values) from your results here. The following is just an example.
snr = [30, 20, 15, 10]
means = [12.00, 6.33, 5.67, 5.33]

plt.figure()
plt.plot(snr, means, marker='o')
plt.xlabel("SNR (dB)")
plt.ylabel("Mean Correct Bytes")
plt.title("Effect of SNR on AES Key Recovery (50000 traces)")
plt.grid()
plt.savefig("snr_vs_performance.png")
plt.show()