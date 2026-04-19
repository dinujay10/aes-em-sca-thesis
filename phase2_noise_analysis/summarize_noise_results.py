import numpy as np
import csv

# ===============================
# RESULTS (from the runs) 
# Note: these are the "number of correct guesses" out of 15 runs for each setting. Add them as you run the experiments.
# The following is just an example structure, replace the values with your actual results.
# ===============================

results = {
    "30dB": {
        15000: [7, 9, 11],
        30000: [6, 9, 10],
        50000: [13, 13, 10],
    },
    "20dB": {
        15000: [2, 7, 6],
        30000: [5, 7, 5],
        50000: [6, 9, 4],
    },
    "15dB": {
        15000: [2, 7, 5],
        30000: [5, 7, 3],
        50000: [5, 8, 4],
    },
    "10dB": {
        15000: [2, 7, 5],
        30000: [5, 6, 3],
        50000: [5, 8, 3],
    }
}

# ===============================
# COMPUTE STATS
# ===============================

summary = []

print("\n===== SUMMARY TABLE =====\n")
print("SNR\tTraces\tMean\tMin\tMax\tStd")

for snr in sorted(results.keys(), reverse=True):
    for traces in sorted(results[snr].keys()):
        values = np.array(results[snr][traces])

        mean = np.mean(values)
        min_v = np.min(values)
        max_v = np.max(values)
        std = np.std(values)

        print("%s\t%d\t%.2f\t%d\t%d\t%.2f" % (
            snr, traces, mean, min_v, max_v, std
        ))

        summary.append([snr, traces, mean, min_v, max_v, std])

# ===============================
# SAVE TO CSV
# ===============================

csv_file = "noise_summary.csv"

with open(csv_file, "w") as f:
    writer = csv.writer(f)
    writer.writerow(["SNR", "Traces", "Mean", "Min", "Max", "Std"])
    for row in summary:
        writer.writerow(row)

print("\nSaved summary to:", csv_file)

# ===============================
# PLOT-READY OUTPUT (for later)
# ===============================

print("\n===== PLOT DATA =====")

for snr in sorted(results.keys(), reverse=True):
    means = []
    traces_list = []

    for traces in sorted(results[snr].keys()):
        values = np.array(results[snr][traces])
        means.append(np.mean(values))
        traces_list.append(traces)

    print("\nSNR:", snr)
    print("Traces:", traces_list)
    print("Means:", ["%.2f" % m for m in means])