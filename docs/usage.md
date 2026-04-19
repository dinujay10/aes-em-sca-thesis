# Usage Guide

This document explains how to use the code in this repository for the two experimental phases of the thesis:

1. **Phase 1: Arduino-based EM-SCA on AES-128**
2. **Phase 2: Noise robustness analysis using a pre-collected dataset**

---

## 1. Repository Overview

The repository is organized into two main phases:

- `phase1_arduino_emsca/`
  Contains code related to electromagnetic trace acquisition, preprocessing, alignment, and Correlation Electromagnetic Analysis (CEMA) on the Arduino UNO dataset.

- `phase2_noise_analysis/`
  Contains code related to additive white Gaussian noise (AWGN) injection, profiled attack execution, result aggregation, and plotting for the noise robustness analysis.

---

## 2. Requirements

Install the Python dependencies using:

```bash
pip install -r requirements.txt
```

### Additional External Tools

The following tools are required but are not installed via `requirements.txt`:

- GNU Radio Companion
- HackRF One drivers and `gr-osmosdr`
- Docker
- `sc-attack` environment (used inside Docker)

---

## 3. Phase 1: Arduino-Based EM-SCA

### 3.1 Overview

Phase 1 evaluates electromagnetic leakage from an Arduino UNO executing AES-128 encryption. The general workflow is:

1. Generate and send plaintexts to the Arduino
2. Capture raw IQ traces using HackRF One
3. Estimate encryption event locations
4. Extract traces
5. Align traces
6. Run CEMA
7. Export CSV results
8. Plot and analyze recovery trends

### 3.2 Data Acquisition

The Arduino UNO runs a fixed-key AES-128 encryption loop. The host sends plaintexts over serial, while the HackRF One records IQ samples.

Typical data produced at this stage:

| File | Format |
|------|--------|
| Raw SDR capture | `.iq` |
| Plaintexts | `.txt` |
| Event timestamps | `.npy` |

### 3.3 Trace Extraction and Preprocessing

After capture, the continuous IQ recording is segmented into individual traces using timestamp-derived sample indices. The extracted traces are then:

- Converted to magnitude form
- Aligned using cross-correlation
- Saved as NumPy arrays

Expected intermediate files include:

| File | Format |
|------|--------|
| Extracted traces | `.npy` |
| Aligned traces | `.npy` |
| Event indices | `.npy` |

### 3.4 Running CEMA

The CEMA scripts evaluate AES byte-wise key recovery across multiple trace counts and leakage windows.

A typical run produces:

- Per-byte ranks
- True and best correlations
- Correlation gaps
- CSV output for later analysis

Example command:

```bash
python run_cema.py
```

> Replace `run_cema.py` with the actual filename used in your repository.

### 3.5 Expected Outputs

Typical outputs from Phase 1 include:

- `full_cema_results.csv`
- Rank plots
- Average-rank plots
- Threshold-based recovery plots
- Per-byte best-rank plots

---

## 4. Phase 2: Noise Robustness Analysis

### 4.1 Overview

Phase 2 evaluates the robustness of AES-128 key recovery under controlled additive white Gaussian noise (AWGN) degradation using a previously collected dataset.

The general workflow is:

1. Start from the original profiling and attack datasets
2. Generate noisy versions of the attack dataset at selected SNR levels
3. Run the profiled attack using `sc-attack`
4. Repeat across multiple seeds
5. Aggregate the results
6. Generate summary plots

### 4.2 Dataset Assumptions

The original dataset is expected to include:

- A profiling dataset
- An attack dataset
- Metadata files such as plaintexts and known keys

In this work:

- The profiling dataset is kept **fixed**
- Only the attack dataset is modified by noise injection

### 4.3 AWGN Injection

Noise is added trace-by-trace according to a specified SNR level.

```bash
python add_awgn.py
```

> Replace `add_awgn.py` with the actual filename used in your repository.

Common experimental parameters:

| Parameter | Values |
|-----------|--------|
| SNR levels | 30 dB, 20 dB, 15 dB, 10 dB |
| Seeds | 111, 222, 333 |

### 4.4 Running the Profiled Attack

The profiled attack is executed inside the Docker environment using `sc-attack`.

```bash
sc-attack --norm \
  --data-path /path/to/noisy_attack_dataset/ \
  --start-point 615 --end-point 715 \
  --num-traces 15000 \
  attack /path/to/profiling_dataset/ \
  --attack-algo pcc --variable p_xor_k
```

The following parameters are typically varied:

- Noisy attack dataset path
- Trace count
- Seed
- SNR level

### 4.5 Result Aggregation

After running attacks across all seeds and SNR levels, results are summarized using:

```bash
python summarize_noise_results.py
```

Typical summary metrics include:

- Mean number of correctly recovered bytes
- Minimum & maximum
- Standard deviation

### 4.6 Plot Generation

```bash
python plot_noise_results.py
```

Plotting scripts visualize the relationship between:

- Trace count and recovery performance
- SNR and recovery performance
- Mean ± standard deviation across seeds
- Heatmap of recovery performance across SNR and trace count

### 4.7 Expected Outputs

Typical outputs from Phase 2 include:

| File | Description |
|------|-------------|
| `noise_summary.csv` | Aggregated results |
| `noise_vs_traces.png` | Recovery vs. trace count |
| `snr_vs_performance.png` | Recovery vs. SNR |
| `noise_vs_traces_errorbars.png` | With error bars |
| `noise_heatmap.png` | Heatmap across SNR and trace count |

---

## 5. Reproducibility Notes

To reproduce the results as closely as possible:

- Keep the profiling dataset unchanged during noise experiments
- Use the same random seeds across runs
- Ensure consistent SNR levels
- Keep attack parameters fixed across comparisons
- Update file paths according to your local environment

---

## 6. Data Availability

Due to file size limitations, large raw datasets are not included in this repository. The repository provides:

- Implementation code
- Analysis scripts
- Plotting scripts
- Sample formats and structure descriptions

> Users should adapt file paths to their local environment before running the scripts.

---

## 7. Notes for Readers

This repository accompanies the thesis:

> **Cryptographic Key Retrieval Using Electromagnetic Side-Channel Analysis for Digital Forensics**

The code is intended to support transparency and reproducibility of the implementation described in the thesis. Some scripts may require path adjustments depending on the local system setup.
