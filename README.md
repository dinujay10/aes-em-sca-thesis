# EM Side-Channel Analysis of AES-128

This repository contains the implementation and analysis code for my undergraduate thesis on Cryptographic Key Retrieval Using Electromagnetic Side-Channel Analysis for Digital Forensics.

##  Overview

The work is divided into two phases:

### Phase 1: Arduino-Based EM-SCA
- Target: Arduino UNO (ATmega328P)
- Acquisition: HackRF One + H-loop antenna
- Attack: Correlation Electromagnetic Analysis (CEMA)

### Phase 2: Noise Robustness Analysis
- Dataset: Screaming Channels (nRF52832)
- Noise Model: Additive White Gaussian Noise (AWGN)
- Tool: sc-attack (profiled attack)
- Evaluation: Effect of SNR and trace count

##  Requirements

- Python 3.10+
- NumPy
- Matplotlib
- Docker (for sc-attack)

Install dependencies:
```bash
pip install -r requirements.txt

### Additional Tools (not included in requirements.txt)

- GNU Radio Companion (for SDR acquisition)
- HackRF One drivers
- Docker (for running sc-attack framework)
- Tools for sc-attack are not included here and must be installed separately.
