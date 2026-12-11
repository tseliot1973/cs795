# CS 795 Final Project

## Introduction

This project focuses on finding decodable information between benign TLS and TLS C2 sessions.  There are three main functions in the code:
- Dataset Creation
- Classification
- Probe Training

Before replicating project code please use the hugging face library to download the Qwen 3 or GLM 4 models.  Python dependencies are documented in the requirements.txt file.

## Dataset Creation
Dataset creation includes PCAP Data Ingestion and Shuffling Input.  Additionally, a synthetic dataset can be created as a baseline for evaluation.

### PCAP Data Ingestion

- Build the TCP session extractor with `make build` and check the installation with `make verify-ext`.
- Convert each capture to a TLS session JSON file with [ingest_pcap.py](ingest_pcap.py). Use `--label` to assign a positive or negative label to every session from that capture.
- Use `--max-sessions` to sample whole sessions and `--seed` to reproduce the sample.

### Shuffling Input

- Select labeled session exports for each dataset. For the C2 task, benign traffic is negative and C2 traffic is positive.
- Combine two exports with [random_mix.py](random_mix.py). The script shuffles whole sessions, preserving each session’s label and packet order.
- Record the input files and shuffle seed to reproduce the resulting `mixed.tls_sessions.json` file.

### Creating a Random Dataset

- Generate 100 synthetic TLS 1.3 sessions with `python random_baseline_generation.py 100 --seed 42 -o baseline.json`. Each session has randomized packet sizes and timing and contains a TLS record-order violation.
- For a two-class TLS validity dataset, use `random_mix.py` to combine the generated sessions (labeled `positive` by default) with an export of valid sessions labeled `negative`.

## Classification Task

- Use `--task c2`, to replicate project results.  This is also the default.
- Run `python classify_sessions.py --task c2 --input mixed.tls_sessions.json -o tls_validity.sqlite3` to save each session’s true label, predicted label, and score margin to SQLite.
- Use `--few-shot 0` for zero-shot classification or an even count such as `--few-shot 10` for labeled examples split equally between the two classes. The classifier excludes those examples from evaluation.

## Training Probes

A linear probe tests how well a model layer’s activations distinguish the two session labels. The example below uses the last prompt token’s activations from layer 18 of the frozen local Qwen3-8B model to train a logistic classifier for TLS validity.

```sh
python3 probe_training.py --input mixed.tls_sessions.json --task c2 \
  --layer 18 --pooling last --output-dir probe_output/tls_validity_layer_18
```

- Match `--task` and `--few-shot` to the classification run. With mixed input, the script excludes demonstration sessions from both training and testing and reserves 20% of the remaining sessions for testing by default.
- Find the fitted probe in `probe.joblib` under the output directory. The adjacent `training_metadata.json` records the split, test accuracy, ROC AUC, and average precision.
