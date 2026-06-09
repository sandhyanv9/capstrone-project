# Baseline: Unseen 50-Prompt Benchmark

Date: 2026-06-09

## Purpose

This is the frozen baseline before adding targeted improvement samples or
retraining the LoRA adapter again.

## Frozen Benchmark

- Prompt file: `baselines/unseen_50_prompts_frozen_2026-06-09.json`
- Prompt count: 50
- Prompt file SHA-256:
  `8f24921ecbf116f46d109342f42374922d2ee1459807bd7170870913bc7e1e69`

## Model / Data Snapshot

- Base model: `bigcode/starcoder2-3b`
- Adapter path: `starcoder2-python-ft-lora/adapter_model.safetensors`
- Adapter SHA-256:
  `72545665868b11ba5ed271e04506b733b9d1583d49f68d888838346a13c6d41d`
- Training file: `python_260.jsonl`
- Training records at baseline time: 518

## Baseline Result

```text
Total Prompts: 50
Syntax Passed: 48
Functional Tests Run: 48
Functional Passed: 40
Hardcoded Solutions: 0
Logic Failures: 7
Runtime Failures: 1
Repair Attempts: 8
Repair Syntax Passed: 3
Repair Functional Passed: 0
```

Calculated final metrics:

```text
Final passed after repair: 40/50
Overall final pass rate: 80.0%
Tested final pass rate: 40/48 = 83.3%
Syntax accuracy: 48/50 = 96.0%
Repair success: 0/8 = 0.0%
```

## Rerun Command

```bash
source .venv/bin/activate
python test_infer.py baselines/unseen_50_prompts_frozen_2026-06-09.json
```

## Comparison Rule

After targeted retraining, rerun the exact same frozen prompt file and compare
against:

```text
Baseline overall final pass rate: 80.0%
Baseline tested final pass rate: 83.3%
```

Do not edit the frozen prompt file. Any improvement should come from model,
training data, or repair-prompt changes.
