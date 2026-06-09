# Python Code Generation with StarCoder2 + LoRA

## Project Overview

This project fine-tunes `bigcode/starcoder2-3b` using LoRA to generate complete Python programs from natural language prompts. The system also includes validation and repair agents that check generated code for syntax, run functional tests, detect hardcoded solutions, and repair known failure patterns.

## Agents Built

- **Code Generation Agent**: generates Python code from a prompt.
- **Syntax Validation Agent**: checks whether generated code is valid Python.
- **Functional Test Agent**: runs generated code against input/output test cases.
- **Hardcoded Detection Agent**: flags solutions that ignore stdin or use fixed sample values.
- **Model Repair Agent**: asks the model to repair failed code using failed test details.
- **Template Repair Agent**: fixes repeated known issues such as set-vs-list output, matrix transpose mistakes, and median wording confusion.

## Key Results

After targeted data augmentation and retraining:

```text
Baseline unseen 50 prompts: 40/50 = 80.0%
Improved unseen 50 prompts: 45/50 = 90.0%
Second unseen 50 prompts: 43/50 = 86.0%
Average across 100 unseen prompts: 88/100 = 88.0%
Syntax validity after improvement: 100.0%
Hardcoded solutions: 0
```

Repair pipeline on the second unseen 50-prompt benchmark:

```text
Standalone generation: 43/50 = 86.0%
Model repair-assisted: 46/50 = 92.0%
Template repair-assisted: 50/50 = 100.0%
```

Important: the 100% score is for the full repair pipeline, not the standalone LoRA model.

## Repository Structure

```text
.
├── train_local.py                         # LoRA training script
├── test_infer.py                          # Inference, validation, and repair pipeline
├── python_260.jsonl                       # Main training data
├── python_valid_30.jsonl                  # Validation data
├── targeted_improvement_samples_2026-06-09.jsonl
├── unseen_50_prompts.json                 # First unseen benchmark
├── unseen_50_round2_prompts.json          # Second unseen benchmark
├── baselines/                             # Saved benchmark notes and snapshots
└── starcoder2-python-ft-lora/             # Fine-tuned LoRA adapter
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install torch transformers datasets peft trl accelerate safetensors
```

The first model run may download the base model from Hugging Face:

```text
bigcode/starcoder2-3b
```

## Important Adapter Note

To run evaluation without retraining, teammates need the folder:

```text
starcoder2-python-ft-lora/
```

At minimum, this folder should include:

```text
adapter_model.safetensors
adapter_config.json
tokenizer.json
tokenizer_config.json
```

Without this adapter folder, teammates can still inspect the code and retrain, but they cannot run the already fine-tuned model evaluation.

## Run Evaluation

Activate the environment:

```bash
source .venv/bin/activate
```

Run the first frozen benchmark:

```bash
python test_infer.py baselines/unseen_50_prompts_frozen_2026-06-09.json
```

Run the second unseen benchmark:

```bash
python test_infer.py unseen_50_round2_prompts.json
```

The summary will report:

```text
Syntax Passed
Functional Passed
Hardcoded Solutions
Repair Functional Passed
Template Repair Functional Passed
Final Passed After Repair
Final Passed After Template Repair
```

## Retrain the Model

Run:

```bash
source .venv/bin/activate
python train_local.py
```

The training script uses:

```text
Train file: python_260.jsonl
Validation file: python_valid_30.jsonl
Output adapter: starcoder2-python-ft-lora/
```

## Baseline and Result Notes

The `baselines/` folder contains the documented results:

```text
baseline_unseen_50_2026-06-09.md
improved_unseen_50_2026-06-09.md
round2_unseen_50_2026-06-09.md
repair_v2_round2_result_2026-06-09.md
targeted_augmentation_2026-06-09.md
```

Use these files for the capstone report and final comparison tables.

## Known Limitations

- Some prompts still confuse output format, such as printing `{3, 4}` instead of `[3, 4]`.
- Matrix transpose wording can cause the model to print the original matrix instead of the transposed matrix.
- Model-based repair improved some cases, but deterministic template repair was needed for repeated known mistakes.
- Functional test pass rate is the primary correctness metric. BLEU, ROUGE, METEOR, or BERTScore can be used as secondary similarity metrics, but they do not guarantee program correctness.

## Suggested Report Summary

```text
After targeted data augmentation, unseen benchmark functional accuracy improved from 80.0% to 90.0%. Across two unseen 50-prompt benchmarks, the improved model averaged 88.0% functional accuracy with 100% syntax validity. A repair pipeline further improved the second benchmark from 86.0% to 92.0%, and a template repair fallback fixed known recurring issues.
```

