# Improved Result: Targeted Augmentation Run

Date: 2026-06-09

## Frozen Benchmark Used

- Prompt file: `baselines/unseen_50_prompts_frozen_2026-06-09.json`
- Prompt count: 50
- Prompt file SHA-256:
  `8f24921ecbf116f46d109342f42374922d2ee1459807bd7170870913bc7e1e69`

## Training Data

- Training file: `python_260.jsonl`
- Training records: 618
- Training SHA-256:
  `828a5db5226e12822caf777839fc8b509293e8d0663ee22c71543ee27c3ff7c0`
- Targeted augmentation file:
  `targeted_improvement_samples_2026-06-09.jsonl`
- Targeted samples added: 100

## Improved Adapter Snapshot

- Current adapter path: `starcoder2-python-ft-lora/adapter_model.safetensors`
- Snapshot folder:
  `baselines/starcoder2_lora_targeted_90pct_2026-06-09/`
- Adapter SHA-256:
  `803f9203381fa035a546c99fa054b49f108a36022914aadd1c06a10a822a0747`

## Result After Targeted Retraining

```text
Total Prompts: 50
Syntax Passed: 50
Functional Tests Run: 50
Functional Passed: 45
Hardcoded Solutions: 0
Logic Failures: 4
Runtime Failures: 1
Repair Attempts: 5
Repair Syntax Passed: 5
Repair Functional Passed: 0
Final Passed After Repair: 45/50
Overall Final Pass Rate: 90.00%
Tested Final Pass Rate: 90.00%
```

## Before vs After

```text
Baseline final pass rate: 40/50 = 80.0%
Improved final pass rate: 45/50 = 90.0%
Absolute improvement: +5 prompts, +10.0 percentage points
```

```text
Baseline syntax accuracy: 48/50 = 96.0%
Improved syntax accuracy: 50/50 = 100.0%
```

## Remaining Failure Patterns

- Common-elements tasks: model printed a set such as `{3, 4}` instead of a
  list such as `[3, 4]`.
- Matrix transpose wording variant: runtime failure on "convert rows of a
  matrix into columns".
- Repair generation produced syntactically valid code but did not improve
  functional correctness.

## Report Sentence

After targeted data augmentation, unseen benchmark functional accuracy improved
from 80.0% to 90.0%, and syntax validity improved from 96.0% to 100.0%.
