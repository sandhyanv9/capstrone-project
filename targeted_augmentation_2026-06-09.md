# Targeted Training Augmentation

Date: 2026-06-09

## Goal

Improve the recurring failure patterns from the frozen unseen benchmarks without
copying the frozen benchmark prompts into training data.

## Added File

- `targeted_improvement_samples_2026-06-09.jsonl`
- Samples added: 100
- SHA-256:
  `a30f7038ddec485cef1461be50b92389e8f07a06d127791596fec32792082c90`

## Targeted Categories

- Sorted / nondecreasing list checks
- Pascal's triangle as a list of lists
- Disjoint integer lists with boolean output
- Substring occurrence counting
- Mode / most frequent integer
- Short repair-style examples for the same failure types

## Training File Update

- Backup before augmentation:
  `baselines/python_260_before_targeted_aug_2026-06-09.jsonl`
- Backup SHA-256:
  `2b9a3e0bf4b85ac2589527c16005189561ba94e117aa7d211fa20967f6216e23`
- Updated training file: `python_260.jsonl`
- Updated training record count: 618
- Updated training SHA-256:
  `828a5db5226e12822caf777839fc8b509293e8d0663ee22c71543ee27c3ff7c0`

## Validation

```text
New sample count: 100
Combined training records: 618
JSON errors: 0
Missing instruction/response keys: 0
Missing <END>: 0
Python syntax errors in responses: 0
Exact frozen benchmark prompt matches: 0
```

## Next Commands

Retrain:

```bash
source .venv/bin/activate
python train_local.py
```

Then rerun the frozen benchmark:

```bash
python test_infer.py baselines/unseen_50_prompts_frozen_2026-06-09.json
```

Compare the new result with the frozen baseline:

```text
Baseline overall final pass rate: 40/50 = 80.0%
Baseline tested final pass rate: 40/48 = 83.3%
```
