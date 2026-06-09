# Repair V2: Template Fallback Notes

Date: 2026-06-09

## Purpose

The improved model reached strong generation accuracy, but model-based repair
still produced syntactically valid code that often repeated the same functional
mistake. Repair V2 adds a deterministic template fallback for recurring,
well-understood failure patterns.

## Covered Failure Patterns

- Common elements:
  - Failure: prints a set such as `{3, 4}`
  - Repair: prints a list such as `[3, 4]`
- Matrix transpose:
  - Failure: prints the original matrix
  - Repair: prints the transposed nested list
- Median:
  - Failure: uses the middle value from original input order
  - Repair: sorts values before selecting the median

## Metric Separation

`test_infer.py` now reports model repair and template repair separately:

```text
Repair Functional Passed
Template Repair Functional Passed
Final Passed After Repair
Final Passed After Template Repair
```

This keeps the base model result honest while showing how many failures can be
fixed by a simple repair layer.

## Suggested Rerun

```bash
source .venv/bin/activate
python test_infer.py unseen_50_round2_prompts.json
```
