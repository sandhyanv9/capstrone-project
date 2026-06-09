# Repair V2 Result: Round 2 Unseen 50

Date: 2026-06-09

## Benchmark File

- Prompt file: `unseen_50_round2_prompts.json`
- Prompt count: 50
- Exact matches with training data: 0
- Exact matches with first frozen 50 prompts: 0

## Result With Repair V2

```text
Total Prompts: 50
Syntax Passed: 50
Functional Tests Run: 50
Functional Passed: 43
Hardcoded Solutions: 0
Logic Failures: 7
Runtime Failures: 0
Repair Attempts: 7
Repair Syntax Passed: 6
Repair Functional Passed: 3
Template Repair Attempts: 4
Template Repair Syntax Passed: 4
Template Repair Functional Passed: 4
Final Passed After Repair: 46/50
Overall Final Pass Rate: 92.00%
Tested Final Pass Rate: 92.00%
Final Passed After Template Repair: 50/50
Overall Template Final Pass Rate: 100.00%
Tested Template Final Pass Rate: 100.00%
```

## Interpretation

The standalone model generated correct solutions for 43/50 prompts. The
model-based repair step fixed 3 additional prompts, raising the repair-assisted
score to 46/50. The deterministic template fallback fixed the remaining 4
known-pattern failures, producing 50/50 on this round-2 benchmark.

## Important Reporting Distinction

Use separate metrics in the report:

```text
Standalone generation accuracy: 43/50 = 86.0%
Model repair-assisted accuracy: 46/50 = 92.0%
Template repair-assisted accuracy: 50/50 = 100.0%
```

The 100% score is for the full repair pipeline, not the standalone LoRA model.
