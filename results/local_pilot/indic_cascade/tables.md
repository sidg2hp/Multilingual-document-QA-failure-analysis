# Result tables

## Model x condition (mean ANLS, 95% cluster bootstrap CI)

| Model | Condition | n | Documents | Mean ANLS | 95% CI |
| :--- | :--- | ---: | ---: | ---: | :--- |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C0_clean_end2end | 30 | 30 | 0.0909 | [0.0, 0.2] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C_delta_degraded_end2end | 30 | 30 | 0.1242 | [0.0242, 0.2486] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C3_oracle_text_injection | 30 | 30 | 0.2333 | [0.1, 0.4] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C3b_shuffled_text | 30 | 30 | 0.2833 | [0.1333, 0.4417] |

## Paired model comparisons

| Comparison | n | Mean diff | 95% CI | p (permutation) | p (Holm) |
| :--- | ---: | ---: | :--- | ---: | ---: |
