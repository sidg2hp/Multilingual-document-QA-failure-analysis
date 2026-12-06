# Result tables

## Model x condition (mean ANLS, 95% cluster bootstrap CI)

| Model | Condition | n | Documents | Mean ANLS | 95% CI |
| :--- | :--- | ---: | ---: | ---: | :--- |
| ollama:llava-phi3/Q4_K_M | C0_clean_end2end | 12 | 12 | 0.0833 | [0.0, 0.25] |
| ollama:llava-phi3/Q4_K_M | C_delta_degraded_end2end | 12 | 12 | 0.0 | [0.0, 0.0] |
| ollama:llava-phi3/Q4_K_M | C1_self_ocr_then_reason | 12 | 12 | 0.0 | [0.0, 0.0] |
| ollama:llava-phi3/Q4_K_M | C2_oracle_layout_crop | 12 | 12 | 0.2932 | [0.0722, 0.5396] |
| ollama:llava-phi3/Q4_K_M | C2b_placebo_crop | 12 | 12 | 0.0 | [0.0, 0.0] |
| ollama:llava-phi3/Q4_K_M | C3_oracle_text_injection | 12 | 12 | 0.0778 | [0.0, 0.2333] |
| ollama:llava-phi3/Q4_K_M | C3b_shuffled_text | 12 | 12 | 0.0579 | [0.0, 0.1737] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C0_clean_end2end | 12 | 12 | 0.0611 | [0.0, 0.1833] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C_delta_degraded_end2end | 12 | 12 | 0.0 | [0.0, 0.0] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C2_oracle_layout_crop | 12 | 12 | 0.0556 | [0.0, 0.1667] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C3_oracle_text_injection | 12 | 12 | 0.0 | [0.0, 0.0] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C3b_shuffled_text | 12 | 12 | 0.0556 | [0.0, 0.1667] |

## Paired model comparisons

| Comparison | n | Mean diff | 95% CI | p (permutation) | p (Holm) |
| :--- | ---: | ---: | :--- | ---: | ---: |
| ollama:llava-phi3/Q4_K_M vs tesseract_fast+qwen2.5:1.5b/Q4_K_M / C0_clean_end2end | 12 | 0.0222 | [-0.1833, 0.25] | 1.0 | 1.0 |
| ollama:llava-phi3/Q4_K_M vs tesseract_fast+qwen2.5:1.5b/Q4_K_M / C2_oracle_layout_crop | 12 | 0.2377 | [0.05, 0.4606] | 0.121588 | 0.60794 |
| ollama:llava-phi3/Q4_K_M vs tesseract_fast+qwen2.5:1.5b/Q4_K_M / C3_oracle_text_injection | 12 | 0.0778 | [0.0, 0.2333] | 1.0 | 1.0 |
| ollama:llava-phi3/Q4_K_M vs tesseract_fast+qwen2.5:1.5b/Q4_K_M / C3b_shuffled_text | 12 | 0.0024 | [-0.1667, 0.1737] | 1.0 | 1.0 |
| ollama:llava-phi3/Q4_K_M vs tesseract_fast+qwen2.5:1.5b/Q4_K_M / C_delta_degraded_end2end | 12 | 0.0 | [0.0, 0.0] | 1.0 | 1.0 |
