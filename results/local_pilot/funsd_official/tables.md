# Result tables

## Model x condition (mean ANLS, 95% cluster bootstrap CI)

| Model | Condition | n | Documents | Mean ANLS | 95% CI |
| :--- | :--- | ---: | ---: | ---: | :--- |
| ollama:llava-phi3/Q4_K_M | C0_clean_end2end | 12 | 12 | 0.0 | [0.0, 0.0] |
| ollama:llava-phi3/Q4_K_M | C_delta_degraded_end2end | 12 | 12 | 0.0 | [0.0, 0.0] |
| ollama:llava-phi3/Q4_K_M | C1_self_ocr_then_reason | 12 | 12 | 0.0 | [0.0, 0.0] |
| ollama:llava-phi3/Q4_K_M | C2_oracle_layout_crop | 12 | 12 | 0.2108 | [0.0, 0.4254] |
| ollama:llava-phi3/Q4_K_M | C2b_placebo_crop | 12 | 12 | 0.0 | [0.0, 0.0] |
| ollama:llava-phi3/Q4_K_M | C3_oracle_text_injection | 12 | 12 | 0.5595 | [0.3089, 0.8333] |
| ollama:llava-phi3/Q4_K_M | C3b_shuffled_text | 12 | 12 | 0.1647 | [0.0, 0.4127] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C0_clean_end2end | 12 | 12 | 0.2946 | [0.0722, 0.5299] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C_delta_degraded_end2end | 12 | 12 | 0.0 | [0.0, 0.0] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C2_oracle_layout_crop | 12 | 12 | 0.3309 | [0.0821, 0.5809] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C3_oracle_text_injection | 12 | 12 | 0.3889 | [0.1389, 0.6667] |
| tesseract_fast+qwen2.5:1.5b/Q4_K_M | C3b_shuffled_text | 12 | 12 | 0.0821 | [0.0, 0.2464] |

## Paired model comparisons

| Comparison | n | Mean diff | 95% CI | p (permutation) | p (Holm) |
| :--- | ---: | ---: | :--- | ---: | ---: |
| ollama:llava-phi3/Q4_K_M vs tesseract_fast+qwen2.5:1.5b/Q4_K_M / C0_clean_end2end | 12 | -0.2946 | [-0.5299, -0.0722] | 0.121988 | 0.60994 |
| ollama:llava-phi3/Q4_K_M vs tesseract_fast+qwen2.5:1.5b/Q4_K_M / C2_oracle_layout_crop | 12 | -0.1201 | [-0.2986, -0.012] | 0.125487 | 0.60994 |
| ollama:llava-phi3/Q4_K_M vs tesseract_fast+qwen2.5:1.5b/Q4_K_M / C3_oracle_text_injection | 12 | 0.1706 | [0.0, 0.4167] | 0.251775 | 0.755325 |
| ollama:llava-phi3/Q4_K_M vs tesseract_fast+qwen2.5:1.5b/Q4_K_M / C3b_shuffled_text | 12 | 0.0826 | [-0.165, 0.3333] | 0.753725 | 1.0 |
| ollama:llava-phi3/Q4_K_M vs tesseract_fast+qwen2.5:1.5b/Q4_K_M / C_delta_degraded_end2end | 12 | 0.0 | [0.0, 0.0] | 1.0 | 1.0 |
