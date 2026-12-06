# Candidate amendment for the multilingual DocQA study

The pinned IndicVisionBench OCR split has fewer than 100 unique pages in each available language. The proposed allocation uses 50 question-bearing pages in each of ten languages. The original target of 500 Indic items is preserved. Language-specific analyses have smaller groups, so the updated plan needs power estimates at 50 pages per language before the protocol is finalized.

- Use one generated question per Indic page. Select eligible pages by the seed-42 hash order. Exclude all 50 calibration pages.
- Use 100 English field questions from the original FUNSD test archive. Keep official links and pixel boxes, and group inference by page for confidence intervals.
- Calibrate severity against the increase in CER over each page's clean baseline. Absolute target CER floors below the clean error are unreachable on this sample. Select and freeze a grid only after checking empirical ordering and coverage.
- Keep the original confirmatory endpoints and report support for every condition. Record any endpoint or dataset amendment with a date and rationale before inference on the candidate Indic questions.
- Set aside the official-link 12-question pilot when evaluating tuning decisions. Report any overlap in the final test protocol.

## Human review

After the confirmatory runs, draw 100 cases stratified by script and model using a recorded seed. Queue each source image, question and anonymized answer for two fluent reviewers working independently. Record whether the question is answerable from the page, whether it has a single clear answer, whether the response is correct, wrong or an abstention, the source region and a short rationale. Preserve both raw judgments, resolve disagreements with the reviewers, and report raw agreement alongside Cohen's kappa. Keep the model name and the automated label hidden during initial review.

[Candidate Indic manifest](../manifests/indic_candidate_500.json) · [FUNSD candidate](../manifests/funsd_official_100.json) · [Laptop evidence](../results/local_pilot/followup_validation.md)
