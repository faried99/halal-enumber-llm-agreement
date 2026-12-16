# E-number halal labelling: agreement of LLM labels with two references

Analysis code, label files and processed results for the paper
*Can LLMs Classify the Halal Status of Food Additives When References Disagree?* (Faried Effendy, Universitas Airlangga).

The study asks Gemini and Claude to label 672 food-additive E-numbers as halal, mushbooh or haram without being shown a reference, then measures agreement with two references that disagree with each other: a public vendor table and the MUIS Food Additive Listing (2016). It reports agreement (accuracy, Cohen's kappa, paired bootstrap, McNemar) and splits the errors by the zone where the two references agree (191 additives) or differ (66 additives). The table is a vendor tool, not a fatwa; no halal-expert validation was done.

## Contents
- `code/` analysis scripts, in the order they were written (`label_claude_sonnet.py` is the labelling script for the Sonnet runs, with its prompt wordings; it needs an `ANTHROPIC_API_KEY` in the environment and is not needed to reproduce the analysis; `analyze_v2.py`, `analysis_extra_v3.py`, `analysis_v4.py`, `analysis_v5.py`, `analysis_v6.py`, `zones_v9.py`). The label strings of the label sets are embedded in the scripts; the same strings are in `data/`.
- `data/` model label files (`labels_gemini_v2/set1-3.txt`, `labels_claude_haiku_5_5.txt`, `labels_claude_sonnet_5_5.txt`, `labels_rerun_*.txt`; format `E-code:L|M|R` = halal / mushbooh / haram) and `muis_parsed.csv` (MUIS code, flag 1 = marked doubtful in our extraction).
- `results/` printed outputs and JSON of each analysis step (`sonnet_halal_results.txt` = usage and results of the Claude Sonnet runs).

## Raw data (fetched, not redistributed)
- Vendor table: Hugging Face `halallens-no/e-number-halal-status`, revision `a8b7f36b87cb098063880e06c382fdd2afc352f5`, licence CC BY 4.0. The scripts download it from that revision.
- MUIS Food Additive Listing (2016): obtain it from the MUIS (Islamic Religious Council of Singapore) website. Only the parsed code/flag table derived from it is included; the original document is not copied here and remains under MUIS's own terms.

## Run
Python 3.10+, `numpy`, `scipy`. Scripts need internet access to fetch the vendor table. The `*_mentah.txt` files in `results/` are the outputs of the original runs; compare your output with them.

```
python code/analyze_v2.py data/labels_gemini_v2
python code/analysis_v6.py
```

The model outputs (labels) were produced by calling Gemini and Claude; those API calls are not part of this repository, and rerunning them can give different labels.

## Licence
Code: MIT (see `LICENSE`). Label files and processed results: CC BY 4.0. The two reference sources keep their own licences (above).
