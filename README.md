# reddit-sociology-notebooks

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-f37626.svg)](notebooks/)
[![Data](https://img.shields.io/badge/Data-Aggregate%20Only-2e7d5b.svg)](data/trpdata-summary.json)
[![Release](https://img.shields.io/badge/release-v1.0.0-black.svg)](https://github.com/lorem111/reddit-sociology-notebooks/releases/tag/v1.0.0)

**Publication-grade, fully reproducible computational social science notebooks analyzing the `r/TheRedPill` discourse taxonomy (2013–2026) — including upvote-weighting sensitivity tests, Jensen's inequality diagnostics, and pre/post-2018 Reddit quarantine structural-break analysis.**

> **Interactive Corpus & Theme Explorer:**
> - **Main Explorer:** **[trpdata.com](https://trpdata.com)**
> - **Side-by-Side Theme Comparison:** **[trpdata.com/compare](https://trpdata.com/compare)**
> - **Dataset & Methodology:** **[trpdata.com/dataset](https://trpdata.com/dataset)**

> **Ethical & Privacy Scope:** `data/trpdata-summary.json` contains **strictly aggregate counts** (theme IDs, definitions, post/item totals, upvote sums, log₁₀ weights, and annual counts). It contains **zero raw post text and zero usernames**. Everything reflects what posters asserted (*beliefs*) or advised (*methods*) inside `r/TheRedPill` posts with 100+ upvotes; upvotes measure agreement inside that community only.

---

## Headline Empirical Findings

| Analysis | Metric | Result | Interpretation |
| --- | --- | --- | --- |
| **Corpus Scale** | Posts / Items / Taxonomy | `10,266` posts · `70,465` items · `89` themes (`45` belief, `44` method) · `322` leaves | Broad, balanced dual-taxonomy across 18 categories |
| **Concentration** | Gini (themes vs. leaves) | `0.3175` (themes) · `0.5328` (leaves) | Top 10 themes account for only **23.26%** of assignments |
| **Weighting Sensitivity** | Spearman `ρ` (posts vs. `log₁₀` weight) | **`0.99979`** (`Kendall τ = 0.99476`) | Max rank shift is **±2 positions** across 89 themes |
| **Upvote Skew** | Mean Jensen gap `log₁₀(E[s]) − E[log₁₀(s)]` | **`0.1001`** log₁₀ units | Consistent mild right-skew; raw `score_sum` still agrees at `ρ = 0.99539` |
| **Quarantine Cliff** | Belief share (2013–17 vs. 2019–26) | **`49.31% → 46.53%`** (`−2.78 pp`) | Statistically significant (`z = −4.55`, `p = 5.33e-6`): methods stayed more resilient |
| **Theme Shifts (FDR)** | BH-FDR `q < 0.05` themes | **`27 / 89`** (excl. 2018) · **`22 / 89`** (incl. 2018) | Boundary stability Spearman **`ρ = 0.99578`** |

---

## Generated Figures

### 1. Taxonomy Prevalence & Category Breakdown
![TRPData Taxonomy Prevalence](figures/01_taxonomy_prevalence.png)

### 2. Annual Corpus Volume & the 2018 Quarantine Cliff
![Corpus Timeline and 2018 Quarantine](figures/02_corpus_timeline_quarantine.png)

### 3. Weighting Sensitivity & Jensen's Inequality
![Weighting Sensitivity](figures/03_weighting_sensitivity.png)

### 4. Largest Post-Quarantine Share Shifts (BH-FDR `q < 0.05`)
![Quarantine Shift Analysis](figures/04_quarantine_shift_analysis.png)

---

## Repository Structure

```text
reddit-sociology-notebooks/
├── data/
│   └── trpdata-summary.json              # Aggregate-only corpus JSON (0 raw posts, 0 usernames)
├── notebooks/
│   ├── 01_taxonomy_prevalence.ipynb      # Executed notebook: integrity, prevalence, Gini/entropy
│   └── 02_sensitivity_analysis.ipynb     # Executed notebook: log10 weighting & 2018 quarantine split
├── scripts/
│   └── reproduce_all.py                  # One-command script generating all CSVs, JSON & PNG figures
├── figures/                              # 4 publication-grade 220-DPI PNG figures
├── outputs/
│   ├── summary_metrics.json              # Machine-readable headline statistics
│   ├── taxonomy_prevalence.csv           # All 89 themes with shares, items/post, avg score
│   ├── sensitivity_weighting.csv         # Unweighted vs log10 vs raw score rank comparisons
│   └── sensitivity_quarantine.csv        # Pre/post-2018 z-tests, BH-FDR q-values, log2 FC
├── CITATION.cff                          # Standard citation metadata
├── requirements.txt
└── LICENSE
```

---

## Reproduce Everything in One Command

```bash
git clone https://github.com/lorem111/reddit-sociology-notebooks.git
cd reddit-sociology-notebooks
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Regenerate all 4 PNG figures and CSV/JSON summary outputs
python scripts/reproduce_all.py

# Or explore the executed notebooks interactively
jupyter lab notebooks/
```

---

## Key Post-Quarantine Shifts (`2019–2026` vs. `2013–2017`)

**Largest Relative Gains (more resilient post-quarantine):**
- `B26` — Action and exposure beat analysis (**`+1.29 pp`**, `q < 1e-12`)
- `M17` — Approach in person and absorb rejection (**`+0.95 pp`**, `q = 2.38e-8`)
- `B25` — Discipline and reward conditioning (**`+0.82 pp`**, `q = 1.08e-6`)
- `M11` — Put mission and hobbies first (**`+0.80 pp`**, `q = 4.33e-5`)
- `B20` — Neediness and scarcity create dependency (**`+0.75 pp`**, `q = 8.45e-6`)

**Largest Relative Declines (sharper drop post-quarantine):**
- `B34` — Society misleads and discards men (**`−1.07 pp`**, `q = 2.32e-6`)
- `B35` — Feminism is harmful (**`−1.01 pp`**, `q = 5.78e-12`)
- `M35` — Stay calm and non-reactive (**`−0.83 pp`**, `q = 1.57e-4`)
- `B15` — Emotion-driven and self-justifying (**`−0.81 pp`**, `q = 9.65e-6`)
- `B32` — Legal and institutional bias against men (**`−0.79 pp`**, `q = 2.12e-6`)

Compare any of these themes across time directly at **[trpdata.com/compare](https://trpdata.com/compare)**.

---

## Citation

Use GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) or cite:

```bibtex
@software{trpdata_sociology_notebooks_2026,
  title   = {reddit-sociology-notebooks: Reproducible Sensitivity and Taxonomy Analysis of r/TheRedPill (2013--2026)},
  author  = {{TRPData Research}},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/lorem111/reddit-sociology-notebooks},
  note    = {Companion interactive corpus: https://trpdata.com}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).
