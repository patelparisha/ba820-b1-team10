# Beyond the Timeline: Structural Patterns in Hollywood Romantic Age Gaps

Are on-screen romantic age gaps random creative choices, or **structural patterns** that persist across eras, directors and how films "package" their couples? We used unsupervised machine learning on the Hollywood Age Gap dataset (**1,155 romantic pairings across 830 films since 1935**) to find out.

**Course:** BA820 Unsupervised and Unstructured Machine Learning, Boston University (Spring 2026)
**Team project** (Section B1, Team 10): Bhavya Bhavishi, Inchara Ashok, Parisha Patel, Shanmathi Sivakumar.
**My part, the director "ecosystem" analysis (Stage 4):** I built the director-level dataset from couple-level rows, engineered director age-gap profiles and collaboration signals (directionality, parity, recurrence and concentration), ran KMeans director segmentation with PCA visuals, tested cluster stability (seeds, specifications, Ward hierarchical cross-check, temporal split) and packaged the director outputs for the team's integrated pipeline.

![Director clusters in PCA space](figures/director_clusters_pca.png)

## Problem and stakeholders
Studios, casting directors, creative executives and DEI teams need to know whether age-gap disparities are one-off casting decisions or repeatable patterns they can monitor and be accountable for.

## Data
[Hollywood Age Gap](https://hollywoodagegap.com/) via [TidyTuesday 2023-02-14](https://github.com/rfordatascience/tidytuesday/tree/main/data/2023/2023-02-14): one row per romantic couple, with film, release year, director, actors, character genders, birthdates and age difference. A secondary *Fair Use* dataset was explored in EDA. Both are in [`Dataset/`](Dataset/).

```r
age_gaps <- readr::read_csv("https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2023/2023-02-14/age_gaps.csv")
```

## Method (five stages)
1. **Couple type and directionality:** age-gap distributions by couple type.
2. **Eras / regimes:** clustering decades into structural regimes instead of assuming a smooth trend.
3. **Within-film packaging:** `headline_share` and HHI per multi-couple film, clustered with KMeans (k = 3).
4. **Director ecosystems** (my stage): director-level features, KMeans + PCA, silhouette/elbow diagnostics, Ward hierarchical cross-check, seed and temporal robustness.
5. **Star-power check:** do headline gaps simply follow "the star gets a younger partner"? Spearman correlations and 95% confidence intervals across three star-proxy definitions.

## Findings
- **Directionality is the main inequality:** when the man is older the median gap is about 10 years, compared with about 3 years when the woman is older.
- **Eras, not a smooth decline:** age-gap patterns fall into three structural regimes. Recent decades split into a low-gap "norm" and a persistent high-gap cluster.
- **Packaging types:** multi-couple films cluster into *headline-packaged*, *ensemble high-gap* and *low-gap typical*.
- **Director ecosystems:** directors form distinct types, not a smooth spectrum. One cluster combines high typical gaps with concentrated, repeated collaborations, which supports auditing at the ecosystem level, not film by film.
- **Not star-driven:** star-proxy correlations with headline dominance are near zero and every 95% CI includes 0, so the patterns look like structural casting norms.
- **For a studio:** track four risk flags (couple, era, film packaging, director ecosystem) in a simple monitoring dashboard. Findings are descriptive, not causal. Same-gender couples are too few to over-claim.

![Movie packaging clusters in PCA space](figures/movie_clusters_pca.png)

## Repository
```
notebooks/BA820_Team10_integrated_final.ipynb       final integrated team pipeline (all five stages)
report/BA820_B1_Team10_final_presentation.pdf       final presentation
Milestones/<member>/                                individual milestone notebooks and reports (M2, M4)
Milestones/Parisha Patel/M4/M4_Parisha_director_KMeans_PCA.ipynb   my director-ecosystem analysis
EDA/                                                exploratory analysis of both datasets
Dataset/                                            Hollywood Age Gap + Fair Use data
figures/                                            charts exported from the notebooks
```

## Tools
Python, pandas, NumPy, scikit-learn (KMeans, PCA, silhouette), SciPy (Ward hierarchical clustering), Yellowbrick, Matplotlib, Plotly, Google Colab.

## How to run
The notebooks load the data straight from GitHub. Open them in Colab or Jupyter and run all cells:
```bash
pip install pandas numpy scikit-learn scipy matplotlib plotly yellowbrick
jupyter notebook notebooks/BA820_Team10_integrated_final.ipynb
```

## Generative AI use (course documentation)
The team used ChatGPT to support idea generation, drafting and clarifying technical questions. All suggestions were critically evaluated and adapted, and the final analysis and interpretation are the team's own.

---
Part of [Parisha Patel's portfolio](https://patelparisha.github.io) · [GitHub](https://github.com/patelparisha)
