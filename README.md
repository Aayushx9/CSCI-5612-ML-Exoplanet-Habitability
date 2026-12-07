# Exoplanet Discovery & Habitability

Final project for **CSCI 5612 — Machine Learning** at the University of Colorado Boulder. The project gathers, cleans, explores, and models public exoplanet catalog data, then communicates what the available evidence can and cannot say about potential habitability.

**Research question:** Which of the thousands of confirmed exoplanets look most like they could support life, and what measurable properties set those planets apart from the rest?

- **Published website:** <https://aayushx9.github.io/CSCI-5612-ML-Exoplanet-Habitability/>
- **GitHub repository:** <https://github.com/Aayushx9/CSCI-5612-ML-Exoplanet-Habitability>

## Scientific scope

The local NASA `pscomppars` snapshot contains 6,366 confirmed planets. The PHL Habitable Worlds Catalog assesses 5,565 name-matched planets, of which 70 are in its conservative or optimistic samples. The PHL field is a catalog screening label based on orbit-and-size criteria; it does not mean a planet is known to have liquid water or life. Likewise, “not listed” means only that the planet is not included under the catalog’s candidate criteria; it does not certify that the world is uninhabitable.

### Exploratory population analysis

The EDA, clustering, and regression sections describe measured planetary and stellar properties: their distributions, relationships, and broad groupings. Those analyses use physical columns such as orbit, radius, mass, temperature, and stellar measurements to explore the catalog population. Their trends are descriptive; they do not constitute the final classifier or prove that a world is habitable.

### Leakage-controlled classification experiment

The final six-model experiment asks whether less-direct catalog context can predict PHL’s existing yes/no screening label. It uses `discoverymethod`, `disc_year`, `sy_dist` (distance from Earth), `S_METALLICITY`, and `S_AGE`. These describe discovery circumstances and host-star context; they are not the PHL orbit-and-size criteria. The result tests recoverability of a catalog judgment, not whether an unknown planet is physically habitable or supports life.

The following columns are deliberately excluded as predictors because they define or closely proxy the PHL label: `P_HABITABLE`; `P_HABZONE_OPT` and `P_HABZONE_CON`; `P_ESI`, `P_TYPE`, and `P_TYPE_TEMP`; planet orbital period, radius, mass, and equilibrium temperature (`pl_orbper`, `pl_rade`, `pl_bmasse`, `pl_eqt`); stellar temperature, radius, and mass (`st_teff`, `st_rad`, `st_mass`); and derived columns `size_class`, `temp_zone`, and `is_borderline_massive`. Planet name is an identifier. Host name is used only to group systems so planets around one star stay in one partition. The six-model scores therefore differ in design from earlier course experiments that used the excluded physical columns and are not directly comparable.

The six final classifiers share one target definition, preprocessing protocol, train/validation/test observations, and held-out test set. Pairwise host-system overlap between partitions is zero. Only 15 PHL-listed planets appear in the final test partition, so small metric differences are uncertain. The best F1 point estimate is from the decision tree (0.0976), versus 0.0909 for XGBoost, a 0.67 percentage-point margin that is not practically persuasive; the results do not establish a clear winner.

Earlier Naive Bayes, decision-tree, logistic-regression, and AdaBoost pages retain their original course experiments. Those classifier runs used 5,047 complete cases, eight physical predictors, and a random planet-wise 70/30 split (1,515 test planets, 20 PHL-listed). The final experiment uses five less-direct predictors, median imputation, host-system grouping, and a 1,132-planet test set with 15 listed planets. Their scores are not directly comparable; the final XGBoost comparison explains the design difference and why the earlier physical inputs overlap the PHL screening criteria.

## Project structure

```text
index.html                   Introduction and ten-question Q&A
data_gathering.html          NASA and PHL source descriptions
cleaning_prep.html           Cleaning and joined catalog fields
eda.html                     Population charts and descriptive analysis
clustering.html, pca.html    Unsupervised analyses
naivebayes.html              Naive Bayes
dectrees.html                Decision trees
regression.html              Mass and label regression analyses
adaboost.html                Part 4 analysis and comparison caveat
gradientboosting.html        Gradient Boosting overview, data, code, results
xgboost.html                 XGBoost, six-model comparison, and results
conclusions.html             Plain-language project conclusions
about_references.html        References, credits, and project links
build.py                     Shared static-page builder and navigation
module5_content.py           Builder-backed Module 5 and Q&A page content
style.css                    Shared responsive styling
favicon.ico                  Browser fallback icon
data/                        NASA and PHL CSV snapshots and model outputs
scripts/                     Data collection, analyses, and reproducible models
assets/                       Existing figures, the SVG favicon, and generated assets/m5 figures
requirements.txt             Python dependencies
```

## Data sources and date context

- **NASA Exoplanet Archive:** the local snapshot was queried from the public TAP service, `pscomppars` table. NASA reports one composite row per confirmed planet and notes that some composite values can combine different sources. The current Archive statistics page was accessed December 4, 2026; it then listed 6,476 confirmed planets, 2,787 attributed to Kepler, and 1,028 to TESS.
- **Planetary Habitability Laboratory (PHL):** the project includes the Habitable Worlds Catalog CSV downloaded from [phl.upr.edu/hwc/data](https://phl.upr.edu/hwc/data). Its `P_HABITABLE` values are used to define the conservative/optimistic binary label. PHL describes the candidate screen as orbit-and-size criteria.

See [`data/README.md`](data/README.md) for the files, attribution, and licensing. NASA data are freely available with acknowledgment. PHL content is licensed under [CC BY-NC-SA 3.0](https://phl.upr.edu/phl-website-content-license); derived files and result summaries that depend on PHL labels retain the applicable attribution, non-commercial, and share-alike conditions.

## Installation

Use Python 3.10 or newer. From the project root:

```powershell
py -m pip install -r requirements.txt
```

The Module 5 experiment was run with scikit-learn 1.5.2 and XGBoost 3.4.1. XGBoost early stopping is configured using the installed classifier API; `early_stopping_rounds` is passed to `XGBClassifier`, and the validation set is passed with `eval_set` to `fit`.

## Reproduce Module 5

From the project root, run:

```powershell
py scripts/module5_models.py
py build.py
```

The experiment reads the existing `data/exoplanets_raw.csv` and `data/hwc_full.csv` snapshots. It does not download or replace source data. It writes:

- `data/module5_results.json` — versions, target definition, split counts, validation tuning, confusion matrices, class-level metrics, and feature rankings.
- `data/module5_six_model_comparison.csv` — the six final test rows.
- `assets/m5/` — explanatory diagrams, validation curves, confusion matrices, tuning grids, and importance charts.

The validation partition selects hyperparameters and boosting stages; the test partition is scored once after selection. Numeric missing values are imputed using training-partition medians and receive missingness indicators. Discovery method is imputed with the training mode and one-hot encoded. Transformations are fit on training observations, and planets from one host remain in one partition.

To reproduce the earlier scripts, first install the same dependencies. Those scripts expect to run with `data/` as the current directory because they read filenames without a project-root prefix. For example, in PowerShell:

```powershell
Set-Location data
py ..\scripts\prep_train_test.py
py ..\scripts\naive_bayes.py
py ..\scripts\decision_trees.py
py ..\scripts\regression.py
py ..\scripts\adaboost.py
Set-Location ..
```

`clean_and_visualize.py` additionally uses `hwc_table_all.csv`; that project file is in `data/`. The retrieval script requires an internet connection and writes a refreshed NASA file to the current directory, so it should only be run when a new data snapshot is intentionally desired.

## Run the static website locally

Build the pages after generating Module 5 results, then serve the workspace root:

```powershell
py build.py
py -m http.server 8000
```

Open <http://localhost:8000/>. The builder creates the shared navigation and writes all site pages from `build.py` and `module5_content.py`; rerunning it regenerates the HTML files. It does not deploy or publish the website.


## References and acknowledgments

- NASA Exoplanet Archive. [Planetary Systems Composite Parameters documentation](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html) and [Exoplanet and Candidate Statistics](https://exoplanetarchive.ipac.caltech.edu/docs/counts_detail.html). This research has made use of the NASA Exoplanet Archive, operated by Caltech under contract with NASA’s Exoplanet Exploration Program.
- Planetary Habitability Laboratory @ UPR Arecibo. [Habitable Worlds Catalog](https://phl.upr.edu/hwc), [catalog description](https://phl.upr.edu/hwc/about), and [license](https://phl.upr.edu/phl-website-content-license).
- Scikit-learn: [GradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html), preprocessing, model selection, and metrics documentation.
- XGBoost: [Python classifier API](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBClassifier) and [early stopping](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html#early-stopping).

Project visuals and analysis are credited to their source data and scripts. The published site and GitHub repository are linked above.
