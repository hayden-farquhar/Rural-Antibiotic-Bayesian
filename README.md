# Bayesian Rural Empirical Antibiotic Decision Tool

> ## WITHDRAWN
>
> This work was withdrawn by the author on 16 December 2026 and must not be used to guide
> treatment. The preprint it accompanied has been withdrawn; the withdrawal notice at
> [10.5281/zenodo.19674016](https://doi.org/10.5281/zenodo.19674016) sets out the reasons, which
> include a validation that could not fail, incorrect handling of documented allergy, defects in
> 18 of the 36 references, and two quantitative claims that their sources contradict.
>
> This repository is archived for the record only.

Code and data repository for:

**A Hierarchical Bayesian Decision Tool for Empirical Antibiotic Selection in Rural Australian Hospitals Using Regional Susceptibility Priors**

Hayden Farquhar MBBS MPHTM, Independent Researcher, Finley, NSW, Australia

Pre-registration: [OSF DOI: 10.17605/OSF.IO/GUCZN](https://doi.org/10.17605/OSF.IO/GUCZN)

Preprint: WITHDRAWN 16 December 2026. See the withdrawal notice at [10.5281/zenodo.19674016](https://doi.org/10.5281/zenodo.19674016).

## Overview

This repository contains the complete analysis code for a hierarchical Bayesian decision tool that combines regional antimicrobial susceptibility surveillance data (Pfizer ATLAS, AGAR) with sparse local hospital antibiograms to guide empirical antibiotic selection in rural Australian hospitals. The tool uses a Beta-Binomial conjugate model with a decision-theoretic utility layer incorporating *C. difficile* risk, spectrum pressure, cost, and patient allergies. Validation includes Monte Carlo simulation (10,000 scenarios), decision curve analysis, Brier score decomposition, and expected value of perfect information.

## Data Sources

| Source | URL | Access | Use |
|--------|-----|--------|-----|
| Pfizer ATLAS Interactive | https://atlas-surveillance.com | Open access; snapshot taken 19 April 2026. The site added an account requirement on 7 September 2026 | Regional susceptibility priors |
| AGAR GnSOP 2023 | [CDI 2025](https://pubmed.ncbi.nlm.nih.gov/39965605/) | Published report | Australian gram-negative susceptibility |
| AGAR ASSOP 2023 | [CDI 2024](https://pubmed.ncbi.nlm.nih.gov/39689908/) | Published report | Australian S. aureus susceptibility |
| Australian Therapeutic Guidelines | https://tg.org.au | Subscription. Cited only; the first-line comparator values have been removed from this repository under the publisher's conditions of use | Guideline comparator (not reproduced here) |

Raw ATLAS exports are included in `data/raw/atlas_interactive/` (Oceania region, 2018-2024). AGAR data are transcribed from published reports in `data/raw/agar_summaries/`.

## Requirements

- Python 3.10+ (tested on 3.12)
- Dependencies listed in `pyproject.toml`

```bash
# Install with uv (recommended)
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"

# Or with pip
pip install -e ".[dev]"

# For the Streamlit app
uv pip install -e ".[app]"
```

## Reproduction

Run scripts in the following order from the repository root:

```bash
# Step 1: Build regional priors from ATLAS + AGAR data
python -m src.ingest.build_all_priors \
  --atlas-dir data/raw/atlas_interactive \
  --agar-dir data/raw/agar_summaries \
  --output data/processed/regional_priors.yaml

# Step 2: Run primary simulation (10,000 scenarios)
python -m src.validation.simulation_calibration \
  --n 10000 --seed 42 \
  --output results/tables/simulation_calibration.csv

# Step 3: Run sensitivity analyses
python -m src.validation.sensitivity_analyses

# Step 4: Run statistical validation (DCA, Brier, EVPI)
python -m src.validation.statistical_validation

# Step 5: Generate figures
python -m src.validation.figures

# Step 6: Generate face-validity scenarios
python -m src.validation.face_validity_scenarios

# Step 7 (optional): Launch interactive tool
streamlit run app/streamlit_app.py
```

**Estimated total runtime:** ~30 minutes on a modern laptop (simulation steps are CPU-intensive).

## Script Descriptions

| Script | Description | Key outputs |
|--------|-------------|-------------|
| `src/ingest/extract_atlas.py` | Parse ATLAS Interactive Excel exports | Standardised susceptibility DataFrame |
| `src/ingest/parse_agar.py` | Parse transcribed AGAR surveillance CSVs | Australian susceptibility estimates |
| `src/ingest/parse_nsw_reports.py` | Parse NSW Health AMR report CSVs | NSW-specific estimates |
| `src/ingest/build_all_priors.py` | End-to-end pipeline: data sources to regional priors | `data/processed/regional_priors.yaml` |
| `src/priors/build_regional_priors.py` | Beta prior construction with drug-specific sigma | Prior parameters |
| `src/bayesian/hierarchical_model.py` | Beta-Binomial conjugate model, posterior inference, age decay, correlated updates | Posterior summaries |
| `src/decision/expected_utility.py` | Decision-theoretic regimen ranking with sigmoid utility and OR-based combination coverage | Ranked regimens |
| `src/decision/adjustments.py` | CLSI/EUCAST harmonisation, community-onset correction, co-resistance, severity weighting, Gram stain update | Adjusted parameters |
| `src/decision/utility_config.yaml` | Drug-level collateral parameters (C. difficile ORs from Slimings & Riley 2014) | Configuration |
| `src/decision/syndrome_regimens.yaml` | Syndrome-to-regimen mappings from eTG | Configuration |
| `src/validation/simulation_calibration.py` | Monte Carlo simulation (10,000 scenarios) | `results/tables/simulation_calibration.csv` |
| `src/validation/sensitivity_analyses.py` | ATLAS downweighting and utility weight set sensitivity | `results/tables/sensitivity_*.csv` |
| `src/validation/statistical_validation.py` | Decision curve analysis, Brier scores, effective prior sample size, EVPI | `results/figures/decision_curve_*.png`, `results/tables/evpi_*.csv` |
| `src/validation/figures.py` | Shrinkage plots and susceptibility overview | `results/figures/shrinkage_*.png` |
| `src/validation/face_validity_scenarios.py` | 20 curated clinical scenarios | `results/tables/face_validity_scenarios.csv` |
| `app/streamlit_app.py` | Interactive decision tool | Web application |

## Outputs

| File | Corresponds to |
|------|----------------|
| `results/figures/shrinkage_ecoli_ceftriaxone.png` | Figure 1 |
| `results/figures/susceptibility_overview.png` | Figure 2 |
| `results/figures/decision_curve_ecoli_ceftriaxone.png` | Figure 3 |
| `results/tables/simulation_calibration.csv` | Table 2, Table 3 |
| `results/tables/sensitivity_downweighting.csv` | Table 3 (downweighting sensitivity) |
| `results/tables/sensitivity_weight_sets.csv` | Supplementary Table S7 |
| `results/tables/face_validity_scenarios.csv` | Supplementary Table S11 |
| `results/tables/effective_prior_sample_size.csv` | Supplementary Table S10 |
| `results/tables/evpi_by_syndrome.csv` | Supplementary Table S9 |
| `data/processed/regional_priors.yaml` | Table 1, Supplementary Table S1 |

## Tests

```bash
pytest tests/ -v
```

46 tests covering the conjugate model, prior construction, drug-specific sigma scaling, data parsers, and ingestion pipeline.

## Citation

This work is withdrawn and should not be cited. The preprint it accompanied was withdrawn on
16 December 2026; the withdrawal notice at [10.5281/zenodo.19674016](https://doi.org/10.5281/zenodo.19674016)
sets out why. The code is archived for the record only and should not be used to guide treatment.

## License

Code: MIT License

See [LICENSE](LICENSE) for full text.
