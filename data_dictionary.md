# Data Dictionary

## Raw Data

### ATLAS Interactive Exports (`data/raw/atlas_interactive/`)

Excel files exported from atlas-surveillance.com, one per pathogen species (Oceania region, 2018-2024).

| Variable | Type | Description |
|----------|------|-------------|
| Antibacterial | String | Antibiotic name (ATLAS naming convention) |
| N | Integer | Number of isolates tested |
| Susc. | Float | Percentage susceptible (CLSI 2026 breakpoints) |
| Int. | Float | Percentage intermediate |
| Res. | Float | Percentage resistant |
| Susceptible at (mg/L) | Float | CLSI susceptible breakpoint |
| Resistant at (mg/L) | Float | CLSI resistant breakpoint |

Metadata sections in each file also contain year distribution, country distribution (Australia/New Zealand), specimen source, ward type, and phenotype breakdown.

**Snapshot date:** 2026-04-19 (recorded in `SNAPSHOT_DATE.txt`)

### AGAR Summaries (`data/raw/agar_summaries/`)

Manually transcribed CSVs from published AGAR surveillance reports.

| Variable | Type | Description |
|----------|------|-------------|
| pathogen | String | Species name (abbreviated or full) |
| drug | String | Antibiotic name |
| year | Integer | Surveillance year |
| n_tested | Integer | Number of isolates tested |
| pct_susceptible | Float | Percentage susceptible (EUCAST breakpoints for GnSOP; CLSI for ASSOP) |
| agar_program | String | AGAR program name (GnSOP, ASSOP) |

**Sources documented in:** `data/raw/agar_summaries/SOURCES.md`

## Processed Data

### Regional Priors (`data/processed/regional_priors.yaml`)

Beta distribution parameters for each pathogen-antibiotic combination.

| Field | Type | Description |
|-------|------|-------------|
| pathogen | String | Species name |
| drug | String | Canonical antibiotic name |
| region | String | Geographic region (Oceania) |
| alpha | Float | Full Beta alpha parameter |
| beta | Float | Full Beta beta parameter |
| alpha_effective | Float | Downweighted alpha (alpha * d) |
| beta_effective | Float | Downweighted beta (beta * d) |
| mu | Float | Combined susceptibility estimate (ATLAS + Australian upweighting + community-onset correction) |
| sigma | Float | Drug-specific between-hospital SD |
| downweight_factor | Float | Convenience-sample downweighting factor d |
| n_isolates | Integer | Total isolates from primary source |
| year_range | String | Years covered |
| source | String | Data source(s) used |

## Configuration Files

### Utility Config (`src/decision/utility_config.yaml`)

| Field | Description |
|-------|-------------|
| weight_sets.{name}.w_* | Utility weight for each factor (susceptibility, cost, cdiff, spectrum, allergy) |
| drugs.{name}.C_cost | Relative cost score (ordinal 1-5) |
| drugs.{name}.C_cdiff | C. difficile risk score (ordinal 1-5, derived from Slimings & Riley 2014 ORs) |
| drugs.{name}.C_spectrum | Spectrum/ecological collateral score (ordinal 1-5) |
| drugs.{name}.allergy_classes | Drug allergy cross-reactivity groups |
| normalisation_divisor | Divisor for ordinal scores (5) |

### Syndrome Regimens (`src/decision/syndrome_regimens.yaml`)

| Field | Description |
|-------|-------------|
| syndromes.{key}.display_name | Clinical syndrome name |
| syndromes.{key}.etg_first_line | Guideline first-line drug, used only as a comparator. Empty in this deposit: the values came from a subscription guideline whose terms do not permit republication. Supply from your own licensed copy to enable the comparison |
| syndromes.{key}.candidate_regimens[].drugs | List of drugs in the regimen |
| syndromes.{key}.candidate_regimens[].display_name | Display name |
| syndromes.{key}.common_pathogens[].species | Pathogen species name |
| syndromes.{key}.common_pathogens[].probability | P(pathogen | syndrome) |
