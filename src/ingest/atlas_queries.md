# ATLAS Interactive Query Guide

Manual CSV extraction from atlas-surveillance.com for Project 62.

## Instructions

1. Go to atlas-surveillance.com
2. For each pathogen below, set filters:
   - **Region:** Oceania
   - **Year:** 2018-2024 (or "All Years" if available, then filter later)
   - **Species:** [as listed]
   - **Source:** All
3. Export/download the displayed table as CSV
4. Save to `data/raw/atlas_interactive/` using the naming convention below

## Queries to Run (5 pathogens x 7 antibiotics = 35 combinations)

You may be able to export multiple antibiotics per query depending on how the
interface displays results. If the table shows all antibiotics for a species in
one view, one CSV per species is fine.

### Naming Convention

If one CSV per species (preferred):
```
atlas_oceania_escherichia_coli_2018_2024.csv
atlas_oceania_staphylococcus_aureus_2018_2024.csv
atlas_oceania_streptococcus_pneumoniae_2018_2024.csv
atlas_oceania_klebsiella_pneumoniae_2018_2024.csv
atlas_oceania_pseudomonas_aeruginosa_2018_2024.csv
```

If one CSV per species x antibiotic:
```
atlas_oceania_escherichia_coli_ceftriaxone_2018_2024.csv
```

### Pathogens

| Species | ATLAS name (check exact spelling on site) |
|---------|-------------------------------------------|
| *Escherichia coli* | Escherichia coli |
| *Staphylococcus aureus* | Staphylococcus aureus |
| *Streptococcus pneumoniae* | Streptococcus pneumoniae |
| *Klebsiella pneumoniae* | Klebsiella pneumoniae |
| *Pseudomonas aeruginosa* | Pseudomonas aeruginosa |

### Antibiotics of Interest

| Antibiotic | ATLAS column name (likely) |
|------------|---------------------------|
| Ceftriaxone | Ceftriaxone |
| Piperacillin-tazobactam | Piperacillin tazobactam |
| Meropenem | Meropenem |
| Vancomycin | Vancomycin |
| Ciprofloxacin | (may be Levofloxacin — check) |
| Gentamicin | Gentamicin |
| Amoxicillin-clavulanate | Amoxycillin clavulanate |

**Note on ciprofloxacin:** ATLAS may report levofloxacin instead of ciprofloxacin.
Both are fluoroquinolones with very similar resistance profiles. If ciprofloxacin
is unavailable, use levofloxacin as proxy and note this in the amendment log.

### Expected CSV columns

The ATLAS Interactive export typically contains:
- `Species` / `Organism`
- `Antibiotic`
- `Region` / `Country`
- `Year`
- `Source` (specimen type)
- `Number of Isolates` / `N Tested`
- `% Susceptible`
- `% Intermediate`
- `% Resistant`

The parser (`extract_atlas.py`) handles common column name variations.

## Checklist

- [ ] E. coli — Oceania — 2018-2024
- [ ] S. aureus — Oceania — 2018-2024
- [ ] S. pneumoniae — Oceania — 2018-2024
- [ ] K. pneumoniae — Oceania — 2018-2024
- [ ] P. aeruginosa — Oceania — 2018-2024
- [ ] Log snapshot date in data/raw/atlas_interactive/SNAPSHOT_DATE.txt
