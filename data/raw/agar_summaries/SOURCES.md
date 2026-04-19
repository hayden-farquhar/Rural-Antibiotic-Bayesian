# AGAR Data Sources

## GnSOP 2023 (Gram-negative Surveillance Outcome Program)
- **Source:** AGAR GnSOP Bloodstream Infection Annual Report 2023
- **Published:** CDI (Communicable Diseases Intelligence), 2025
- **PubMed:** https://pubmed.ncbi.nlm.nih.gov/39965605/
- **Full report:** https://www.safetyandquality.gov.au/sites/default/files/2024-12/agar_surveillance_outcome_programs_report_2023.pdf
- **N:** 10,453 isolates from 57 hospitals (9,503 Enterobacterales, 806 P. aeruginosa, 144 Acinetobacter)
- **Period:** January-December 2023
- **Breakpoints:** EUCAST (January 2024)

### Data extraction notes
- E. coli N approximated as ~5,765 (proportion of Enterobacterales, consistent with prior years ~60%)
- K. pneumoniae N approximated as ~1,780 (consistent with prior years ~19%)
- Resistance rates from abstract: ceftriaxone 12.9% (E. coli), 6.9% (K. pneumoniae); ciprofloxacin 14.5% / 7.8%; pip-tazo 6.0% / 9.4%
- Meropenem and gentamicin rates from search results citing the full report
- Amox-clav 9.4% resistance for E. coli from full report data
- **IMPORTANT:** N values for individual species are estimates based on GnSOP's known species distribution. Exact per-species N should be verified against the full PDF report tables when accessible.
- Susceptibility = 100% - resistance% (converted from %R reported in abstract)

## ASSOP 2023 (Australian Staphylococcus aureus Surveillance Outcome Program)
- **Source:** AGAR ASSOP Bloodstream Infection Annual Report 2023
- **Published:** CDI, 2024
- **PubMed:** https://pubmed.ncbi.nlm.nih.gov/39689908/
- **N:** 3,422 SAB episodes from 57 hospitals
- **Period:** January-December 2023
- **MRSA rate:** 16.1% overall

### Data extraction notes
- Vancomycin: 0% resistance explicitly stated ("not detected")
- Gentamicin: ~13% resistance in MRSA, infrequent in MSSA. Overall estimated ~2.2% (16.1% MRSA × 13% = 2.1% contribution + minimal MSSA contribution)
- Ciprofloxacin: ~33% resistance in MRSA, infrequent in MSSA. Overall estimated ~5.3% (16.1% × 33%)
- **IMPORTANT:** Overall resistance rates are weighted estimates from MRSA-specific rates + "infrequent" MSSA rates. Should be verified against full report tables.

## Data not available
- S. pneumoniae: AGAR does not run a dedicated pneumococcal surveillance program in the current suite. Pneumococcal susceptibility data should be sourced from AURA or state-level reports.
