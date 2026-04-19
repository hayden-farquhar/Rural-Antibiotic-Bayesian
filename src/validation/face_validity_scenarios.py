"""Generate 20 curated face-validity scenarios for clinician review.

Each scenario represents a realistic rural Australian clinical presentation
with local antibiogram data, and shows the tool's recommendation alongside
the eTG default.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from src.bayesian.hierarchical_model import compute_posterior, prob_above_threshold
from src.decision.expected_utility import rank_regimens, load_utility_config, load_syndrome_config
from src.priors.build_regional_priors import load_priors


@dataclass
class FaceValidityScenario:
    scenario_id: int
    clinical_vignette: str
    syndrome_key: str
    local_antibiogram: dict[str, tuple[int, int]]  # "species__drug" -> (n, k)
    patient_allergies: list[str]
    antibiogram_age_months: int


# 20 curated scenarios spanning all syndromes, varying n_local, allergy profiles
SCENARIOS = [
    # --- CAP ---
    FaceValidityScenario(1,
        "73M, 20-bed rural NSW hospital. Community-acquired pneumonia, septic shock. "
        "No allergies. Local antibiogram: 14 E. coli tested, 10 susceptible to ceftriaxone.",
        "cap_severe",
        {"Escherichia coli__ceftriaxone": (14, 10), "Escherichia coli__piperacillin_tazobactam": (14, 13)},
        [], 3),
    FaceValidityScenario(2,
        "58F, regional hospital ED. Moderate CAP requiring admission. "
        "Penicillin allergy (rash, not anaphylaxis). No local antibiogram data available.",
        "cap_moderate",
        {}, ["beta-lactam"], 0),
    FaceValidityScenario(3,
        "82M, small rural hospital. Severe CAP, ICU transfer not feasible. "
        "Local lab: 8 S. pneumoniae isolates in last year, all susceptible to ceftriaxone.",
        "cap_severe",
        {"Streptococcus pneumoniae__ceftriaxone": (8, 8), "Streptococcus pneumoniae__meropenem": (8, 7)},
        [], 6),
    # --- UTI ---
    FaceValidityScenario(4,
        "65F, urosepsis. Local antibiogram: 45 E. coli from urine, 32 susceptible to amox-clav, "
        "38 susceptible to ceftriaxone, 42 susceptible to gentamicin.",
        "uti_pyelonephritis",
        {"Escherichia coli__amoxicillin_clavulanate": (45, 32),
         "Escherichia coli__ceftriaxone": (45, 38),
         "Escherichia coli__gentamicin": (45, 42),
         "Escherichia coli__ciprofloxacin": (45, 35)},
        [], 3),
    FaceValidityScenario(5,
        "42M, pyelonephritis. Fluoroquinolone allergy. Very sparse local data: "
        "only 6 E. coli isolates available.",
        "uti_pyelonephritis",
        {"Escherichia coli__ceftriaxone": (6, 5), "Escherichia coli__gentamicin": (6, 6)},
        ["fluoroquinolone"], 2),
    FaceValidityScenario(6,
        "78F, urosepsis, eGFR 25 (aminoglycoside relatively contraindicated). "
        "Moderate local data showing lower-than-expected ciprofloxacin susceptibility.",
        "uti_pyelonephritis",
        {"Escherichia coli__ciprofloxacin": (30, 18),
         "Escherichia coli__ceftriaxone": (30, 26),
         "Escherichia coli__piperacillin_tazobactam": (30, 28)},
        ["aminoglycoside"], 3),
    # --- Intra-abdominal ---
    FaceValidityScenario(7,
        "55M, perforated appendicitis. No allergies. Local antibiogram: 25 E. coli, "
        "20 susceptible to amox-clav. Regional prior suggests 89% susceptibility.",
        "intra_abdominal",
        {"Escherichia coli__amoxicillin_clavulanate": (25, 20),
         "Escherichia coli__piperacillin_tazobactam": (25, 24)},
        [], 4),
    FaceValidityScenario(8,
        "68F, community-acquired biliary sepsis. Beta-lactam allergy (anaphylaxis to amoxicillin). "
        "No local antibiogram.",
        "intra_abdominal",
        {}, ["beta-lactam"], 0),
    FaceValidityScenario(9,
        "45M, sigmoid diverticulitis with perforation. Large regional hospital with "
        "robust antibiogram: 120 E. coli, 100 susceptible to amox-clav.",
        "intra_abdominal",
        {"Escherichia coli__amoxicillin_clavulanate": (120, 100),
         "Escherichia coli__ceftriaxone": (120, 105),
         "Escherichia coli__piperacillin_tazobactam": (120, 115),
         "Klebsiella pneumoniae__amoxicillin_clavulanate": (40, 37)},
        [], 2),
    # --- SSTI ---
    FaceValidityScenario(10,
        "38M, necrotising fasciitis, rural ED. Local antibiogram: 50 S. aureus, "
        "48 susceptible to vancomycin (100%), 12 MRSA (24%). No allergy.",
        "ssti_severe",
        {"Staphylococcus aureus__vancomycin": (50, 50),
         "Staphylococcus aureus__gentamicin": (50, 48)},
        [], 1),
    FaceValidityScenario(11,
        "62F, severe cellulitis with systemic sepsis. Glycopeptide allergy. "
        "Sparse local data.",
        "ssti_severe",
        {"Staphylococcus aureus__gentamicin": (10, 10)},
        ["glycopeptide"], 6),
    # --- Bacteraemia ---
    FaceValidityScenario(12,
        "70M, bacteraemia of unknown source. No allergies. Local: 30 E. coli, "
        "25 susceptible to ceftriaxone; 20 S. aureus, all susceptible to vancomycin.",
        "bacteraemia_unknown",
        {"Escherichia coli__ceftriaxone": (30, 25),
         "Escherichia coli__piperacillin_tazobactam": (30, 28),
         "Staphylococcus aureus__vancomycin": (20, 20),
         "Staphylococcus aureus__gentamicin": (20, 19)},
        [], 3),
    FaceValidityScenario(13,
        "55F, line-associated bacteraemia, source likely CVC. MRSA risk. "
        "No local antibiogram (new hospital, first year of operation).",
        "bacteraemia_unknown",
        {}, [], 0),
    FaceValidityScenario(14,
        "80M, bacteraemia, frail, high C. difficile risk from recent hospitalisation. "
        "Local data available.",
        "bacteraemia_unknown",
        {"Escherichia coli__ceftriaxone": (20, 17),
         "Escherichia coli__gentamicin": (20, 19),
         "Staphylococcus aureus__vancomycin": (15, 15)},
        [], 2),
    # --- Meningitis ---
    FaceValidityScenario(15,
        "25F, community-acquired meningitis, rural ED. No allergies. "
        "Minimal local S. pneumoniae data.",
        "meningitis",
        {"Streptococcus pneumoniae__ceftriaxone": (5, 5)},
        [], 12),
    FaceValidityScenario(16,
        "50M, meningitis, cephalosporin allergy. Local data: 3 S. pneumoniae, "
        "all susceptible to meropenem.",
        "meningitis",
        {"Streptococcus pneumoniae__meropenem": (3, 3)},
        ["cephalosporin"], 6),
    # --- Edge cases ---
    FaceValidityScenario(17,
        "40F, severe UTI. Local antibiogram shows unusually LOW ceftriaxone susceptibility: "
        "only 15/30 E. coli susceptible (50%). Does the tool appropriately flag this?",
        "uti_pyelonephritis",
        {"Escherichia coli__ceftriaxone": (30, 15),
         "Escherichia coli__gentamicin": (30, 27),
         "Escherichia coli__piperacillin_tazobactam": (30, 28)},
        [], 1),
    FaceValidityScenario(18,
        "60M, CAP, rural. Local data: 100 isolates (larger hospital), "
        "ceftriaxone susceptibility matches ATLAS almost exactly (88%).",
        "cap_severe",
        {"Escherichia coli__ceftriaxone": (100, 88),
         "Streptococcus pneumoniae__ceftriaxone": (30, 29)},
        [], 2),
    FaceValidityScenario(19,
        "35F, severe SSTI with sepsis. Multiple allergies: beta-lactam AND aminoglycoside. "
        "Very limited treatment options.",
        "ssti_severe",
        {"Staphylococcus aureus__vancomycin": (20, 20)},
        ["beta-lactam", "aminoglycoside"], 3),
    FaceValidityScenario(20,
        "72M, intra-abdominal infection. 12-month-old antibiogram data. "
        "Should the tool downweight this stale data?",
        "intra_abdominal",
        {"Escherichia coli__amoxicillin_clavulanate": (40, 35),
         "Escherichia coli__ceftriaxone": (40, 36)},
        [], 12),
]


def generate_scenario_output(
    scenario: FaceValidityScenario,
    priors_path: Path,
    utility_config_path: Path,
    syndrome_config_path: Path,
) -> dict:
    """Generate the tool's output for one scenario."""
    priors = load_priors(priors_path)
    syndrome_config = load_syndrome_config(syndrome_config_path)
    syndrome = syndrome_config["syndromes"][scenario.syndrome_key]

    # Build posteriors from local data
    posteriors = {}
    if "candidate_regimens" in syndrome:
        all_drugs = set()
        for reg in syndrome["candidate_regimens"]:
            all_drugs.update(reg["drugs"])
    else:
        all_drugs = set(syndrome["candidate_drugs"])

    for pathogen_entry in syndrome["common_pathogens"]:
        species = pathogen_entry["species"]
        for drug in all_drugs:
            key = f"{species}__{drug}"
            prior_params = priors.get(key)
            if prior_params is None:
                continue
            alpha_eff = prior_params["alpha_effective"]
            beta_eff = prior_params["beta_effective"]
            if alpha_eff <= 0 or beta_eff <= 0:
                continue

            n_local, k_local = scenario.local_antibiogram.get(key, (0, 0))
            post = compute_posterior(species, drug, alpha_eff, beta_eff, n_local, k_local)
            posteriors[key] = post

    # Rank regimens
    ranking = rank_regimens(
        scenario.syndrome_key, posteriors, scenario.patient_allergies,
        weight_set_name="primary",
        utility_config_path=utility_config_path,
        syndrome_config_path=syndrome_config_path,
    )

    etg_first_line = syndrome.get("etg_first_line", "")

    return {
        "scenario_id": scenario.scenario_id,
        "vignette": scenario.clinical_vignette,
        "syndrome": syndrome["display_name"],
        "allergies": scenario.patient_allergies,
        "antibiogram_age_months": scenario.antibiogram_age_months,
        "n_local_entries": len(scenario.local_antibiogram),
        "etg_first_line": etg_first_line,
        "bayesian_recommendation": ranking[0].display_name if ranking else "N/A",
        "bayesian_utility": ranking[0].total_utility if ranking else 0,
        "bayesian_matches_etg": ranking[0].is_etg_first_line if ranking else False,
        "top_3": [
            {
                "regimen": r.display_name,
                "utility": round(r.total_utility, 4),
                "e_suscept": round(r.expected_susceptibility, 4),
                "cdiff_penalty": round(r.cdiff_penalty, 4),
                "is_etg": r.is_etg_first_line,
            }
            for r in ranking[:3]
        ],
    }


def generate_all_scenarios(
    priors_path: Path | None = None,
    utility_config_path: Path | None = None,
    syndrome_config_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Generate all 20 face-validity scenarios."""
    base = Path(__file__).parent.parent
    if priors_path is None:
        priors_path = base.parent / "data" / "processed" / "regional_priors.yaml"
    if utility_config_path is None:
        utility_config_path = base / "decision" / "utility_config.yaml"
    if syndrome_config_path is None:
        syndrome_config_path = base / "decision" / "syndrome_regimens.yaml"

    rows = []
    for scenario in SCENARIOS:
        result = generate_scenario_output(
            scenario, priors_path, utility_config_path, syndrome_config_path
        )
        rows.append(result)

    df = pd.DataFrame(rows)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Saved {len(df)} scenarios to {output_path}")

    return df


if __name__ == "__main__":
    from pathlib import Path

    output = Path("results/tables/face_validity_scenarios.csv")
    df = generate_all_scenarios(output_path=output)

    print(f"\n{'#':>3} {'Syndrome':30s} {'Bayesian Rec':35s} {'eTG?':>5} {'Utility':>8}")
    print("-" * 85)
    for _, row in df.iterrows():
        print(f"{row['scenario_id']:3d} {row['syndrome']:30s} {row['bayesian_recommendation']:35s} "
              f"{'Yes' if row['bayesian_matches_etg'] else 'No':>5} {row['bayesian_utility']:8.4f}")
