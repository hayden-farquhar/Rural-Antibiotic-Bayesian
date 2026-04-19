"""Tests for ATLAS and Australian data ingestion parsers."""

import textwrap
from pathlib import Path

import pandas as pd
import pytest

from src.ingest.extract_atlas import (
    _normalise_drug,
    _normalise_species,
    parse_atlas_csv,
    summarise_for_priors,
)
from src.ingest.parse_nsw_reports import parse_nsw_csv
from src.ingest.parse_agar import parse_agar_csv, combine_australian_sources


@pytest.fixture
def tmp_atlas_csv(tmp_path):
    """Create a sample ATLAS Interactive CSV."""
    csv_content = textwrap.dedent("""\
        Species,Antibiotic,Region,Year,Number of Isolates,% Susceptible,% Intermediate,% Resistant
        Escherichia coli,Ceftriaxone,Oceania,2022,450,88.2,1.3,10.5
        Escherichia coli,Ceftriaxone,Oceania,2023,520,87.5,1.5,11.0
        Escherichia coli,Meropenem,Oceania,2022,450,99.8,0.0,0.2
        Escherichia coli,Meropenem,Oceania,2023,520,99.6,0.2,0.2
        Staphylococcus aureus,Vancomycin,Oceania,2022,380,100.0,0.0,0.0
        Staphylococcus aureus,Vancomycin,Oceania,2023,410,100.0,0.0,0.0
        Pseudomonas aeruginosa,Piperacillin tazobactam,Oceania,2023,290,82.4,3.1,14.5
    """)
    csv_path = tmp_path / "atlas_test.csv"
    csv_path.write_text(csv_content)
    return csv_path


@pytest.fixture
def tmp_nsw_csv(tmp_path):
    csv_content = textwrap.dedent("""\
        pathogen,drug,year,n_tested,pct_susceptible,report_source
        E. coli,Ceftriaxone,2023,1200,86.5,NSW Health AMR 2023
        E. coli,Meropenem,2023,1200,99.7,NSW Health AMR 2023
        S. aureus,Vancomycin,2023,800,100.0,NSW Health AMR 2023
    """)
    csv_path = tmp_path / "nsw_test.csv"
    csv_path.write_text(csv_content)
    return csv_path


@pytest.fixture
def tmp_agar_csv(tmp_path):
    csv_content = textwrap.dedent("""\
        pathogen,drug,year,n_tested,pct_susceptible,agar_program
        E. coli,Ceftriaxone,2023,2500,87.1,AGAR Enterobacterales
        E. coli,Gentamicin,2023,2500,91.3,AGAR Enterobacterales
        S. aureus,Vancomycin,2023,1800,100.0,AGAR Staph aureus
    """)
    csv_path = tmp_path / "agar_test.csv"
    csv_path.write_text(csv_content)
    return csv_path


class TestAtlasParser:
    def test_parse_basic(self, tmp_atlas_csv):
        df = parse_atlas_csv(tmp_atlas_csv)
        assert len(df) == 7
        assert "pathogen" in df.columns
        assert "drug" in df.columns
        assert "n_tested" in df.columns
        assert "pct_susceptible" in df.columns

    def test_species_normalised(self, tmp_atlas_csv):
        df = parse_atlas_csv(tmp_atlas_csv)
        assert "Escherichia coli" in df["pathogen"].values
        assert "Staphylococcus aureus" in df["pathogen"].values

    def test_drug_normalised(self, tmp_atlas_csv):
        df = parse_atlas_csv(tmp_atlas_csv)
        drugs = df["drug"].unique()
        assert "ceftriaxone" in drugs
        assert "meropenem" in drugs
        assert "piperacillin_tazobactam" in drugs

    def test_n_susceptible_computed(self, tmp_atlas_csv):
        df = parse_atlas_csv(tmp_atlas_csv)
        # E. coli ceftriaxone 2022: 450 * 88.2% = 396.9 → 397
        row = df[(df["pathogen"] == "Escherichia coli") & (df["drug"] == "ceftriaxone") & (df["year"] == 2022)]
        assert len(row) == 1
        assert row.iloc[0]["n_susceptible"] == 397

    def test_region_override(self, tmp_atlas_csv):
        df = parse_atlas_csv(tmp_atlas_csv, region_override="Test Region")
        assert (df["region"] == "Test Region").all()

    def test_summarise(self, tmp_atlas_csv):
        df = parse_atlas_csv(tmp_atlas_csv)
        summary = summarise_for_priors(df)
        # E. coli x ceftriaxone should combine 2022 + 2023
        row = summary[(summary["pathogen"] == "Escherichia coli") & (summary["drug"] == "ceftriaxone")]
        assert len(row) == 1
        assert row.iloc[0]["n_tested_total"] == 970  # 450 + 520
        assert 0.87 < row.iloc[0]["mu_atlas"] < 0.89


class TestDrugNormalisation:
    def test_common_names(self):
        assert _normalise_drug("Ceftriaxone") == "ceftriaxone"
        assert _normalise_drug("Piperacillin tazobactam") == "piperacillin_tazobactam"
        assert _normalise_drug("Amoxycillin clavulanate") == "amoxicillin_clavulanate"
        assert _normalise_drug("Vancomycin") == "vancomycin"

    def test_unknown_drug_lowered(self):
        assert _normalise_drug("Some New Drug") == "some_new_drug"


class TestSpeciesNormalisation:
    def test_canonical_names(self):
        assert _normalise_species("Escherichia coli") == "Escherichia coli"
        assert _normalise_species("Pseudomonas aeruginosa") == "Pseudomonas aeruginosa"


class TestNSWParser:
    def test_parse_basic(self, tmp_nsw_csv):
        df = parse_nsw_csv(tmp_nsw_csv)
        assert len(df) == 3
        assert "Escherichia coli" in df["pathogen"].values

    def test_drug_normalised(self, tmp_nsw_csv):
        df = parse_nsw_csv(tmp_nsw_csv)
        assert "ceftriaxone" in df["drug"].values

    def test_n_susceptible_computed(self, tmp_nsw_csv):
        df = parse_nsw_csv(tmp_nsw_csv)
        row = df[df["drug"] == "ceftriaxone"]
        # 1200 * 86.5% = 1038
        assert row.iloc[0]["n_susceptible"] == 1038


class TestAGARParser:
    def test_parse_basic(self, tmp_agar_csv):
        df = parse_agar_csv(tmp_agar_csv)
        assert len(df) == 3
        assert df.iloc[0]["region"] == "Australia"

    def test_drug_normalised(self, tmp_agar_csv):
        df = parse_agar_csv(tmp_agar_csv)
        assert "ceftriaxone" in df["drug"].values
        assert "gentamicin" in df["drug"].values


class TestCombineAustralian:
    def test_combine_pools_isolates(self, tmp_nsw_csv, tmp_agar_csv):
        nsw_df = parse_nsw_csv(tmp_nsw_csv)
        agar_df = parse_agar_csv(tmp_agar_csv)

        from src.ingest.parse_nsw_reports import summarise_nsw
        from src.ingest.parse_agar import summarise_agar

        nsw_summary = summarise_nsw(nsw_df)
        agar_summary = summarise_agar(agar_df)

        combined = combine_australian_sources(nsw_summary, agar_summary)

        # E. coli x ceftriaxone should pool NSW (1200) + AGAR (2500) = 3700
        row = combined[(combined["pathogen"] == "Escherichia coli") & (combined["drug"] == "ceftriaxone")]
        assert len(row) == 1
        assert row.iloc[0]["n_tested_aus"] == 3700

    def test_combine_empty(self):
        result = combine_australian_sources(None, None)
        assert result.empty
