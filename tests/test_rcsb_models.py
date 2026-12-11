# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Tests for RCSB models, field validation and record consistency."""

import math

import pytest
from pydantic import ValidationError

from reqadence.api.rcsb import Enrichment, RCSBClient, RCSBEntry
from reqadence.api.rcsb.model import (
    BindingAffinity,
    ChemComp,
    LigandValidationScore,
    NonpolymerEntity,
    NonpolymerEntityInstance,
    PolymerEntity,
    TargetCofactor,
)

PDB = "6OAV"
ENTRY_IDS = "rcsb_entry_container_identifiers"
M3A_SMILES = "c1ccc(cc1)NC(=O)n2c(nc(n2)Nc3ccc(cc3)C#N)N"
M3A_INCHIKEY = "CYMJSSGSRPDYFG-UHFFFAOYSA-N"


# Model semantics and field-level validation


def test_xray_entry_quality_metrics(rcsb_full_entry_payload):
    """Test that a complete X-ray entry exposes its quality metrics, citation and
    experimental conditions.
    """
    e = RCSBEntry.model_validate(rcsb_full_entry_payload)
    assert e.rcsb_primary_citation is not None
    assert e.rcsb_primary_citation.pubmed_id == 32329617
    assert e.rcsb_primary_citation.doi == "10.1021/acs.jmedchem.0c00192"
    assert e.quality_metrics == {
        "resolution": 1.939,
        "r_work": 0.2001,
        "r_free": 0.236,
        "r_free_gap": 0.0359,
        "dcc_r_work": 0.201,
        "dcc_r_free": 0.238,
        "fo_to_fc_correlation": 0.93,
        "fo_to_fc_correlation_free": 0.91,
        "fo_fc_correlation": 0.95,
        "rsrz_outliers_percent": 2.5,
        "wilson_b": 29.663,
        "data_completeness": 98.1,
        "data_anisotropy": 0.25,
        "clashscore": 4.25,
        "ramachandran_outliers_percent": 0.0,
        "rotamer_outliers_percent": 1.2,
        "bonds_rmsz": 0.31,
        "angles_rmsz": 0.52,
    }
    info = e.rcsb_entry_info
    assert info.polymer_instance_count == 1
    assert info.unmodeled_polymer_monomer_count == 5
    assert info.hydrogen_atom_count == 0
    assert info.covalent_bond_count == 0
    assert e.experimental_conditions == {
        "crystal_growth_method": "VAPOR DIFFUSION, SITTING DROP",
        "crystal_growth_ph": 7.5,
        "crystal_growth_temp_k": 293.0,
        "crystal_growth_details": "PEG 3350, HEPES pH 7.5",
    }


def test_non_xray_entry_quality_metrics(rcsb_full_entry_payload, rcsb_em_entry_payload):
    """Test that non-X-ray entries omit X-ray-specific metrics but retain applicable
    quality metrics.
    """
    em = RCSBEntry.model_validate(rcsb_em_entry_payload)
    present = {k for k, v in em.quality_metrics.items() if v is not None}
    assert present == {"resolution", "clashscore"}
    assert em.rcsb_primary_citation is None
    assert all(v is None for v in em.experimental_conditions.values())

    # X-ray blocks in a non-X-ray payload are still hidden.
    relabeled = RCSBEntry.model_validate(
        {**rcsb_full_entry_payload, "exptl": [{"method": "ELECTRON MICROSCOPY"}]}
    )
    assert all(v is None for v in relabeled.experimental_conditions.values())
    present = {k for k, v in relabeled.quality_metrics.items() if v is not None}
    assert present == {
        "resolution",
        "clashscore",
        "ramachandran_outliers_percent",
        "rotamer_outliers_percent",
        "bonds_rmsz",
        "angles_rmsz",
    }


def test_entry_accessors_and_defaults(rcsb_full_entry_payload, rcsb_em_entry_payload):
    """Test that entry accessors expose known values and preserve missing data as
    None.
    """
    entry = RCSBEntry.model_validate(rcsb_full_entry_payload)
    assert entry.pdb_id == PDB and entry.is_xray
    assert (
        entry.resolution == 1.939
        and entry.clashscore == 4.25
        and entry.wilson_b == 29.663
    )
    assert entry.r_factors == {"r_work": 0.2001, "r_free": 0.236}
    assert entry.has_covalent_bonds is False and entry.has_ligands is True
    assert entry.entity_ids == {"polymer": ["1"], "nonpolymer": ["2"]}
    assert (
        entry.mutations_count is entry.has_mutations is entry.nonpolymer_names is None
    )
    assert entry.ligand_smiles is None
    em = RCSBEntry.model_validate(rcsb_em_entry_payload)
    assert not em.is_xray and em.has_ligands is False
    assert em.resolution == 3.9 and em.clashscore == 2.62
    assert em.r_factors is em.wilson_b is None
    for payload in (
        {"rcsb_entry_info": {}},
        {
            "exptl": [{"method": "X-RAY DIFFRACTION"}],
            "refine": [],
            "pdbx_vrpt_summary_geometry": [],
            "pdbx_vrpt_summary_diffraction": [],
        },
    ):
        empty = RCSBEntry.model_validate(payload)
        assert (
            empty.resolution
            is empty.r_factors
            is empty.clashscore
            is empty.wilson_b
            is None
        )
        assert (
            empty.has_mutations is empty.has_ligands is empty.has_covalent_bonds is None
        )
        assert empty.rcsb_primary_citation is None
        assert empty.rcsb_entry_info.unmodeled_polymer_monomer_count is None
        assert (
            empty.ligand_identifiers
            is empty.ligand_quality
            is empty.binding_affinities
            is None
        )
        assert empty.is_xray is ("exptl" in payload)
        assert all(v is None for v in empty.quality_metrics.values())
        assert all(v is None for v in empty.experimental_conditions.values())
    assert PolymerEntity().entity_poly.rcsb_mutation_count is None


@pytest.mark.parametrize(
    "ids, counts, expected",
    [
        (["1"], None, None),
        (["1"], {}, None),
        (["1"], {"1": None}, None),
        (["1"], {"1": 0}, False),
        (["1"], {"1": 3}, True),
        (["1", "3"], {"1": 0}, None),
        (["1", "3"], {"1": 0, "3": None}, None),
        (["1", "3"], {"1": 0, "3": 0}, False),
        (["1", "3"], {"1": 3, "3": None}, True),
        (["1"], {"9": 1}, None),
        (["1"], {"9": 0}, None),
        (None, {}, None),
    ],
)
def test_entry_mutation_status(ids, counts, expected, rcsb_entry_payload, rcsb_patch):
    """Test that mutation status distinguishes positive, zero and unknown mutation
    counts.
    """
    payload = (
        rcsb_patch(rcsb_entry_payload, ENTRY_IDS, polymer_entity_ids=ids)
        if ids is not None
        else {}
    )
    assert (
        RCSBEntry.model_validate({**payload, "mutations_count": counts}).has_mutations
        is expected
    )


def test_inplace_mutation_counts_revalidated(rcsb_entry_payload):
    """Test that invalid in-place mutation count edits result in an unknown mutation
    status.
    """
    entry = RCSBEntry.model_validate(
        {**rcsb_entry_payload, "mutations_count": {"1": 0}}
    )
    assert entry.has_mutations is False
    entry.mutations_count["1"] = -1
    assert entry.has_mutations is None


@pytest.mark.parametrize("ids,expected", [([], False), (["2"], True)])
def test_entry_ligand_presence(ids, expected):
    """Test that explicit nonpolymer entity IDs determine whether an entry has
    ligands.
    """
    e = RCSBEntry.model_validate(
        {"rcsb_entry_container_identifiers": {"non_polymer_entity_ids": ids}}
    )
    assert e.has_ligands is expected


@pytest.mark.parametrize(
    "refine", [{"ls_R_factor_R_work": 0.2}, {"ls_R_factor_R_free": 0.25}, {}]
)
def test_partial_refinement_metrics(refine, rcsb_entry_payload):
    """Test that individual R factors are preserved without calculating a gap from
    missing data.
    """
    e = RCSBEntry.model_validate({**rcsb_entry_payload, "refine": [refine]})
    assert e.r_factors is None
    assert e.quality_metrics["r_free_gap"] is None
    assert e.quality_metrics["r_work"] == refine.get("ls_R_factor_R_work")
    assert e.quality_metrics["r_free"] == refine.get("ls_R_factor_R_free")


def test_assignment_validation(rcsb_entry_payload):
    """Test that invalid field assignments raise and leave the previous value
    unchanged.
    """
    e = RCSBEntry.model_validate(rcsb_entry_payload)
    with pytest.raises(ValidationError):
        e.rcsb_entry_info.nonpolymer_entity_count = -1
    assert e.rcsb_entry_info.nonpolymer_entity_count == 1


def test_entry_pubmed_id():
    """Test that the primary citation provides the PubMed ID, or None when absent."""
    with_id = RCSBEntry.model_validate(
        {"rcsb_primary_citation": {"pdbx_database_id_PubMed": 123}}
    )
    assert RCSBClient._entry_pubmed_id(with_id) == 123
    no_id = RCSBEntry.model_validate({"rcsb_primary_citation": {"year": 2020}})
    assert RCSBClient._entry_pubmed_id(no_id) is None
    assert RCSBClient._entry_pubmed_id(RCSBEntry()) is None


def test_target_cofactor_pubmed_ids():
    """Test that numeric PubMed ID strings are converted to integers and nulls are
    preserved.
    """
    row = TargetCofactor.model_validate({"pubmed_ids": ["32329617", None, 7]})
    assert row.pubmed_ids == [32329617, None, 7]
    assert TargetCofactor.model_validate({}).pubmed_ids is None


@pytest.mark.parametrize("flag, expected", [("Y", True), ("N", False), (None, False)])
def test_target_cofactor_neighbor_flag(flag, expected):
    """Test that the neighbor flag is interpreted as a boolean."""
    assert (
        TargetCofactor.model_validate({"neighbor_flag": flag}).is_neighbor is expected
    )


def test_binding_affinity_value_nm():
    """Test that p-scale binding affinity values are converted to nanomolar
    concentrations.
    """
    assert BindingAffinity(value=9.0, value_type="pIC50").value_nm == pytest.approx(1.0)
    assert BindingAffinity(value=8.4, value_type="pKd").value_nm == pytest.approx(
        3.98, rel=1e-2
    )


@pytest.mark.parametrize("value", [-1000.0, 1000.0])
def test_binding_affinity_conversion_limits(value):
    """Test that affinity conversion raises when the concentration cannot be
    represented.
    """
    record = BindingAffinity(value=value, value_type="pKd")
    with pytest.raises(ValueError, match="cannot be represented"):
        _ = record.value_nm


def test_binding_affinity_requires_p_scale():
    """Test that binding affinity types without the p-scale prefix are rejected."""
    with pytest.raises(ValidationError):
        BindingAffinity(value=10, value_type="IC50")


@pytest.mark.parametrize(
    "model, field, bad",
    [
        (LigandValidationScore, "RSCC", -1.01),
        (LigandValidationScore, "RSCC", 1.01),
        (LigandValidationScore, "RSR", -0.01),
        (LigandValidationScore, "RSR", True),
        (LigandValidationScore, "ranking_model_fit", "0.8"),
        (LigandValidationScore, "mogul_bonds_RMSZ", math.inf),
        (LigandValidationScore, "average_occupancy", 1.01),
        (LigandValidationScore, "completeness", -0.01),
        (LigandValidationScore, "ranking_model_fit", -0.01),
        (LigandValidationScore, "ranking_model_geometry", 1.01),
        *(
            (LigandValidationScore, name, -1)
            for name in (
                "intermolecular_clashes",
                "stereo_outliers",
                "mogul_bond_outliers",
                "mogul_angle_outliers",
                "mogul_bonds_RMSZ",
                "mogul_angles_RMSZ",
            )
        ),
        (TargetCofactor, "binding_assay_value", math.inf),
        (TargetCofactor, "pubmed_ids", [0]),
        (TargetCofactor, "pubmed_ids", ["12.0"]),
        (TargetCofactor, "pubmed_ids", [" 12"]),
        (TargetCofactor, "neighbor_flag", "yes"),
        (TargetCofactor, "binding_assay_value_type", "Kd"),
    ],
)
def test_invalid_ligand_and_cofactor_fields(model, field, bad):
    """Test that invalid numeric values and enum values are rejected through their API
    aliases.
    """
    with pytest.raises(ValidationError):
        model.model_validate({field: bad})


@pytest.mark.parametrize(
    "block, field, bad",
    [
        *(
            ("rcsb_entry_info", name, -1)
            for name in (
                "inter_mol_covalent_bond_count",
                "disulfide_bond_count",
                "inter_mol_metalic_bond_count",
                "nonpolymer_entity_count",
                "deposited_polymer_entity_instance_count",
                "deposited_unmodeled_polymer_monomer_count",
                "deposited_hydrogen_atom_count",
            )
        ),
        ("rcsb_entry_info", "resolution_combined", [0]),
        ("rcsb_entry_info", "resolution_combined", [-1]),
        ("rcsb_entry_info", "resolution_combined", ["1.9"]),
        *[
            ("rcsb_entry_info", "nonpolymer_entity_count", value)
            for value in (True, "1", 1.0)
        ],
        ("rcsb_entry_info", "inter_mol_covalent_bond_count", False),
        ("refine", "ls_R_factor_R_work", 1.01),
        ("refine", "ls_R_factor_R_free", -0.01),
        ("refine", "correlation_coeff_Fo_to_Fc", -1.01),
        ("refine", "correlation_coeff_Fo_to_Fc_free", 1.01),
        ("pdbx_vrpt_summary_geometry", "clashscore", -1),
        ("pdbx_vrpt_summary_geometry", "percent_ramachandran_outliers", 100.01),
        ("pdbx_vrpt_summary_geometry", "percent_rotamer_outliers", -0.01),
        ("pdbx_vrpt_summary_geometry", "bonds_RMSZ", -1),
        ("pdbx_vrpt_summary_geometry", "angles_RMSZ", -1),
        ("pdbx_vrpt_summary_diffraction", "Wilson_B_estimate", math.nan),
        ("pdbx_vrpt_summary_diffraction", "DCC_Rfree", 1.01),
        ("pdbx_vrpt_summary_diffraction", "DCC_R", -0.01),
        ("pdbx_vrpt_summary_diffraction", "Fo_Fc_correlation", 1.01),
        ("pdbx_vrpt_summary_diffraction", "percent_RSRZ_outliers", -1),
        ("pdbx_vrpt_summary_diffraction", "data_completeness", 100.01),
        ("pdbx_vrpt_summary_diffraction", "data_anisotropy", math.inf),
        ("exptl_crystal_grow", "pH", math.nan),
        ("exptl_crystal_grow", "temp", 0),
    ],
)
def test_invalid_entry_numeric_fields(block, field, bad):
    """Test that entry metrics enforce numeric types, valid ranges and finite values."""
    row = {field: bad}
    with pytest.raises(ValidationError):
        RCSBEntry.model_validate({block: row if block == "rcsb_entry_info" else [row]})


@pytest.mark.parametrize("value", [True, "1", 1.0, -1])
def test_invalid_mutation_counts(value):
    """Test that mutation counts must be non-negative integers, excluding booleans."""
    with pytest.raises(ValidationError):
        PolymerEntity.model_validate({"entity_poly": {"rcsb_mutation_count": value}})


def test_valid_numeric_boundary_values():
    """Test that the exact boundaries for quality and refinement metrics are accepted."""
    row = LigandValidationScore(
        RSCC=-1,
        RSR=0,
        average_occupancy=1,
        completeness=0,
        intermolecular_clashes=0,
        ranking_model_fit=0,
        ranking_model_geometry=1,
    )
    assert (row.rscc, row.average_occupancy, row.completeness) == (-1, 1, 0)
    e = RCSBEntry.model_validate(
        {
            "refine": [{"ls_R_factor_R_work": 0, "ls_R_factor_R_free": 1}],
            "pdbx_vrpt_summary_geometry": [{"percent_ramachandran_outliers": 100}],
        }
    )
    assert e.refine[0].r_work == 0 and e.refine[0].r_free == 1
    assert e.pdbx_geometry_summary[0].percent_ramachandran_outliers == 100


@pytest.mark.parametrize(
    "rows",
    [
        {},
        [42],
        [{"neighbor_flag": "Q"}],
        [{"binding_assay_value": "6"}],
        [{"pubmed_ids": [True]}],
    ],
)
def test_invalid_cofactor_rows(rows):
    """Test that malformed cofactor rows raise a validation error."""
    with pytest.raises(ValidationError):
        PolymerEntity.model_validate({"rcsb_target_cofactors": rows})


def test_conflicting_field_aliases(rcsb_entry_payload):
    """Test that conflicting values supplied through a field name and its alias are
    rejected.
    """
    with pytest.raises(ValidationError):
        RCSBEntry.model_validate({**rcsb_entry_payload, "pdb_id": "1ABC"})


@pytest.mark.parametrize(
    "payload, smiles, stereo, inchikey",
    [
        (None, M3A_SMILES, M3A_SMILES, M3A_INCHIKEY),
        (
            {"rcsb_chem_comp_descriptor": {"SMILES": "CCO", "SMILES_stereo": "CC[OH]"}},
            "CCO",
            "CC[OH]",
            None,
        ),
        (
            {
                "pdbx_chem_comp_descriptor": [
                    {"type": "SMILES_CANONICAL", "descriptor": "CCO"},
                    {"type": "InChIKey", "descriptor": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"},
                ]
            },
            "CCO",
            None,
            "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        ),
        ({}, None, None, None),
    ],
)
def test_chemical_descriptor_extraction(
    payload,
    smiles,
    stereo,
    inchikey,
    rcsb_full_chem_payload,
):
    """Test that SMILES and InChIKey are extracted from supported descriptor fields."""
    chem = ChemComp.model_validate(
        rcsb_full_chem_payload if payload is None else payload
    )
    assert RCSBClient.extract_smiles(chem) == {
        "smiles": smiles,
        "stereo_smiles": stereo,
        "inchikey": inchikey,
    }
    assert RCSBClient.extract_inchikey(chem) == inchikey


def test_nonpolymer_instance_identifiers_and_scores(rcsb_full_instance_payload):
    """Test that nonpolymer instance identifiers and validation score aliases are
    parsed correctly.
    """
    instance = NonpolymerEntityInstance.model_validate(rcsb_full_instance_payload)
    ids = instance.identifiers
    assert (ids.asym_id, ids.auth_asym_id, ids.auth_seq_id, ids.comp_id) == (
        "aB",
        "A",
        "901",
        "M3A",
    )
    (score,) = instance.validation_scores
    expected = {
        "rscc": 0.91,
        "rsr": 0.12,
        "completeness": 1,
        "average_occupancy": 1,
        "bonds_rmsz": 0.9,
        "angles_rmsz": 1.1,
        "bond_outliers": 1,
        "angle_outliers": 2,
        "ranking_model_fit": 0.55,
        "ranking_model_geometry": 0.6,
    }
    assert score.model_dump(include=set(expected)) == expected
    assert NonpolymerEntityInstance().identifiers.asym_id is None
    assert NonpolymerEntityInstance().validation_scores is None


def test_instance_model_round_trip(rcsb_instance_payload):
    """Test that unknown fields and all validation rows survive a model round trip."""
    payload = rcsb_instance_payload
    payload["future_category"] = {"rows": [0, False, None, "x"]}
    rows = [
        {"RSCC": 0.9, "future_field": {"a": [1, 2]}},
        {"RSCC": -0.1, "average_occupancy": 0},
    ]
    payload["rcsb_nonpolymer_instance_validation_score"] = rows
    record = NonpolymerEntityInstance.from_response(payload, expected_id="6OAV.aB")
    dumped = record.model_dump(by_alias=True, exclude_unset=True)
    assert dumped == payload
    assert len(record.validation_scores) == 2


@pytest.mark.parametrize(
    "field", ["exptl", "rcsb_entry_info", "rcsb_entry_container_identifiers"]
)
def test_entry_requires_response_blocks(field, rcsb_entry_payload):
    """Test that entry responses must contain the required data blocks."""
    payload = rcsb_entry_payload
    del payload[field]
    with pytest.raises(ValueError, match="Entry missing"):
        RCSBEntry.from_response(payload, expected_id="6OAV")


@pytest.mark.parametrize(
    "field",
    [
        "mutations_count",
        "nonpolymer_names",
        "ligand_smiles",
        "ligand_identifiers",
        "ligand_quality",
        "binding_affinities",
        "polymer_records",
        "nonpolymer_records",
        "enriched_fields",
    ],
)
def test_entry_response_rejects_enrichment_fields(field, rcsb_entry_payload):
    """Test that an API entry response cannot supply client-only enrichment fields."""
    payload = {**rcsb_entry_payload, field: {}}
    with pytest.raises(ValueError, match="client-only"):
        RCSBEntry.from_response(payload, expected_id="6OAV")


def test_enrichment_groups_and_dependencies():
    """Test that shared endpoints use aliases and dependencies are resolved once."""
    assert Enrichment.POLYMER_RECORDS is Enrichment.MUTATIONS
    assert Enrichment.NONPOLYMER_RECORDS is Enrichment.LIGAND_NAMES
    assert Enrichment.LIGAND_SMILES is Enrichment.LIGAND_IDENTIFIERS
    assert Enrichment.LIGAND_SMILES is Enrichment.LIGAND_CHEMISTRY
    assert Enrichment.resolve(Enrichment.LIGAND_SMILES) == (
        Enrichment.LIGAND_NAMES | Enrichment.LIGAND_CHEMISTRY
    )
    assert Enrichment.resolve(Enrichment.LIGAND_QUALITY) == (
        Enrichment.LIGAND_NAMES | Enrichment.LIGAND_QUALITY
    )
    assert Enrichment.resolve(Enrichment.BINDING_AFFINITIES) == (
        Enrichment.MUTATIONS | Enrichment.LIGAND_NAMES | Enrichment.BINDING_AFFINITIES
    )
    assert Enrichment.resolve(Enrichment.ALL) == Enrichment.ALL
    assert Enrichment.resolve(Enrichment.NONE) == Enrichment.NONE
    with pytest.raises(ValueError):
        Enrichment(Enrichment.ALL.value + 1)


def test_enrichment_fields_serialization(rcsb_entry_payload):
    """Test that completed enrichment flags survive Python and JSON round trips."""
    entry = RCSBEntry.model_validate(rcsb_entry_payload)
    assert entry.enriched_fields == Enrichment.NONE
    entry.enriched_fields = Enrichment.resolve(Enrichment.BINDING_AFFINITIES)
    assert RCSBEntry.model_validate(entry.model_dump()).enriched_fields == (
        entry.enriched_fields
    )
    assert RCSBEntry.model_validate_json(entry.model_dump_json()).enriched_fields == (
        entry.enriched_fields
    )
    with pytest.raises(ValidationError):
        entry.enriched_fields = 0  # type: ignore[assignment]


@pytest.mark.parametrize("value", [0, Enrichment.ALL.value, None])
def test_entry_response_rejects_serialized_enrichment_flags(value, rcsb_entry_payload):
    """Test that even an empty or numeric flag cannot be supplied by the server."""
    with pytest.raises(ValueError, match="client-only"):
        RCSBEntry.from_response(
            {**rcsb_entry_payload, "enriched_fields": value}, expected_id=PDB
        )


def test_duplicate_entity_ids_across_categories(rcsb_entry_payload):
    """Test that an entity ID cannot belong to both polymer and nonpolymer categories."""
    payload = rcsb_entry_payload
    payload["rcsb_entry_container_identifiers"]["non_polymer_entity_ids"] = ["1"]
    with pytest.raises(ValueError, match="both polymer and nonpolymer"):
        RCSBEntry.from_response(payload, expected_id="6OAV")


def test_nonpolymer_absence_requires_evidence(rcsb_entry_without_ligands):
    """Test that missing nonpolymer data cannot be interpreted as an empty inventory."""
    payload = rcsb_entry_without_ligands
    del payload["rcsb_entry_info"]["nonpolymer_entity_count"]
    del payload["rcsb_entry_container_identifiers"]["non_polymer_entity_ids"]
    with pytest.raises(ValueError, match="Cannot establish nonpolymer"):
        RCSBEntry.from_response(payload, expected_id="6OAV")


@pytest.mark.parametrize("explicit_zero", [False, True])
def test_polymer_absence_requires_evidence(explicit_zero, rcsb_entry_payload):
    """Test that missing polymer IDs imply an empty inventory only with an explicit
    zero count.
    """
    payload = rcsb_entry_payload
    del payload["rcsb_entry_container_identifiers"]["polymer_entity_ids"]
    if explicit_zero:
        payload["rcsb_entry_info"]["deposited_polymer_entity_instance_count"] = 0
        assert (
            RCSBEntry.from_response(payload, expected_id="6OAV").entity_ids["polymer"]
            == []
        )
    else:
        with pytest.raises(ValueError, match="Cannot establish polymer"):
            RCSBEntry.from_response(payload, expected_id="6OAV")


@pytest.mark.parametrize("asym_ids", [[], ["aB", "aB"]])
def test_invalid_nonpolymer_instance_ids(asym_ids, rcsb_nonpolymer_payload):
    """Test that missing or duplicate nonpolymer instance IDs are rejected."""
    payload = rcsb_nonpolymer_payload
    payload["rcsb_nonpolymer_entity_container_identifiers"]["asym_ids"] = asym_ids
    with pytest.raises(ValueError, match="Missing or duplicate nonpolymer"):
        NonpolymerEntity.from_response(payload, expected_id="6OAV_2")


@pytest.mark.parametrize(
    "model, payload, expected, message",
    [
        (PolymerEntity, {"rcsb_id": "6OAV_1"}, "6OAV_1", "Missing entity_poly"),
        (
            NonpolymerEntity,
            {"rcsb_id": "6OAV_2"},
            "6OAV_2",
            "Missing nonpolymer component",
        ),
        (
            NonpolymerEntityInstance,
            {"rcsb_id": "6OAV.aB"},
            "6OAV.aB",
            "Missing ligand instance",
        ),
    ],
)
def test_entity_response_requires_data(model, payload, expected, message):
    """Test that each entity response contains its required endpoint-specific data."""
    with pytest.raises(ValueError, match=message):
        model.from_response(payload, expected_id=expected)


@pytest.mark.parametrize("ids", [[], ["2", "3"]])
def test_nonpolymer_inventory_validation(ids, rcsb_entry_payload):
    """Test that nonpolymer counts and IDs must agree and inconsistent local data is
    unknown.
    """
    payload = rcsb_entry_payload
    payload["rcsb_entry_container_identifiers"]["non_polymer_entity_ids"] = ids
    with pytest.raises(ValueError, match="Nonpolymer count disagrees"):
        RCSBEntry.from_response(payload, expected_id="6OAV")
    assert RCSBEntry.model_validate(payload).has_ligands is None


@pytest.mark.parametrize(
    "count, ids, valid",
    [
        (0, ["1"], False),
        (1, ["1", "3"], False),
        (2, [], False),
        (2, ["1"], True),
        (0, [], True),
    ],
)
def test_polymer_inventory_validation(
    count,
    ids,
    valid,
    rcsb_entry_payload,
    rcsb_patch,
):
    """Test that polymer instance counts and entity IDs describe a consistent
    inventory.
    """
    payload = rcsb_patch(
        rcsb_entry_payload,
        "rcsb_entry_info",
        deposited_polymer_entity_instance_count=count,
    )
    payload = rcsb_patch(payload, ENTRY_IDS, polymer_entity_ids=ids)
    if valid:
        assert (
            RCSBEntry.from_response(payload, expected_id=PDB).entity_ids["polymer"]
            == ids
        )
    else:
        with pytest.raises(ValueError, match="Polymer instance count"):
            RCSBEntry.from_response(payload, expected_id=PDB)
