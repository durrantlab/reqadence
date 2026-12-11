# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence


"""Pydantic models for RCSB entry payloads."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from enum import Flag, auto
from typing import Annotated, ClassVar, Literal, Self, cast, override

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    model_validator,
)

type Count = Annotated[int, Field(strict=True, ge=0)]
"""A non-negative integer representing a discrete count."""


type NonNegativeFloat = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
"""A floating-point value greater than or equal to zero."""


type PositiveFloat = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
"""A floating-point value strictly greater than zero."""


type Fraction = Annotated[float, Field(strict=True, ge=0, le=1)]
"""A fractional value between 0 and 1, inclusive."""


type Percentage = Annotated[float, Field(strict=True, ge=0, le=100)]
"""A percentage value between 0 and 100, inclusive."""


type Correlation = Annotated[float, Field(strict=True, ge=-1, le=1)]
"""A correlation coefficient between -1 and 1, inclusive."""


type FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
type NonEmptyString = Annotated[str, Field(strict=True, min_length=1, pattern=r"\S")]
type EntityID = Annotated[str, Field(strict=True, pattern=r"^[1-9][0-9]*$")]
type AsymID = Annotated[str, Field(strict=True, pattern=r"^[A-Za-z0-9]+$")]
type CompID = Annotated[str, Field(strict=True, pattern=r"^[A-Z0-9]+$")]
type AssayType = Literal["pAC50", "pEC50", "pIC50", "pKd", "pKi"]
type MutationCounts = dict[EntityID, Count | None]
_ENTITY_IDS = TypeAdapter(list[EntityID])
_MUTATION_COUNTS = TypeAdapter(MutationCounts)


def _pmid(value: object) -> object:
    # Explicit, lossless conversion for documented legacy numeric strings.
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value):
        return int(value)
    return value


type PubMedID = Annotated[int, BeforeValidator(_pmid), Field(strict=True, gt=0)]


def normalize_identity(value: str) -> str:
    """Normalize record IDs while preserving case-sensitive instance suffixes."""
    head, sep, tail = value.partition(".")
    head = head.upper()
    if re.fullmatch(r"PDB_0000[0-9][A-Z0-9]{3}(?:_[0-9]+)?", head):
        head = head[8:]
    return head + sep + tail


def _check_identity(actual: str | None, expected: str, field: str) -> None:
    if actual is not None and normalize_identity(actual) != normalize_identity(
        expected
    ):
        raise ValueError(f"{field} identity {actual!r} does not match {expected!r}")


class RCSBModel(BaseModel):
    """Base model for RCSB API records."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=False,
        strict=True,
        validate_default=True,
        validate_assignment=True,
        allow_inf_nan=False,
        extra="allow",
    )

    @model_validator(mode="before")
    @classmethod
    def _no_alias_conflict(cls, data: object) -> object:
        if not isinstance(data, Mapping):
            return data
        mapping = cast(Mapping[object, object], data)
        for name, field in cls.model_fields.items():
            alias = field.alias
            if alias and alias != name and alias in mapping and name in mapping:
                raise ValueError(f"Both {alias!r} and {name!r} supplied")
        return mapping

    @classmethod
    def from_response(cls, data: object, *, expected_id: str) -> Self:
        """Validate a REST record, including its requested identity and required blocks."""
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        payload = cast(dict[object, object], data)
        record = cls.model_validate(payload)
        identity = payload.get("rcsb_id")
        if not isinstance(identity, str):
            raise ValueError(f"Missing or invalid response identity: {identity!r}")
        _check_identity(identity, expected_id, "Response")
        record._validate_response(expected_id)
        return record

    def _validate_response(self, _expected_id: str, /) -> None:
        """Endpoint-specific invariants are implemented by concrete models."""


class _EntryInfo(RCSBModel):
    """Container for entry info."""

    resolution: list[PositiveFloat] | None = Field(
        default=None,
        alias="resolution_combined",
        description="Combined resolution in Å, or None if not reported.",
    )

    covalent_bond_count: Count | None = Field(
        default=None,
        alias="inter_mol_covalent_bond_count",
        description="Number of inter-molecular covalent bonds in the entry.",
    )

    disulfide_bond_count: Count | None = None
    """Number of disulfide bonds in the entry."""

    metalic_bond_count: Count | None = Field(
        default=None,
        alias="inter_mol_metalic_bond_count",
        description="Number of inter-molecular metal coordination bonds in the entry.",
    )

    nonpolymer_entity_count: Count | None = None
    """Number of non-polymer entities (ligands, cofactors, etc.) in the entry."""

    polymer_instance_count: Count | None = Field(
        default=None,
        alias="deposited_polymer_entity_instance_count",
        description="Number of polymer entity instances (chains) deposited in the model.",
    )

    unmodeled_polymer_monomer_count: Count | None = Field(
        default=None,
        alias="deposited_unmodeled_polymer_monomer_count",
        description="Number of polymer residues in the sequence that are missing from the coordinates.",
    )

    hydrogen_atom_count: Count | None = Field(
        default=None,
        alias="deposited_hydrogen_atom_count",
        description="Number of hydrogen atoms deposited (usually 0 for X-ray structures).",
    )


class _Refine(RCSBModel):
    """Container for refinement info."""

    r_work: Fraction | None = Field(
        default=None,
        alias="ls_R_factor_R_work",
        description="Depositor-reported R-work from refinement (X-ray only).",
    )
    r_free: Fraction | None = Field(
        default=None,
        alias="ls_R_factor_R_free",
        description="Depositor-reported R-free from refinement (X-ray only).",
    )

    fo_to_fc_correlation: Correlation | None = Field(
        default=None,
        alias="correlation_coeff_Fo_to_Fc",
        description="Depositor-reported correlation between observed and model-calculated structure factors.",
    )

    fo_to_fc_correlation_free: Correlation | None = Field(
        default=None,
        alias="correlation_coeff_Fo_to_Fc_free",
        description="Depositor-reported Fo-Fc correlation for the free (test) set of reflections.",
    )


class _Exptl(RCSBModel):
    """Container for experimental method info."""

    method: NonEmptyString
    """Experimental method used to determine the structure (e.g. ``X-RAY DIFFRACTION``)."""


class _Geometry(RCSBModel):
    """Container for geometry validation info."""

    clashscore: NonNegativeFloat | None = None
    """MolProbity all-atom clashscore from validation report, or None if unavailable."""

    percent_ramachandran_outliers: Percentage | None = None
    """Percentage of residues that are Ramachandran outliers."""

    percent_rotamer_outliers: Percentage | None = None
    """Percentage of side chains that are rotamer outliers."""

    bonds_rmsz: NonNegativeFloat | None = Field(default=None, alias="bonds_RMSZ")
    """Root Mean Square Z-score (RMSZ) for deviations in covalent bond lengths compared to standard ideal chemical geometry."""

    angles_rmsz: NonNegativeFloat | None = Field(default=None, alias="angles_RMSZ")
    """Overall root-mean-square Z-score (RMSZ) of all standard covalent bond angles in a macromolecular model."""


class _Diffraction(RCSBModel):
    """Container for diffraction data."""

    wilson_b: FiniteFloat | None = Field(
        default=None,
        alias="Wilson_B_estimate",
        description="Wilson B-factor estimate in Å² (X-ray only).",
    )
    dcc_r_free: Fraction | None = Field(
        default=None,
        alias="DCC_Rfree",
        description="R-free recalculated independently by the wwPDB validation pipeline.",
    )

    dcc_r_work: Fraction | None = Field(
        default=None,
        alias="DCC_R",
        description="R-work recalculated independently by the wwPDB validation pipeline.",
    )

    fo_fc_correlation: Correlation | None = Field(
        default=None,
        alias="Fo_Fc_correlation",
        description="Fo-Fc correlation recalculated independently by the wwPDB validation pipeline.",
    )
    rsrz_outliers_percent: Percentage | None = Field(
        default=None,
        alias="percent_RSRZ_outliers",
        description="Percentage of residues with poor fit to density (RSRZ > 2).",
    )
    data_completeness: Percentage | None = None
    """Completeness of the diffraction data, in percent."""

    data_anisotropy: FiniteFloat | None = None
    """Anisotropy of the diffraction data (0 = isotropic): the directional spread of Wilson B-factors along the crystal's principal axes."""


class _ContainerIdentifiers(RCSBModel):
    """Container for polymer and non-polymer entity IDs."""

    entry_id: NonEmptyString | None = None

    polymer_entity_ids: list[EntityID] = Field(
        default_factory=list,
        description="Identifiers for polymer entities in the entry.",
    )
    non_polymer_entity_ids: list[EntityID] = Field(
        default_factory=list,
        description="Identifiers for non-polymer entities (ligands, cofactors, etc.).",
    )


class _ExptlCrystalGrow(RCSBModel):
    """Container for crystallization conditions."""

    method: str | None = None
    """Crystallization method (e.g. ``VAPOR DIFFUSION, HANGING DROP``)."""

    ph: FiniteFloat | None = Field(
        default=None, alias="pH", description="Crystallization pH, if reported."
    )
    temp: PositiveFloat | None = None
    """Crystallization temperature, in K."""

    pdbx_details: str | None = None
    """Free-text crystallization details (buffer, precipitant, additives)."""


class _PrimaryCitation(RCSBModel):
    """Container for the primary citation identifiers."""

    pubmed_id: PubMedID | None = Field(
        default=None,
        alias="pdbx_database_id_PubMed",
        description="Pu bMed ID of the primary citation.",
    )
    doi: str | None = Field(
        default=None,
        alias="pdbx_database_id_DOI",
        description="DOI of the primary citation.",
    )
    year: Count | None = None
    """Year of publication of the primary citation, or None if unpublished."""


class ChemCompRelated(RCSBModel):
    """Container to store one row of ``rcsb_chem_comp_related`` in the chemcomp calls."""

    resource_name: NonEmptyString
    """Name of the external resource (e.g. ``PubChem``, ``ChEMBL``)."""

    accession: NonEmptyString = Field(
        alias="resource_accession_code",
        description="Identifier of the compound in that resource (e.g. ``CHEMBL3264995``).",
    )

    mapping_method: str | None = Field(
        default=None,
        alias="related_mapping_method",
        description="How the cross-reference was determined (e.g. ``matching InChIKey in PubChem``).",
    )


class LigandValidationScore(RCSBModel):
    """One row of ``rcsb_nonpolymer_instance_validation_score`` (ligand fit and geometry)."""

    rscc: Correlation | None = Field(
        default=None,
        alias="RSCC",
        description="Real-space correlation coefficient (-1 to 1); above 0.9 indicates a good fit to density.",
    )
    rsr: NonNegativeFloat | None = Field(
        default=None,
        alias="RSR",
        description="Real-space R factor; lower is better.",
    )
    completeness: Fraction | None = None
    """Fraction of ligand atoms that were modeled (1 = all atoms present)."""

    average_occupancy: Fraction | None = None
    """Mean occupancy of the ligand atoms."""

    intermolecular_clashes: Count | None = None
    """Number of clashes between the ligand and its surroundings."""

    stereo_outliers: Count | None = None
    """Number of chirality outliers."""

    bond_outliers: Count | None = Field(
        default=None,
        alias="mogul_bond_outliers",
        description="Number of bond lengths flagged as unusual.",
    )
    angle_outliers: Count | None = Field(
        default=None,
        alias="mogul_angle_outliers",
        description="Number of bond angles flagged as unusual.",
    )
    bonds_rmsz: NonNegativeFloat | None = Field(
        default=None,
        alias="mogul_bonds_RMSZ",
        description="RMS Z-score of ligand bond lengths against Mogul.",
    )
    angles_rmsz: NonNegativeFloat | None = Field(
        default=None,
        alias="mogul_angles_RMSZ",
        description="RMS Z-score of ligand bond angles against Mogul.",
    )
    ranking_model_fit: Fraction | None = None
    """Percentile rank (0-1) of the ligand's fit to density among PDB ligands; higher is better."""

    ranking_model_geometry: Fraction | None = None
    """Percentile rank (0-1) of the ligand's geometry among PDB ligands; higher is better."""

    is_subject_of_investigation: Literal["Y", "N"] | None = None
    """``Y`` if the ligand is the focus of the study rather than an additive."""

    type: str | None = None
    """Scoring scheme (e.g. ``RCSB_LIGAND_QUALITY_SCORE_2021``)."""


class _NonpolymerInstanceIdentifiers(RCSBModel):
    """Identifiers of a non-polymer entity instance."""

    entry_id: NonEmptyString | None = None

    asym_id: AsymID | None = None
    """Instance (label_asym_id) ID used by the API, e.g. ``B``."""

    auth_asym_id: str | None = None
    """Author chain ID shown in viewers and papers, e.g. ``A``."""

    auth_seq_id: str | None = None
    """Author residue number of the ligand, e.g. ``701``."""

    comp_id: CompID | None = None
    """Chemical component ID of the ligand."""

    entity_id: EntityID | None = None
    """Non-polymer entity ID the instance belongs to."""


class NonpolymerEntityInstance(RCSBModel):
    """A parsed RCSB non-polymer entity instance record (ligand validation data)."""

    identifiers: _NonpolymerInstanceIdentifiers = Field(
        default_factory=_NonpolymerInstanceIdentifiers,
        alias="rcsb_nonpolymer_entity_instance_container_identifiers",
        description="Identifiers of this ligand instance.",
    )
    validation_scores: list[LigandValidationScore] | None = Field(
        default=None,
        alias="rcsb_nonpolymer_instance_validation_score",
        description="Validation rows; more than one if the ligand has alternate conformations.",
    )

    @override
    def _validate_response(self, expected_id: str) -> None:
        ids = self.identifiers
        if not ids.asym_id or not ids.comp_id or not ids.entity_id:
            raise ValueError("Missing ligand instance identifiers")
        entry_id, _, asym_id = expected_id.rpartition(".")
        _check_identity(ids.entry_id, entry_id, "Instance entry_id")
        if ids.asym_id != asym_id:
            raise ValueError("Instance label_asym_id disagrees with requested ID")


class BindingAffinity(RCSBModel):
    """A binding value for a ligand bound in the structure, from ``rcsb_target_cofactors``."""

    comp_id: CompID | None = None
    """Chemical component ID of the ligand the value was measured for."""

    value: FiniteFloat
    """Assay value on the negative log10 molar scale (e.g. 8.4 is about 4 nM)."""

    value_type: AssayType
    """Measurement type: ``pAC50``, ``pEC50``, ``pIC50``, ``pKd`` or ``pKi``."""

    source: str = ""
    source_record: TargetCofactor | None = None
    """Resource that provided the value: ``ChEMBL``, ``DrugBank`` or ``Pharos``."""

    @property
    def value_nm(self) -> float:
        """The value converted back to nanomolar (10 ** (9 - value))."""
        try:
            result = math.pow(10.0, 9 - self.value)
        except OverflowError as exc:
            raise ValueError("Affinity cannot be represented in nM") from exc
        if not math.isfinite(result) or result == 0:
            raise ValueError("Affinity cannot be represented in nM")
        return result


class _ChemCompDescriptor(RCSBModel):
    """Primary SMILES descriptor block from a chemical component record."""

    smiles: str | None = Field(
        default=None,
        alias="SMILES",
        description="Canonical SMILES string for the chemical component.",
    )
    smiles_stereo: str | None = Field(
        default=None,
        alias="SMILES_stereo",
        description="Stereochemistry-aware SMILES, if reported.",
    )
    inchikey: str | None = Field(
        default=None,
        alias="InChIKey",
        description="Standard InChIKey for the chemical component.",
    )


class _PdbxChemCompDescriptor(RCSBModel):
    """One row of the fallback pdbx_chem_comp_descriptor list."""

    type: NonEmptyString
    """Descriptor type (e.g. ``SMILES_CANONICAL``)."""

    descriptor: NonEmptyString
    """The descriptor string itself (e.g. a SMILES when ``type`` is a SMILES variant)."""


class _ChemCompIdentity(RCSBModel):
    id: CompID | None = None


class ChemComp(RCSBModel):
    """A parsed RCSB chemical component record."""

    chem_comp: _ChemCompIdentity | None = None

    rcsb_chem_comp_descriptor: _ChemCompDescriptor | None = Field(
        default=None,
        description="Primary descriptor block; preferred SMILES source.",
    )
    pdbx_chem_comp_descriptor: list[_PdbxChemCompDescriptor] = Field(
        default_factory=list,
        description="Fallback descriptor rows used when the primary block lacks SMILES.",
    )
    rcsb_chem_comp_related: list[ChemCompRelated] = Field(
        default_factory=list,
        description="Cross-references to external resources (PubChem, ChEMBL, Pharos, ...).",
    )

    @override
    def _validate_response(self, expected_id: str) -> None:
        if self.chem_comp is not None:
            _check_identity(self.chem_comp.id, expected_id, "chem_comp.id")
        if not (
            (self.chem_comp is not None and self.chem_comp.id is not None)
            or self.rcsb_chem_comp_descriptor is not None
            or self.pdbx_chem_comp_descriptor
            or self.rcsb_chem_comp_related
        ):
            raise ValueError("Missing chemical component data")


class Enrichment(Flag):
    """Options for enriching RCSB entry records.

    Options that use the same records are grouped together. Use bitwise OR to
    combine options. Dependencies are included automatically by the client.
    """

    NONE = 0
    """Do not fetch any enrichment records."""

    MUTATIONS = auto()
    """Mutation counts and the corresponding polymer entity records."""

    LIGAND_NAMES = auto()
    """Chemical component IDs and the corresponding nonpolymer entity records."""

    LIGAND_CHEMISTRY = auto()
    """SMILES, stereo SMILES, InChIKey, and complete chemical component records."""

    LIGAND_QUALITY = auto()
    """Validation data for individual nonpolymer entity instances."""

    BINDING_AFFINITIES = auto()
    """Publication-matched candidate binding values for the entry's ligands."""

    # Aliases for outputs retrieved from the same endpoint.
    POLYMER_RECORDS = MUTATIONS
    NONPOLYMER_RECORDS = LIGAND_NAMES
    LIGAND_SMILES = LIGAND_CHEMISTRY
    LIGAND_IDENTIFIERS = LIGAND_CHEMISTRY

    ALL = (
        MUTATIONS
        | LIGAND_NAMES
        | LIGAND_CHEMISTRY
        | LIGAND_QUALITY
        | BINDING_AFFINITIES
    )
    """All available enrichment options (the default)."""

    @classmethod
    def resolve(cls, fields: Enrichment) -> Enrichment:
        """Include the options required by the requested enrichment.

        Args:
            fields: The requested enrichment options.

        Returns:
            The requested options and their dependencies.

        Raises:
            TypeError: If fields is not an Enrichment value.
        """
        if not isinstance(fields, cls):
            raise TypeError("fields must be an Enrichment value")
        if fields & cls.BINDING_AFFINITIES:
            fields |= cls.MUTATIONS | cls.LIGAND_NAMES
        if fields & (cls.LIGAND_CHEMISTRY | cls.LIGAND_QUALITY):
            fields |= cls.LIGAND_NAMES
        return fields


class RCSBEntry(RCSBModel):
    """A parsed RCSB entry record."""

    ENRICHMENT_FIELDS: ClassVar[tuple[str, ...]] = (
        "mutations_count",
        "nonpolymer_names",
        "ligand_smiles",
        "ligand_identifiers",
        "ligand_quality",
        "binding_affinities",
        "polymer_records",
        "nonpolymer_records",
        "enriched_fields",
    )

    pdb_id: str = Field(
        default="", alias="rcsb_id", description="The PDB ID of the entry."
    )
    rcsb_entry_info: _EntryInfo = Field(
        default_factory=_EntryInfo, description="Container for entry info."
    )
    refine: list[_Refine] | None = None
    """Container for refinement info (X-ray only)."""

    exptl: list[_Exptl] = Field(
        default_factory=list, description="Container for experimental method info."
    )
    pdbx_geometry_summary: list[_Geometry] | None = Field(
        default=None,
        alias="pdbx_vrpt_summary_geometry",
        description="Container for geometry validation info.",
    )
    pdbx_diffraction_summary: list[_Diffraction] | None = Field(
        default=None,
        alias="pdbx_vrpt_summary_diffraction",
        description="Container for diffraction data.",
    )
    rcsb_entry_container_identifiers: _ContainerIdentifiers = Field(
        default_factory=_ContainerIdentifiers,
        description="Container for polymer and non-polymer entity IDs.",
    )
    exptl_crystal_grow: list[_ExptlCrystalGrow] | None = None
    """Container for crystallization conditions (X-ray only)."""

    rcsb_primary_citation: _PrimaryCitation | None = None
    """Container for the primary citation identifiers."""

    mutations_count: MutationCounts | None = None
    """Count of reported mutations per polymer entity, or None if not reported."""

    nonpolymer_names: dict[EntityID, CompID] | None = None
    """Mapping of non-polymer entity IDs to their names, or None if not reported."""

    ligand_smiles: dict[CompID, dict[str, str | None]] | None = None
    """Chemical descriptors per chemical component ID (``smiles``, ``stereo_smiles``, and ``inchikey``)."""

    ligand_identifiers: dict[CompID, ChemComp] | None = None
    """Chemical component records (InChIKey, SMILES, PubChem/ChEMBL cross-references), keyed by chemical component ID."""

    ligand_quality: dict[EntityID, list[NonpolymerEntityInstance]] | None = None
    """Validation data for each ligand instance, keyed by non-polymer entity ID."""

    binding_affinities: dict[EntityID, list[BindingAffinity] | None] | None = None
    """Candidate binding values for bound ligands, keyed by polymer entity ID."""

    polymer_records: dict[EntityID, PolymerEntity] | None = None
    """Validated polymer entity records, keyed by entity ID."""

    nonpolymer_records: dict[EntityID, NonpolymerEntity] | None = None
    """Validated nonpolymer entity records, keyed by entity ID."""

    enriched_fields: Enrichment = Enrichment.NONE
    """Completed enrichment options, including dependencies and unavailable data."""

    @classmethod
    @override
    def from_response(cls, data: object, *, expected_id: str) -> Self:
        """Validate an entry response without accepting client-only enrichment data."""
        if not isinstance(data, dict):
            return super().from_response(data, expected_id=expected_id)

        payload = cast(dict[object, object], data)
        if set(cls.ENRICHMENT_FIELDS).intersection(payload):
            raise ValueError("Wire entry contains client-only enrichment fields")

        return super().from_response(payload, expected_id=expected_id)

    @override
    def _validate_response(self, expected_id: str) -> None:
        required = {
            "pdb_id",
            "rcsb_entry_info",
            "exptl",
            "rcsb_entry_container_identifiers",
        }
        if not required <= self.model_fields_set or not self.exptl:
            raise ValueError(
                "Entry missing identity, entry info, experimental method or identifiers"
            )
        _check_identity(
            self.rcsb_entry_container_identifiers.entry_id,
            expected_id,
            "Nested entry_id",
        )
        _ = self.require_entity_ids("polymer")
        _ = self.require_entity_ids("nonpolymer")

    def require_entity_ids(self, kind: Literal["polymer", "nonpolymer"]) -> list[str]:
        """Return a known, internally consistent inventory (including explicit zero)."""
        polymer_ids = _ENTITY_IDS.validate_python(self.entity_ids["polymer"])
        nonpolymer_ids = _ENTITY_IDS.validate_python(self.entity_ids["nonpolymer"])
        ids = polymer_ids if kind == "polymer" else nonpolymer_ids
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate {kind} entity ID")
        if set(polymer_ids) & set(nonpolymer_ids):
            raise ValueError("Entity ID listed as both polymer and nonpolymer")
        info = self.rcsb_entry_info
        fields = self.rcsb_entry_container_identifiers.model_fields_set
        if kind == "polymer":
            count = info.polymer_instance_count
            if count is not None and (count < len(ids) or (count > 0 and not ids)):
                raise ValueError("Polymer instance count disagrees with entity IDs")
            known = "polymer_entity_ids" in fields
        else:
            count = info.nonpolymer_entity_count
            if count is not None and count != len(ids):
                raise ValueError("Nonpolymer count disagrees with entity IDs")
            known = "non_polymer_entity_ids" in fields
        if not ids and not known and count != 0:
            raise ValueError(f"Cannot establish {kind} presence or absence")
        return list(ids)

    @property
    def is_xray(self) -> bool:
        """True if the experimental method is X-ray diffraction."""
        return any("X-RAY" in e.method.upper() for e in self.exptl)

    @property
    def resolution(self) -> float | None:
        """Combined resolution in Å, or None if not reported."""
        res = self.rcsb_entry_info.resolution
        return float(res[0]) if res else None

    @property
    def r_factors(self) -> dict[str, float] | None:
        """R-work and R-free from refinement (X-ray only), else None."""
        if not self.is_xray or not self.refine:
            return None
        r_work = self.refine[0].r_work
        r_free = self.refine[0].r_free
        if r_work is None or r_free is None:
            return None
        return {"r_work": r_work, "r_free": r_free}

    @property
    def clashscore(self) -> float | None:
        """MolProbity clashscore, or None if no validation report."""
        if not self.pdbx_geometry_summary:
            return None
        return self.pdbx_geometry_summary[0].clashscore

    @property
    def wilson_b(self) -> float | None:
        """Wilson B-factor estimate in Å² (X-ray only), else None."""
        if not self.is_xray or not self.pdbx_diffraction_summary:
            return None
        return self.pdbx_diffraction_summary[0].wilson_b

    @property
    def has_covalent_bonds(self) -> bool | None:
        """True if the entry reports any inter-molecular covalent bonds."""
        count = self.rcsb_entry_info.covalent_bond_count
        return None if count is None else count > 0

    @property
    def has_ligands(self) -> bool | None:
        """True if the entry has any non-polymer entities."""
        count = self.rcsb_entry_info.nonpolymer_entity_count
        container = self.rcsb_entry_container_identifiers
        if (
            container.non_polymer_entity_ids
            or "non_polymer_entity_ids" in container.model_fields_set
        ):
            try:
                return bool(self.require_entity_ids("nonpolymer"))
            except ValueError:
                return None
        return None if count is None else count > 0

    @property
    def has_mutations(self) -> bool | None:
        """True if any polymer entity has reported mutations."""
        counts = self.mutations_count
        if counts is None:
            return None
        try:
            ids = set(self.require_entity_ids("polymer"))
            counts = _MUTATION_COUNTS.validate_python(counts)
        except ValueError:
            return None
        if not set(counts) <= ids:
            return None
        if any(count is not None and count > 0 for count in counts.values()):
            return True
        if set(counts) != ids or any(count is None for count in counts.values()):
            return None
        return False

    @property
    def entity_ids(self) -> dict[str, list[str]]:
        """Polymer and non-polymer entity IDs from the entry record."""
        ids = self.rcsb_entry_container_identifiers
        return {
            "polymer": ids.polymer_entity_ids,
            "nonpolymer": ids.non_polymer_entity_ids,
        }

    @property
    def quality_metrics(self) -> dict[str, float | None]:
        """Global structure-quality metrics in one flat dictionary.

        X-ray-only metrics are None for other methods; geometry metrics are
        None if the entry has no wwPDB validation report.
        """
        refine = self.refine[0] if self.is_xray and self.refine else None
        diffraction = (
            self.pdbx_diffraction_summary[0]
            if self.is_xray and self.pdbx_diffraction_summary
            else None
        )
        geometry = self.pdbx_geometry_summary[0] if self.pdbx_geometry_summary else None
        r_work = refine.r_work if refine else None
        r_free = refine.r_free if refine else None
        return {
            "resolution": self.resolution,
            "r_work": r_work,
            "r_free": r_free,
            "r_free_gap": (
                round(r_free - r_work, 4)
                if r_work is not None and r_free is not None
                else None
            ),
            "dcc_r_work": diffraction.dcc_r_work if diffraction else None,
            "dcc_r_free": diffraction.dcc_r_free if diffraction else None,
            "fo_to_fc_correlation": refine.fo_to_fc_correlation if refine else None,
            "fo_to_fc_correlation_free": (
                refine.fo_to_fc_correlation_free if refine else None
            ),
            "fo_fc_correlation": diffraction.fo_fc_correlation if diffraction else None,
            "rsrz_outliers_percent": (
                diffraction.rsrz_outliers_percent if diffraction else None
            ),
            "wilson_b": self.wilson_b,
            "data_completeness": diffraction.data_completeness if diffraction else None,
            "data_anisotropy": diffraction.data_anisotropy if diffraction else None,
            "clashscore": self.clashscore,
            "ramachandran_outliers_percent": (
                geometry.percent_ramachandran_outliers if geometry else None
            ),
            "rotamer_outliers_percent": (
                geometry.percent_rotamer_outliers if geometry else None
            ),
            "bonds_rmsz": geometry.bonds_rmsz if geometry else None,
            "angles_rmsz": geometry.angles_rmsz if geometry else None,
        }

    @property
    def experimental_conditions(self) -> dict[str, str | float | None]:
        """Crystallization conditions (X-ray only)."""
        grow = (
            self.exptl_crystal_grow[0]
            if self.is_xray and self.exptl_crystal_grow
            else None
        )
        return {
            "crystal_growth_method": grow.method if grow else None,
            "crystal_growth_ph": grow.ph if grow else None,
            "crystal_growth_temp_k": grow.temp if grow else None,
            "crystal_growth_details": grow.pdbx_details if grow else None,
        }


class _EntityPoly(RCSBModel):
    """Polymer-entity sub-block carrying the mutation count."""

    rcsb_mutation_count: Count | None = None
    """Number of reported mutations for this polymer entity."""

    aa_sequence: str | None = Field(
        default=None,
        alias="pdbx_seq_one_letter_code",
        description="Amino acid sequence of the polymer entity, if reported.",
    )

    canonical_sequence: str | None = Field(
        default=None,
        alias="pdbx_seq_one_letter_code_can",
        description="Canonical amino acid sequence of the polymer entity, if reported.",
    )


class TargetCofactor(RCSBModel):
    """Container to store ``rcsb_target_cofactors`` rows of target-level activity data for compounds from polymer entities calls."""

    binding_assay_value: FiniteFloat | None = None
    """Assay value on the negative log10 molar scale."""

    binding_assay_value_type: AssayType | None = None
    """Measurement type: ``pAC50``, ``pEC50``, ``pIC50``, ``pKd`` or ``pKi``."""

    cofactor_chem_comp_id: CompID | None = None
    """Chemical component ID of the compound, if it exists in the PDB."""

    cofactor_resource_id: str | None = None
    """Identifier of the compound in the source resource (e.g. a ChEMBL ID)."""

    neighbor_flag: Literal["Y", "N"] | None = None
    """``Y`` if the compound is a structural neighbor of this target somewhere in
    the PDB. It does not mean the compound is in this entry."""

    pubmed_ids: list[PubMedID | None] | None = None
    """PubMed IDs of the publications the value was taken from."""

    resource_name: str | None = None
    """Resource that provided the value: ``ChEMBL``, ``DrugBank`` or ``Pharos``."""

    resource_version: str | None = None
    """Version of the resource that provided the value."""

    @property
    def is_neighbor(self) -> bool:
        """True if the compound is a structural neighbor of this target in the PDB (not necessarily in this entry)."""
        return self.neighbor_flag == "Y"


class _EntityIdentity(RCSBModel):
    entry_id: NonEmptyString | None = None
    entity_id: EntityID | None = None

    def check(self, expected_id: str) -> None:
        entry_id, _, entity_id = expected_id.rpartition("_")
        _check_identity(self.entry_id, entry_id, "Nested entry_id")
        _check_identity(self.entity_id, entity_id, "Nested entity_id")


class PolymerEntity(RCSBModel):
    """A parsed RCSB polymer-entity record."""

    entity_poly: _EntityPoly = Field(
        default_factory=_EntityPoly,
        description="Polymer-entity block holding the mutation count.",
    )

    rcsb_polymer_entity_container_identifiers: _EntityIdentity | None = None

    rcsb_target_cofactors: list[TargetCofactor] | None = None
    """Activity data for compounds measured against this entity's target."""

    @override
    def _validate_response(self, expected_id: str) -> None:
        if "entity_poly" not in self.model_fields_set:
            raise ValueError("Missing entity_poly block")
        if self.rcsb_polymer_entity_container_identifiers is not None:
            self.rcsb_polymer_entity_container_identifiers.check(expected_id)


class _PdbxEntityNonpoly(RCSBModel):
    """Non-polymer-entity sub-block carrying the component id."""

    comp_id: CompID | None = None
    """Chemical-component ID of the non-polymer entity, if reported."""


class _NonpolymerEntityContainerIdentifiers(_EntityIdentity):
    """Instance IDs belonging to a non-polymer entity."""

    asym_ids: list[AsymID] = Field(
        default_factory=list,
        description="Instance (label_asym_id) IDs used by the API, e.g. ['B'].",
    )
    auth_asym_ids: list[str] = Field(
        default_factory=list,
        description="Author chain IDs of the instances, e.g. ['A'].",
    )


class NonpolymerEntity(RCSBModel):
    """A parsed RCSB non-polymer-entity record."""

    pdbx_entity_nonpoly: _PdbxEntityNonpoly = Field(
        default_factory=_PdbxEntityNonpoly,
        description="Non-polymer-entity block holding the component id.",
    )
    rcsb_nonpolymer_entity_container_identifiers: _NonpolymerEntityContainerIdentifiers = Field(
        default_factory=_NonpolymerEntityContainerIdentifiers,
        description="Instance IDs used to fetch per-ligand validation data.",
    )

    @override
    def _validate_response(self, expected_id: str) -> None:
        self.rcsb_nonpolymer_entity_container_identifiers.check(expected_id)
        if not self.pdbx_entity_nonpoly.comp_id:
            raise ValueError("Missing nonpolymer component ID")
        ids = self.rcsb_nonpolymer_entity_container_identifiers.asym_ids
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Missing or duplicate nonpolymer instance IDs")


_ = BindingAffinity.model_rebuild()
_ = RCSBEntry.model_rebuild()
