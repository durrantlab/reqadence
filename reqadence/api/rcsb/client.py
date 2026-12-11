# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""RCSBClient Protein Data Bank API client and entry model."""

import asyncio
import json
import math
import re
from collections.abc import Awaitable, Callable
from typing import Literal, Never, TypeVar, cast, override

import httpx
from aiolimiter import AsyncLimiter
from loguru import logger
from pydantic import TypeAdapter

from reqadence.api import parsing
from reqadence.api.base import BaseAPI, ClientConfig
from reqadence.api.cache import AlwaysCachePolicy
from reqadence.api.errors import PermanentAPIError, ResponseParseError
from reqadence.api.rcsb.errors import RCSBPayloadError
from reqadence.api.rcsb.model import (
    AsymID,
    BindingAffinity,
    ChemComp,
    CompID,
    Enrichment,
    EntityID,
    NonpolymerEntity,
    NonpolymerEntityInstance,
    PolymerEntity,
    RCSBEntry,
    RCSBModel,
)

RCSB_BASE_URL = "https://data.rcsb.org/rest/v1"
"""Base URL for the RCSBClient REST API endpoints."""

RCSB_FILES_URL = "https://files.rcsb.org/download"
"""Base URL for the RCSBClient file download service."""

_ModelT = TypeVar("_ModelT", bound=RCSBModel)
_ENTITY_ID = TypeAdapter(EntityID)
_ASYM_ID = TypeAdapter(AsymID)
_COMP_ID = TypeAdapter(CompID)


def _unique_object(
    pairs: list[tuple[str, parsing.JSONValue]],
) -> dict[str, parsing.JSONValue]:
    result: dict[str, parsing.JSONValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value) or (
        value == 0 and any(c in "123456789" for c in raw.lower().split("e")[0])
    ):
        raise ValueError(f"JSON number outside representable range: {raw}")
    return value


def _reject_constant(raw: str) -> Never:
    raise ValueError(f"Nonstandard JSON constant: {raw}")


def _validate_json_strings(value: parsing.JSONValue) -> None:
    """Reject unpaired escaped surrogates that cannot be represented in UTF-8."""
    if isinstance(value, str):
        _ = value.encode("utf-8", errors="strict")
    elif isinstance(value, list):
        for item in value:
            _validate_json_strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _validate_json_strings(key)
            _validate_json_strings(item)


class RCSBClient(BaseAPI):
    """Client for the RCSBClient REST API and file download service.
    Supports both legacy 4-character PDB IDs and newer 12-character IDs.
    """

    def __init__(
        self,
        base_url: str = RCSB_BASE_URL,
        client_factory: Callable[..., httpx.AsyncClient] | None = None,
        *,
        files_url: str = RCSB_FILES_URL,
        config: ClientConfig | None = None,
        rate_limiter: AsyncLimiter | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        """Initialize the RCSBClient with caching enabled by default.

        Args:
            base_url: Base URL for the RCSBClient API endpoints.
            files_url: Base URL for the RCSBClient file download service.
            client_factory: The RCSBClient client factory. Defaults is `AlwaysCachePolicy`
        """
        if config is not None and config.decode_errors != "strict":
            raise ValueError(
                "RCSBClient requires strict decoding to avoid data corruption"
            )
        if client_factory is None:
            client_factory = AlwaysCachePolicy().build_client_factory()
        self._files_url: str = files_url.rstrip("/")
        super().__init__(
            base_url=base_url,
            client_factory=client_factory,
            config=config,
            rate_limiter=rate_limiter,
            sleep=sleep,
        )

    @staticmethod
    def _to_legacy(pdb_id: str) -> str | None:
        """Convert a PDB ID to its 4-character legacy form, if one exists.
        NOTE: This is a temporary workaround. The RCSBClient data API does not
        currently accept extended IDs. This bridge can be removed once RCSBClient
        extends data API support.
        """
        pdb_id = pdb_id.lower()
        if re.fullmatch(r"[0-9][a-z0-9]{3}", pdb_id):
            return pdb_id
        if re.fullmatch(r"pdb_0000[0-9][a-z0-9]{3}", pdb_id):
            return pdb_id[-4:]
        return None

    @classmethod
    def _entry_id(cls, pdb_id: object) -> str:
        if not isinstance(pdb_id, str) or not re.fullmatch(
            r"(?:[0-9][A-Za-z0-9]{3}|pdb_[A-Za-z0-9]{8})",
            pdb_id,
            re.IGNORECASE | re.ASCII,
        ):
            raise ValueError(f"Invalid PDB ID: {pdb_id!r}")
        return cls._to_legacy(pdb_id) or pdb_id.lower()

    @override
    def _parse_response(
        self, kind: parsing.BodyKind, url: str, resp: httpx.Response
    ) -> parsing.ParsedBody:
        """RCSB-only strict JSON decoding; keep BaseAPI's retry/cache-refresh flow."""
        if kind != "json":
            return super()._parse_response(kind, url, resp)
        if resp.status_code == 204:
            return None  # _get_model rejects absence of a record.
        try:
            if resp.status_code != 200 or "content-range" in resp.headers:
                raise ValueError("Expected a complete HTTP 200 JSON response")
            if parsing.is_html(cast(str, resp.headers.get("content-type", ""))):
                raise ValueError("HTML is not JSON data")
            data = cast(
                parsing.JSONValue,
                json.loads(
                    resp.content.decode("utf-8-sig", errors="strict"),
                    object_pairs_hook=_unique_object,
                    parse_float=_finite_float,
                    parse_constant=_reject_constant,
                ),
            )
            _validate_json_strings(data)
            return data
        except (ValueError, RecursionError) as exc:
            raise ResponseParseError(
                url=url,
                status_code=resp.status_code,
                response=resp,
                original_error=exc,
            ) from exc

    async def _get_model(
        self, url: str, model: type[_ModelT], *, expected_id: str
    ) -> _ModelT:
        """Fetch and validate one REST record.

        HTTP and response-parsing failures propagate unchanged. The model owns
        schema and response-identity validation; this method adds API context.
        Invalid records are not cached, and invalid cached records are refreshed once.
        """

        def parse(response: httpx.Response) -> _ModelT:
            data = self._parse_response("json", url, response)
            try:
                return model.from_response(data, expected_id=expected_id)
            except ValueError as exc:
                raise RCSBPayloadError(
                    url=url,
                    message=f"Invalid {model.__name__} for {expected_id}: {exc}",
                    payload=cast(parsing.JSONValue, data),
                    response=response,
                ) from exc

        return await self._get_validated(
            url,
            kind="json",
            parse=parse,
            invalid_errors=(ResponseParseError, RCSBPayloadError),
            validate_cache=True,
        )

    async def get_entry(self, pdb_id: str) -> RCSBEntry | None:
        """Fetch an entry record. Accepts legacy or extended PDB IDs.

        Args:
            pdb_id: 4-character legacy PDB ID or 12-character extended ID.

        Returns:
            An `RCSBEntry` object if found, or None if not found.
        """
        pdb_id = self._entry_id(pdb_id)
        try:
            return await self._get_model(
                f"core/entry/{pdb_id}", RCSBEntry, expected_id=pdb_id
            )
        except PermanentAPIError as exc:
            if exc.status_code == 404 and not isinstance(
                exc, (ResponseParseError, RCSBPayloadError)
            ):
                return None
            raise

    async def _get_polymer_entity(self, pdb_id: str, entity_id: str) -> PolymerEntity:
        """Fetch a polymer entity record for the given PDB ID and entity ID.

        Args:
            pdb_id: 4-character legacy PDB ID or 12-character extended ID.
            entity_id: The polymer entity ID.

        Returns:
            The validated polymer entity; HTTP failures (including 404) propagate.
        """
        pdb_id = self._entry_id(pdb_id)
        entity_id = _ENTITY_ID.validate_python(entity_id)
        return await self._get_model(
            f"core/polymer_entity/{pdb_id}/{entity_id}",
            PolymerEntity,
            expected_id=f"{pdb_id}_{entity_id}",
        )

    async def _get_nonpolymer_entity(
        self, pdb_id: str, entity_id: str
    ) -> NonpolymerEntity:
        """Fetch a non-polymer entity record for the given PDB ID and entity ID.

        Args:
            pdb_id: 4-character legacy PDB ID or 12-character extended ID.
            entity_id: The non-polymer entity ID.

        Returns:
            The validated non-polymer entity; HTTP failures (including 404) propagate.
        """
        pdb_id = self._entry_id(pdb_id)
        entity_id = _ENTITY_ID.validate_python(entity_id)
        return await self._get_model(
            f"core/nonpolymer_entity/{pdb_id}/{entity_id}",
            NonpolymerEntity,
            expected_id=f"{pdb_id}_{entity_id}",
        )

    async def _get_nonpolymer_instance(
        self, pdb_id: str, asym_id: str
    ) -> NonpolymerEntityInstance:
        """Fetch a non-polymer entity instance record including ligand validation scores.

        Args:
            pdb_id: 4-character legacy PDB ID or 12-character extended ID.
            asym_id: The instance (label_asym_id) ID, e.g. "B".

        Returns:
            The validated instance; HTTP failures (including 404) propagate.
        """
        pdb_id = self._entry_id(pdb_id)
        asym_id = _ASYM_ID.validate_python(asym_id)
        return await self._get_model(
            f"core/nonpolymer_entity_instance/{pdb_id}/{asym_id}",
            NonpolymerEntityInstance,
            expected_id=f"{pdb_id}.{asym_id}",
        )

    async def _get_chemcomp(self, comp_id: object) -> ChemComp:
        """Fetch a chemical component record (e.g. for SMILES lookup).

        Args:
            comp_id: The chemical component ID.

        Returns:
            The validated chemical component; HTTP failures (including 404) propagate.
        """
        if isinstance(comp_id, str) and comp_id.isascii():
            comp_id = comp_id.upper()
        validated_id = _COMP_ID.validate_python(comp_id)
        return await self._get_model(
            f"core/chemcomp/{validated_id}", ChemComp, expected_id=validated_id
        )

    async def get_structure(self, pdb_id: str) -> tuple[str, str] | None:
        """Download a structure as PDB, falling back to mmCIF if PDB is not available.

        Returns original decoded text without parsing or validating structure
        contents. The caller is responsible for PDB/mmCIF validation.

        Args:
            pdb_id: 4-character legacy PDB ID or 12-character extended ID.

        Returns:
            A (text, format) tuple where format is "pdb" or "cif", or None
            if neither could be retrieved.
        """
        pdb_id = self._entry_id(pdb_id)
        legacy_id = self._to_legacy(pdb_id)
        if legacy_id is not None:
            try:
                url = f"{self._files_url}/{legacy_id}.pdb"
                return await self._get_structure_text(url), "pdb"
            except PermanentAPIError as exc:
                if exc.status_code != 404:
                    raise
                logger.warning(
                    "PDB file not found for {pdb_id}. Trying mmCIF.", pdb_id=pdb_id
                )
        try:
            url = f"{self._files_url}/{pdb_id}.cif"
            return await self._get_structure_text(url), "cif"
        except PermanentAPIError as exc:
            if exc.status_code != 404:
                raise
            logger.error("Could not download structure for {pdb_id}.", pdb_id=pdb_id)
            return None

    async def _get_structure_text(self, url: str) -> str:
        """Retrieve decoded structure text with cache admission and recovery checks."""
        return await self._get_validated(
            url,
            headers={"accept": "text/plain, */*"},
            kind=None,
            parse=self._structure_text,
            validate_cache=True,
        )

    @staticmethod
    def _structure_text(response: httpx.Response) -> str:
        """Decode a complete HTTP download without inspecting structure contents."""
        try:
            if response.status_code != 200 or "content-range" in response.headers:
                raise ValueError("Expected HTTP 200 for a complete structure file")
            if parsing.is_html(cast(str, response.headers.get("content-type", ""))):
                raise ValueError("HTML is not a coordinate file")
            return response.content.decode("utf-8", errors="strict")
        except ValueError as exc:
            raise ResponseParseError(
                url=str(response.request.url),
                status_code=response.status_code,
                response=response,
                original_error=exc,
            ) from exc

    async def get_ligand_smiles(self, comp_id: str) -> dict[str, str | None]:
        """SMILES, stereo SMILES, and InChIKey for a chemical component.

        Args:
            comp_id: The chemical component ID.

        Returns:
            A dictionary with `smiles`, `stereo_smiles`, and `inchikey`,
            using `None` for unavailable values.
        """
        return self.extract_smiles(await self._get_chemcomp(comp_id))

    async def get_ligand_inchikey(self, comp_id: str) -> str | None:
        """Standard InChIKey for a chemical component.

        Args:
            comp_id: The chemical component ID.

        Returns:
            The standard InChIKey, or `None` if unavailable.
        """
        return self.extract_inchikey(await self._get_chemcomp(comp_id))

    @staticmethod
    def extract_smiles(chemcomp: ChemComp) -> dict[str, str | None]:
        """Extract canonical SMILES, stereo SMILES, and InChIKey from a chem component record.

        Falls back to `pdbx_chem_comp_descriptor` when the
        `rcsb_chem_comp_descriptor` block is missing the requested descriptor.

        Args:
            chemcomp: The parsed chemical component record from the API.

        Returns:
            A dictionary with `smiles`, `stereo_smiles`, and `inchikey`
        """
        descriptor = chemcomp.rcsb_chem_comp_descriptor
        canonical = descriptor.smiles if descriptor else None
        stereo = descriptor.smiles_stereo if descriptor else None
        if not canonical:
            canonical = next(
                (
                    r.descriptor
                    for r in chemcomp.pdbx_chem_comp_descriptor
                    if r.type == "SMILES_CANONICAL"
                ),
                None,
            )
        return {
            "smiles": canonical or None,
            "stereo_smiles": stereo or None,
            "inchikey": RCSBClient.extract_inchikey(chemcomp),
        }

    @staticmethod
    def extract_inchikey(chemcomp: ChemComp) -> str | None:
        """Extract the standard InChIKey from a chem component record.
        Falls back to pdbx_chem_comp_descriptor: InChIKey when the
        rcsb_chem_comp_descriptor block is missing the InChIKey field.

        Args:
            chemcomp: The parsed chemical component record from the API.

        Returns:
            The InChIKey, or None if not found.
        """
        descriptor = chemcomp.rcsb_chem_comp_descriptor
        if descriptor is not None and descriptor.inchikey:
            return descriptor.inchikey
        for row in chemcomp.pdbx_chem_comp_descriptor:
            if row.type == "InChIKey" and row.descriptor:
                return row.descriptor
        return None

    @staticmethod
    def _inventory(
        entry: RCSBEntry, kind: Literal["polymer", "nonpolymer"]
    ) -> list[str]:
        try:
            return entry.require_entity_ids(kind)
        except ValueError as exc:
            raise RCSBPayloadError(
                url=f"core/entry/{entry.pdb_id}", message=str(exc)
            ) from exc

    async def _fetch_entities(
        self,
        entry: RCSBEntry,
        kind: Literal["polymer", "nonpolymer"],
        fetch: Callable[[str, str], Awaitable[_ModelT]],
    ) -> dict[str, _ModelT]:
        """Fetch each referenced entity concurrently; never return a partial mapping."""
        entity_ids = self._inventory(entry, kind)
        records = await asyncio.gather(
            *(fetch(entry.pdb_id, eid) for eid in entity_ids)
        )
        return dict(zip(entity_ids, records, strict=True))

    def _validate_supplied_entities(
        self,
        entry: RCSBEntry,
        kind: Literal["polymer", "nonpolymer"],
        records: dict[str, _ModelT],
        model: type[_ModelT],
    ) -> dict[str, _ModelT]:
        """Validate complete caller-provided mappings, including in-place edits."""
        expected = set(self._inventory(entry, kind))
        url = f"core/entry/{entry.pdb_id}"
        if expected != set(records):
            raise RCSBPayloadError(
                url,
                f"Inconsistent {kind} records: missing={expected - set(records)}, unexpected={set(records) - expected}",
            )
        checked: dict[str, _ModelT] = {}
        for entity_id, record in records.items():
            if not isinstance(record, model):
                raise RCSBPayloadError(
                    url, f"Invalid {kind} record type for {entity_id}"
                )
            data = record.model_dump(by_alias=True, exclude_unset=True)
            try:
                checked[entity_id] = model.from_response(
                    data, expected_id=f"{entry.pdb_id}_{entity_id}"
                )
            except ValueError as exc:
                raise RCSBPayloadError(url, str(exc), payload=data) from exc
        return checked

    async def _polymer_entities(self, entry: RCSBEntry) -> dict[str, PolymerEntity]:
        """Fetch all polymer entities."""
        return await self._fetch_entities(entry, "polymer", self._get_polymer_entity)

    @staticmethod
    def _entry_pubmed_id(entry: RCSBEntry) -> int | None:
        """PubMed ID of the entry's primary citation, or None if unpublished."""
        citation = entry.rcsb_primary_citation
        if citation is None or not citation.pubmed_id:
            return None
        return citation.pubmed_id

    async def _nonpolymer_entities(
        self, entry: RCSBEntry
    ) -> dict[str, NonpolymerEntity]:
        """Fetch all non-polymer entities."""
        return await self._fetch_entities(
            entry, "nonpolymer", self._get_nonpolymer_entity
        )

    @staticmethod
    def _mutations_from(polymers: dict[str, PolymerEntity]) -> dict[str, int | None]:
        """Mutation count per polymer entity, from already fetched records."""
        return {
            entity_id: record.entity_poly.rcsb_mutation_count
            for entity_id, record in polymers.items()
        }

    @staticmethod
    def _names_from(nonpolymers: dict[str, NonpolymerEntity]) -> dict[str, str]:
        """Comp ID per non-polymer entity, from already fetched records."""
        names: dict[str, str] = {}
        for entity_id, record in nonpolymers.items():
            comp_id = record.pdbx_entity_nonpoly.comp_id
            if comp_id is None:
                raise ValueError(f"Missing component ID for entity {entity_id!r}")
            names[entity_id] = comp_id
        return names

    async def mutations_count(self, entry: RCSBEntry) -> dict[str, int | None]:
        """Map the polymer entities to their mutation counts.

        Args:
            entry: An RCSBEntry object.

        Returns:
            A dictionary mapping polymer entity IDs to their mutation counts.
        """
        return self._mutations_from(await self._polymer_entities(entry))

    async def nonpolymer_names(self, entry: RCSBEntry) -> dict[str, str]:
        """Map the non-polymer entities to their names.

        Args:
            entry: An RCSBEntry object.

        Returns:
            A dictionary mapping non-polymer entity IDs to their names.
        """
        return self._names_from(await self._nonpolymer_entities(entry))

    async def ligand_quality(
        self,
        entry: RCSBEntry,
        *,
        nonpolymers: dict[str, NonpolymerEntity] | None = None,
    ) -> dict[str, list[NonpolymerEntityInstance]]:
        """Fetch validation data (RSCC, RSR, geometry) for ligand instances.
        The instance (asym) IDs come from the non-polymer entity records, and
        each non-polymer entity instance record holds the validation scores,
        so one request is made per instance. No component is skipped by ID length.

        Args:
            entry: An RCSBEntry object.
            nonpolymers: Non-polymer entity records that were already fetched
                (as `enrich` passes them). If None, they are fetched here.

        Returns:
            A dictionary mapping non-polymer entity IDs to their instances.
        """
        if nonpolymers is None:
            nonpolymers = await self._nonpolymer_entities(entry)
        else:
            nonpolymers = self._validate_supplied_entities(
                entry, "nonpolymer", nonpolymers, NonpolymerEntity
            )
        return await self._ligand_quality_from(entry, nonpolymers)

    async def _ligand_quality_from(
        self,
        entry: RCSBEntry,
        nonpolymers: dict[str, NonpolymerEntity],
    ) -> dict[str, list[NonpolymerEntityInstance]]:
        quality: dict[str, list[NonpolymerEntityInstance]] = {
            entity_id: [] for entity_id in nonpolymers
        }
        seen_asym_ids: set[str] = set()
        tasks: list[tuple[str, str | None, str]] = []

        for entity_id, entity in nonpolymers.items():
            comp_id = entity.pdbx_entity_nonpoly.comp_id
            for asym_id in entity.rcsb_nonpolymer_entity_container_identifiers.asym_ids:
                if asym_id in seen_asym_ids:
                    raise RCSBPayloadError(
                        f"core/entry/{entry.pdb_id}",
                        f"Duplicate instance ID across entities: {asym_id}",
                    )
                seen_asym_ids.add(asym_id)
                tasks.append((entity_id, comp_id, asym_id))

        instances = await asyncio.gather(
            *(
                self._get_nonpolymer_instance(entry.pdb_id, asym_id)
                for _, _, asym_id in tasks
            )
        )
        for (entity_id, comp_id, asym_id), instance in zip(
            tasks, instances, strict=True
        ):
            if (
                instance.identifiers.comp_id != comp_id
                or instance.identifiers.entity_id != entity_id
            ):
                raise RCSBPayloadError(
                    url=f"core/nonpolymer_entity_instance/{entry.pdb_id}/{asym_id}",
                    message="Instance identifiers disagree with parent",
                    payload=instance.model_dump(by_alias=True, mode="json"),
                )
            quality[entity_id].append(instance)
        return quality

    async def binding_affinities(
        self,
        entry: RCSBEntry,
        *,
        require_pubmed_match: bool = True,
        polymers: dict[str, PolymerEntity] | None = None,
        nonpolymers: dict[str, NonpolymerEntity] | None = None,
    ) -> dict[str, list[BindingAffinity] | None] | None:
        """Collect binding values for ligands bound in this structure.

        A record is kept only if:
         - neighbor_flag == "Y" and it has a value and value type;
         - its cofactor_chem_comp_id is one of this entry's own ligands;
         - Optionally, its pubmed_ids include the entry's PubMed ID, so the value comes from the same publication when `require_pubmed_match` is True.

        Args:
            entry: An RCSBEntry object.
            require_pubmed_match: Drop records whose PubMed IDs do not include
                the entry's PubMed ID. If the entry has no PubMed ID, None
                is returned.
            polymers: Previously fetched polymer records; validated if supplied.
            nonpolymers: Previously fetched nonpolymer records; validated if supplied.

        Returns:
            A dictionary mapping polymer entity IDs to their binding values.
        """
        if polymers is not None:
            polymers = self._validate_supplied_entities(
                entry, "polymer", polymers, PolymerEntity
            )
        if nonpolymers is not None:
            nonpolymers = self._validate_supplied_entities(
                entry, "nonpolymer", nonpolymers, NonpolymerEntity
            )
        return await self._binding_affinities_from(
            entry,
            require_pubmed_match,
            polymers,
            nonpolymers,
        )

    async def _binding_affinities_from(
        self,
        entry: RCSBEntry,
        require_pubmed_match: bool,
        polymers: dict[str, PolymerEntity] | None,
        nonpolymers: dict[str, NonpolymerEntity] | None,
    ) -> dict[str, list[BindingAffinity] | None] | None:
        """Project publication-matched values from verified entity records."""
        pubmed_id = self._entry_pubmed_id(entry)
        if require_pubmed_match and pubmed_id is None:
            logger.warning(
                "No PubMed ID for {pdb_id}; binding values cannot be verified.",
                pdb_id=entry.pdb_id,
            )
            return None
        if nonpolymers is None:
            nonpolymers = await self._nonpolymer_entities(entry)
        entry_ligands = set(self._names_from(nonpolymers).values())
        if not entry_ligands:
            return {}
        if polymers is None:
            polymers = await self._polymer_entities(entry)
        affinities: dict[str, list[BindingAffinity] | None] = {}
        for entity_id, data in polymers.items():
            if data.rcsb_target_cofactors is None:
                affinities[entity_id] = None
                continue
            kept: list[BindingAffinity] = []
            for cofactor in data.rcsb_target_cofactors:
                if not cofactor.is_neighbor:
                    continue
                if (
                    cofactor.binding_assay_value is None
                    or not cofactor.binding_assay_value_type
                ):
                    continue
                if cofactor.cofactor_chem_comp_id not in entry_ligands:
                    continue
                if require_pubmed_match and pubmed_id not in (
                    cofactor.pubmed_ids or []
                ):
                    logger.info(
                        "Dropping {value_type}={value} for {comp_id} in {pdb_id}: PubMed IDs {pmids} do not include {pubmed_id}.",
                        value_type=cofactor.binding_assay_value_type,
                        value=cofactor.binding_assay_value,
                        comp_id=cofactor.cofactor_chem_comp_id,
                        pdb_id=entry.pdb_id,
                        pmids=cofactor.pubmed_ids,
                        pubmed_id=pubmed_id,
                    )
                    continue
                kept.append(
                    BindingAffinity(
                        comp_id=cofactor.cofactor_chem_comp_id,
                        value=cofactor.binding_assay_value,
                        value_type=cofactor.binding_assay_value_type,
                        source=cofactor.resource_name or "",
                        source_record=cofactor.model_copy(deep=True),
                    )
                )
            affinities[entity_id] = kept
        return affinities

    async def enrich(
        self,
        entry: RCSBEntry,
        *,
        fields: Enrichment = Enrichment.ALL,
    ) -> RCSBEntry:
        """Populate the requested enrichment fields and their dependencies.

        By default, mutation counts and polymer records, ligand names and nonpolymer records, and SMILES and
        chemical component records are populated together.

        Previously enriched fields are preserved unless selected for
        enrichment again or their supporting records change. Changed dependencies
        invalidate unselected derived fields without additional requests.
        Requested fields and their dependencies are retrieved through the HTTP
        client, reusing cached responses when available. The entry is updated
        only after all required
        records have been successfully retrieved and validated.

        Args:
            entry: A previously fetched entry to populate in place.
            fields: Enrichment options to populate. Defaults to all options.

        Returns:
            The same entry, with the requested enrichment fields filled in.
        """
        fields = Enrichment.resolve(fields)
        if fields == Enrichment.NONE:
            return entry

        original = entry
        entry = entry.model_copy(deep=True)
        updated_fields: list[str] = []
        polymers: dict[str, PolymerEntity] = {}
        nonpolymers: dict[str, NonpolymerEntity] = {}
        names: dict[str, str] = {}

        if fields & Enrichment.MUTATIONS:
            polymers = await self._polymer_entities(entry)
            entry.polymer_records = polymers
            entry.mutations_count = self._mutations_from(polymers)
            updated_fields.extend(("polymer_records", "mutations_count"))

        if fields & Enrichment.LIGAND_NAMES:
            nonpolymers = await self._nonpolymer_entities(entry)
            names = self._names_from(nonpolymers)
            entry.nonpolymer_records = nonpolymers
            entry.nonpolymer_names = names
            updated_fields.extend(("nonpolymer_records", "nonpolymer_names"))

        if fields & Enrichment.LIGAND_CHEMISTRY:
            comp_ids = list(dict.fromkeys(names.values()))
            chemcomps = await asyncio.gather(
                *(self._get_chemcomp(cid) for cid in comp_ids)
            )
            entry.ligand_identifiers = dict(zip(comp_ids, chemcomps, strict=True))
            entry.ligand_smiles = {
                cid: self.extract_smiles(cc)
                for cid, cc in zip(comp_ids, chemcomps, strict=True)
            }
            updated_fields.extend(("ligand_identifiers", "ligand_smiles"))

        if fields & Enrichment.LIGAND_QUALITY:
            entry.ligand_quality = await self._ligand_quality_from(entry, nonpolymers)
            updated_fields.append("ligand_quality")

        if fields & Enrichment.BINDING_AFFINITIES:
            entry.binding_affinities = await self._binding_affinities_from(
                entry, True, polymers, nonpolymers
            )
            updated_fields.append("binding_affinities")

        # A refreshed dependency may no longer support an earlier enrichment.
        # Invalidate unselected results rather than silently mix old and new data.
        invalidated = Enrichment.NONE
        if fields & Enrichment.MUTATIONS and polymers != original.polymer_records:
            invalidated |= Enrichment.BINDING_AFFINITIES
        if (
            fields & Enrichment.LIGAND_NAMES
            and nonpolymers != original.nonpolymer_records
        ):
            invalidated |= (
                Enrichment.LIGAND_CHEMISTRY
                | Enrichment.LIGAND_QUALITY
                | Enrichment.BINDING_AFFINITIES
            )
        invalidated &= ~fields
        if invalidated & Enrichment.LIGAND_CHEMISTRY:
            entry.ligand_identifiers = None
            entry.ligand_smiles = None
            updated_fields.extend(("ligand_identifiers", "ligand_smiles"))
        if invalidated & Enrichment.LIGAND_QUALITY:
            entry.ligand_quality = None
            updated_fields.append("ligand_quality")
        if invalidated & Enrichment.BINDING_AFFINITIES:
            entry.binding_affinities = None
            updated_fields.append("binding_affinities")
        entry.enriched_fields = (original.enriched_fields & ~invalidated) | fields
        updated_fields.append("enriched_fields")
        # Commit only once all fetches and assignment validations have succeeded.
        for field in updated_fields:
            setattr(original, field, getattr(entry, field))
        return original

    async def get_enriched_entry(
        self,
        pdb_id: str,
        *,
        fields: Enrichment = Enrichment.ALL,
    ) -> RCSBEntry | None:
        """Fetch an entry and populate the requested enrichment fields.

        Args:
            pdb_id: 4-character legacy PDB ID or 12-character extended ID.
            fields: Enrichment options to populate. Defaults to all options.

        Returns:
            An enriched `RCSBEntry` object if found, or None if not found.
        """
        fields = Enrichment.resolve(fields)
        entry = await self.get_entry(pdb_id)
        if entry is None:
            return None
        return await self.enrich(entry, fields=fields)
