# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Tests for RCSBClient, including enrichment, downloads and caching."""

import asyncio
import gzip
import json
from copy import deepcopy

import httpx
import pytest
from pydantic import ValidationError

from reqadence.api import _call_context
from reqadence.api.base import ClientConfig, gather_settled
from reqadence.api.cache import AlwaysCachePolicy, RFCCachePolicy, _MarkUnusable
from reqadence.api.errors import (
    PermanentAPIError,
    ResponseParseError,
    TransientAPIError,
)
from reqadence.api.rcsb import Enrichment, RCSBClient, RCSBEntry
from reqadence.api.rcsb.errors import RCSBPayloadError
from reqadence.api.rcsb.model import (
    ChemComp,
    NonpolymerEntity,
    NonpolymerEntityInstance,
    PolymerEntity,
    TargetCofactor,
)

PDB = "6OAV"
ENTRY_PATH = "entry/6oav"
POLYMER_PATH = "polymer_entity/6oav/1"
NONPOLYMER_PATH = "nonpolymer_entity/6oav/2"
INSTANCE_PATH = "nonpolymer_entity_instance/6oav/aB"
CHEM_PATH = "chemcomp/M3A"
ENTRY_IDS = "rcsb_entry_container_identifiers"
NONPOLYMER_IDS = "rcsb_nonpolymer_entity_container_identifiers"
INSTANCE_IDS = "rcsb_nonpolymer_entity_instance_container_identifiers"
COFACTORS = "rcsb_target_cofactors"
M3A_SMILES = "c1ccc(cc1)NC(=O)n2c(nc(n2)Nc3ccc(cc3)C#N)N"
M3A_INCHIKEY = "CYMJSSGSRPDYFG-UHFFFAOYSA-N"
PMID = 32329617
ENDPOINTS = {
    ENTRY_PATH: ("get_entry", (PDB,)),
    POLYMER_PATH: ("_get_polymer_entity", (PDB, "1")),
    NONPOLYMER_PATH: ("_get_nonpolymer_entity", (PDB, "2")),
    INSTANCE_PATH: ("_get_nonpolymer_instance", (PDB, "aB")),
    CHEM_PATH: ("get_ligand_smiles", ("M3A",)),
}


def _core_path(request: httpx.Request) -> str:
    """Return the endpoint path relative to the RCSB core API."""
    return request.url.path.split("/core/", 1)[-1]


async def _fetch_endpoint(client: RCSBClient, endpoint: str):
    """Call the RCSB method associated with the endpoint under test."""
    method, args = ENDPOINTS[endpoint]
    return await getattr(client, method)(*args)


def _unexpected_request(request: httpx.Request):
    """Fail if an operation that should be local reaches the network."""
    pytest.fail(f"Unexpected request: {request.url}")


def test_payload_error_attributes():
    """Test that RCSBPayloadError preserves the endpoint, payload and message."""
    payload = {"bad": [None, False]}
    error = RCSBPayloadError("core/entry/6oav", "invalid record", payload=payload)
    assert isinstance(error, PermanentAPIError)
    assert error.url == "core/entry/6oav" and error.payload is payload
    assert str(error) == "core/entry/6oav: invalid record"
    assert RCSBPayloadError("x", "bad").payload is None


async def test_default_cache_policy(
    monkeypatch,
    mock_factory,
    rcsb_entry_payload,
    rcsb_origin,
):
    """Test that RCSBClient builds an AlwaysCachePolicy client factory by default."""
    seen = []

    def build_client_factory(self):
        seen.append("build")
        return mock_factory(rcsb_origin({ENTRY_PATH: rcsb_entry_payload}))

    monkeypatch.setattr(AlwaysCachePolicy, "build_client_factory", build_client_factory)
    async with RCSBClient() as client:
        assert (await client.get_entry("6OAV")).pdb_id == "6OAV"
    assert seen == ["build"]


def test_strict_decoding_required(mock_factory):
    """Test that RCSBClient rejects replacement decoding at construction."""
    with pytest.raises(ValueError, match="strict decoding"):
        RCSBClient(
            config=ClientConfig(decode_errors="replace"),
            client_factory=mock_factory(_unexpected_request),
        )


@pytest.mark.parametrize(
    "value, expected",
    [
        ("6OAV", "6oav"),
        ("pdb_00006oav", "6oav"),
        ("PDB_00006OAV", "6oav"),
        ("pdb_12346oav", None),
        ("xyz", None),
    ],
)
def test_legacy_pdb_id_conversion(value, expected):
    """Test that only IDs representable as legacy PDB IDs are converted."""
    assert RCSBClient._to_legacy(value) == expected


@pytest.mark.parametrize(
    "wire_id, requested",
    [
        ("pdb_00006oav", "6OAV"),
        ("6oav", "PDB_00006OAV"),
        ("PDB_12345678", "pdb_12345678"),
    ],
)
async def test_entry_id_normalization(
    wire_id,
    requested,
    make_rcsb,
    rcsb_entry_payload,
    rcsb_origin,
):
    """Test that equivalent legacy and extended PDB IDs match the returned entry."""
    expected_path = "entry/" + (
        "6oav" if "6oav" in requested.lower() else "pdb_12345678"
    )
    payload = {**rcsb_entry_payload, "rcsb_id": wire_id}
    async with make_rcsb(rcsb_origin({expected_path: payload})) as client:
        assert (await client.get_entry(requested)).pdb_id == wire_id


async def test_instance_id_normalization(make_rcsb, rcsb_instance_payload, rcsb_origin):
    """Test that extended entry IDs are normalized without changing the asym ID's
    case.
    """
    payload = rcsb_instance_payload
    payload["rcsb_id"] = "PDB_00006OAV.aB"
    payload["rcsb_nonpolymer_entity_instance_container_identifiers"]["entry_id"] = (
        "pdb_00006oav"
    )
    async with make_rcsb(
        rcsb_origin({"nonpolymer_entity_instance/6oav/aB": payload})
    ) as client:
        assert (
            await client._get_nonpolymer_instance("6OAV", "aB")
        ).identifiers.asym_id == "aB"


@pytest.mark.parametrize(
    "pdb_id",
    [
        None,
        1234,
        True,
        "ZZZZ",
        "",
        "123",
        "../6OAV",
        "6OAV/1",
        "6OAV?x=1",
        "6OAV\n",
        "６OAV",
        "pdb_00006oav/",
        "6OAV%2f",
    ],
)
async def test_invalid_pdb_id_rejected_before_request(pdb_id, make_rcsb):
    """Test that invalid PDB IDs are rejected before a network request."""
    async with make_rcsb(_unexpected_request) as client:
        with pytest.raises(ValueError, match="Invalid PDB ID"):
            await client.get_entry(pdb_id)


@pytest.mark.parametrize(
    "kind, identifier",
    [
        ("polymer", "0"),
        ("polymer", "1/2"),
        ("polymer", 1),
        ("nonpolymer", "-1"),
        ("nonpolymer", "1\n"),
        ("instance", "A/B"),
        ("instance", " A"),
        ("instance", True),
        ("chemcomp", "A/B"),
        ("chemcomp", "ß"),
        ("chemcomp", 123),
    ],
)
async def test_invalid_entity_and_component_ids(kind, identifier, make_rcsb):
    """Test that invalid entity, instance and component IDs are rejected before a
    request.
    """
    async with make_rcsb(_unexpected_request) as client:
        with pytest.raises(ValueError):
            if kind == "polymer":
                await client._get_polymer_entity("6OAV", identifier)
            elif kind == "nonpolymer":
                await client._get_nonpolymer_entity("6OAV", identifier)
            elif kind == "instance":
                await client._get_nonpolymer_instance("6OAV", identifier)
            else:
                await client.get_ligand_smiles(identifier)


async def test_chemical_id_is_normalized(make_rcsb, rcsb_routes, rcsb_origin):
    """Test that lower-case chemical component IDs are normalized before retrieval."""
    async with make_rcsb(rcsb_origin(rcsb_routes)) as client:
        assert await client.get_ligand_smiles("m3a") == {
            "smiles": "CCO",
            "stereo_smiles": None,
            "inchikey": None,
        }


@pytest.mark.parametrize(
    "endpoint, payload",
    [
        *(
            (ENTRY_PATH, value)
            for value in (
                [],
                17,
                False,
                None,
                "maintenance",
                {},
                {"message": "maintenance"},
            )
        ),
        *((endpoint, []) for endpoint in list(ENDPOINTS)[1:]),
    ],
)
async def test_invalid_record_payload(endpoint, payload, make_rcsb, rcsb_origin):
    """Test that non-record payloads raise RCSBPayloadError without retrying."""
    origin = rcsb_origin({endpoint: payload})
    async with make_rcsb(origin, attempts=3) as client:
        with pytest.raises(RCSBPayloadError) as exc:
            await _fetch_endpoint(client, endpoint)
    assert exc.value.url.endswith("core/" + endpoint)
    assert exc.value.payload == payload
    assert isinstance(exc.value.__cause__, ValueError)
    assert [_core_path(r) for r in origin.requests] == [endpoint]


@pytest.mark.parametrize(
    "endpoint, identity",
    [
        *(
            (endpoint, identity)
            for endpoint in ENDPOINTS
            for identity in (None, "1ABC")
        ),
        (ENTRY_PATH, 123),
        (ENTRY_PATH, ""),
    ],
)
async def test_record_identity_validation(
    endpoint,
    identity,
    make_rcsb,
    rcsb_routes,
    rcsb_origin,
):
    """Test that missing or incorrect record IDs are rejected and the payload is
    preserved.
    """
    payload = {**rcsb_routes[endpoint], "rcsb_id": identity}
    if identity is None:
        del payload["rcsb_id"]
    async with make_rcsb(rcsb_origin({endpoint: payload})) as client:
        with pytest.raises(RCSBPayloadError) as exc:
            await _fetch_endpoint(client, endpoint)
    assert exc.value.payload == payload
    assert "identity" in str(exc.value).lower() or isinstance(
        exc.value.__cause__, ValidationError
    )


@pytest.mark.parametrize(
    "endpoint, block, field, value",
    [
        (ENTRY_PATH, ENTRY_IDS, "entry_id", "1ABC"),
        (POLYMER_PATH, "rcsb_polymer_entity_container_identifiers", "entity_id", "9"),
        (POLYMER_PATH, "rcsb_polymer_entity_container_identifiers", "entry_id", "1ABC"),
        (CHEM_PATH, "chem_comp", "id", "ATP"),
        (NONPOLYMER_PATH, NONPOLYMER_IDS, "entry_id", "1ABC"),
        (NONPOLYMER_PATH, NONPOLYMER_IDS, "entity_id", "3"),
        (INSTANCE_PATH, INSTANCE_IDS, "entry_id", "1ABC"),
        (INSTANCE_PATH, INSTANCE_IDS, "asym_id", "AB"),
    ],
)
async def test_nested_identity_validation(
    endpoint,
    block,
    field,
    value,
    make_rcsb,
    rcsb_routes,
    rcsb_patch,
    rcsb_origin,
):
    """Test that nested record identifiers agree with the requested endpoint."""
    payload = rcsb_patch(rcsb_routes[endpoint], block, **{field: value})
    async with make_rcsb(rcsb_origin({endpoint: payload})) as client:
        with pytest.raises(RCSBPayloadError) as exc:
            await _fetch_endpoint(client, endpoint)
    assert exc.value.payload == payload
    if field == "asym_id":
        assert "label_asym_id" in str(exc.value)


@pytest.mark.parametrize(
    "endpoint, status, error",
    [
        (ENTRY_PATH, 401, PermanentAPIError),
        (ENTRY_PATH, 403, PermanentAPIError),
        (ENTRY_PATH, 429, TransientAPIError),
        (ENTRY_PATH, 503, TransientAPIError),
        *((endpoint, 404, PermanentAPIError) for endpoint in list(ENDPOINTS)[1:]),
    ],
)
async def test_http_error_classification_and_attributes(
    endpoint,
    status,
    error,
    make_rcsb,
    mock_origin,
):
    """Test that HTTP failures preserve their classification, status and endpoint."""
    origin = mock_origin.reply(status)
    async with make_rcsb(origin) as client:
        with pytest.raises(error) as exc:
            await _fetch_endpoint(client, endpoint)
    assert exc.value.status_code == status
    assert exc.value.url.endswith("core/" + endpoint)
    assert origin.calls == 1


@pytest.mark.parametrize("method", ["get_entry", "get_enriched_entry"])
async def test_entry_not_found(method, make_rcsb, mock_origin, sleep_recorder):
    """Test that a missing entry returns None without retrying."""
    origin = mock_origin.reply(404)
    async with make_rcsb(origin, attempts=3) as client:
        assert await getattr(client, method)("9ZZZ") is None
    assert origin.calls == 1 and sleep_recorder.calls == []


@pytest.mark.parametrize(
    "body, media, status, headers",
    [
        (b'{"rcsb_id":', "application/json", 200, {}),
        (b'{"x":"\xff"}', "application/json", 200, {}),
        (b"<html>maintenance</html>", "text/html", 200, {}),
        (b"", "application/json", 200, {}),
        (None, "application/json", 206, {"Content-Range": "bytes 0-99/200"}),
        (None, "application/json", 200, {"Content-Range": "bytes 0-99/200"}),
        *(
            (x.decode("ascii"), "application/json", 200, {})
            for x in (
                b"NaN",
                b"Infinity",
                b"-Infinity",
                b"1e9999",
                b"1e-9999",
                rb'"\ud800"',
                rb'{"\ud800": 1}',
                rb'["\ud800"]',
            )
        ),
    ],
)
async def test_invalid_json_response_keeps_body(
    body,
    media,
    status,
    headers,
    make_rcsb,
    mock_origin,
    rcsb_entry_payload,
):
    """Test that unusable or partial JSON responses raise ResponseParseError without
    retrying.
    """
    if body is None:
        body = json.dumps(rcsb_entry_payload).encode()
    elif isinstance(body, str):
        body = (
            json.dumps(rcsb_entry_payload).encode()[:-1]
            + b',"future":'
            + body.encode("ascii")
            + b"}"
        )
    origin = mock_origin.reply(
        status, content=body, headers={"Content-Type": media, **headers}
    )
    async with make_rcsb(origin, attempts=3) as client:
        with pytest.raises(ResponseParseError) as exc:
            await client.get_entry(PDB)
    assert exc.value.response.content == body
    assert exc.value.status_code == status and exc.value.__cause__ is not None
    assert origin.calls == 1


async def test_duplicate_json_keys_rejected(make_rcsb, mock_origin):
    """Test that duplicate JSON keys cannot overwrite a mutation count."""
    raw = (
        b'{"rcsb_id":"6OAV_1","entity_poly":'
        b'{"rcsb_mutation_count":3,"rcsb_mutation_count":0}}'
    )
    origin = mock_origin.reply(
        200, content=raw, headers={"content-type": "application/json"}
    )
    async with make_rcsb(origin) as client:
        with pytest.raises(ResponseParseError):
            await client._get_polymer_entity("6OAV", "1")


async def test_valid_json_numbers_and_unicode(
    make_rcsb, rcsb_entry_payload, mock_origin
):
    """Test that zero with an exponent and valid Unicode escapes are accepted."""
    raw = (
        json.dumps(rcsb_entry_payload).encode()[:-1]
        + b',"future": [0e-999, "\\ud83d\\ude00"]}'
    )
    async with make_rcsb(mock_origin.reply(200, content=raw)) as client:
        record = await client.get_entry("6OAV")
    assert record.model_extra["future"] == [0.0, "😀"]


async def test_empty_entry_response(make_rcsb, mock_origin):
    """Test that a 204 No Content response is not a valid RCSB entry."""
    async with make_rcsb(mock_origin.reply(204)) as client:
        with pytest.raises(RCSBPayloadError):
            await client.get_entry("6OAV")


async def test_inherited_xml_parser(make_rcsb, mock_origin):
    """Test that RCSBClient retains the BaseAPI XML parsing behavior."""
    async with make_rcsb(mock_origin.reply(200, text="<root/>")) as client:
        assert (await client._get_xml("xml")).tag == "root"


async def test_payload_error_keeps_validation_context(
    make_rcsb,
    rcsb_polymer_payload,
    rcsb_origin,
):
    """Test that a nested validation error preserves all rows and the failing field
    location.
    """
    payload = rcsb_polymer_payload
    payload["rcsb_target_cofactors"] = [
        {"binding_assay_value": 7.0, "binding_assay_value_type": "pKd"},
        {"binding_assay_value": "not a number", "binding_assay_value_type": "pKd"},
    ]
    async with make_rcsb(rcsb_origin({"polymer_entity/6oav/1": payload})) as client:
        with pytest.raises(RCSBPayloadError) as exc:
            await client._get_polymer_entity("6OAV", "1")
    assert exc.value.payload == payload
    cause = exc.value.__cause__
    assert isinstance(cause, ValidationError)
    assert (COFACTORS, 1, "binding_assay_value") in [
        error["loc"] for error in cause.errors()
    ]


async def test_gather_settled_preserves_payload_error(
    make_rcsb, rcsb_origin, rcsb_entry_payload
):
    """Test that gather_settled retains valid entries alongside payload errors."""
    routes = {
        ENTRY_PATH: {"rcsb_id": "1ABC"},
        "entry/1abc": {
            **rcsb_entry_payload,
            "rcsb_id": "1ABC",
        },
    }
    async with make_rcsb(rcsb_origin(routes)) as client:
        bad, good = await gather_settled(
            client.get_entry(PDB), client.get_entry("1ABC")
        )
    assert isinstance(bad, RCSBPayloadError)
    assert isinstance(bad, PermanentAPIError)
    assert bad.status_code == 200
    assert isinstance(good, RCSBEntry) and good.pdb_id == "1ABC"


async def test_concurrent_entries_keep_identity_separate(make_rcsb, rcsb_entry_payload):
    """Test that concurrent entry requests retain their own PDB IDs."""

    async def handler(request):
        await asyncio.sleep(0)
        pdb_id = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(
            200, json={**rcsb_entry_payload, "rcsb_id": pdb_id.upper()}
        )

    async with make_rcsb(handler) as client:
        a, b = await asyncio.gather(client.get_entry("6OAV"), client.get_entry("1ABC"))
    assert (a.pdb_id, b.pdb_id) == ("6OAV", "1ABC")


async def test_chemical_component_requires_data(make_rcsb, rcsb_origin):
    """Test that a chemical component ID alone is not a complete record."""
    async with make_rcsb(
        rcsb_origin(
            {"chemcomp/M3A": {"rcsb_id": "M3A", "message": "upstream incomplete"}}
        )
    ) as client:
        with pytest.raises(RCSBPayloadError, match="Missing chemical component data"):
            await client.get_ligand_smiles("M3A")


async def test_missing_chemical_descriptors(make_rcsb, rcsb_origin):
    """Test that a valid chemical component without descriptors returns None for
    SMILES and InChIKey.
    """
    async with make_rcsb(
        rcsb_origin({"chemcomp/CL": {"rcsb_id": "CL", "chem_comp": {"id": "CL"}}})
    ) as client:
        assert await client.get_ligand_smiles("CL") == {
            "smiles": None,
            "stereo_smiles": None,
            "inchikey": None,
        }
        assert await client.get_ligand_inchikey("CL") is None


async def test_get_entry_success_after_retry(
    make_rcsb,
    mock_origin,
    sleep_recorder,
    rcsb_entry_payload,
):
    """Test that a successful response is validated after a transient HTTP failure."""
    origin = mock_origin.sequence(
        httpx.Response(503), httpx.Response(200, json=rcsb_entry_payload)
    )
    async with make_rcsb(origin, attempts=2) as client:
        assert (await client.get_entry(PDB)).pdb_id == PDB
    assert origin.calls == 2 and len(sleep_recorder.calls) == 1


async def test_entry_retry_exhaustion(make_rcsb, mock_origin, sleep_recorder):
    """Test that exhausted entry retries preserve the final status and retry counts."""
    origin = mock_origin.reply(503)
    async with make_rcsb(origin, attempts=3) as client:
        with pytest.raises(TransientAPIError) as exc:
            await client.get_entry(PDB)
    assert exc.value.status_code == 503
    assert origin.calls == 3 and len(sleep_recorder.calls) == 2


# Enrichment: filtering, complete retrieval, local edits and atomicity
@pytest.mark.parametrize(
    "citation, require_match, expected",
    [
        (True, True, [6.0]),
        (True, False, [6.0, 5.5]),
        (False, True, None),
        (False, False, [6.0, 5.5]),
    ],
)
async def test_binding_affinity_filtering(
    citation,
    require_match,
    expected,
    make_rcsb,
    rcsb_full_routes,
    rcsb_origin,
):
    """Test that affinity rows are filtered by ligand identity and the optional PubMed
    match.
    """
    payload = deepcopy(rcsb_full_routes[ENTRY_PATH])
    if not citation:
        del payload["rcsb_primary_citation"]
    async with make_rcsb(rcsb_origin(rcsb_full_routes)) as client:
        result = await client.binding_affinities(
            RCSBEntry.model_validate(payload), require_pubmed_match=require_match
        )
    if expected is None:
        assert result is None
    else:
        assert [a.value for a in result["1"]] == expected
        assert all(a.comp_id == "M3A" for a in result["1"])
        assert (result["1"][0].value_type, result["1"][0].source) == ("pKd", "ChEMBL")


async def test_enrichment_fetches_and_preserves_records(
    make_rcsb,
    rcsb_cofactor_payload,
    rcsb_full_routes,
    rcsb_origin,
):
    """Test that enrichment fetches each record once and preserves the validated
    models.
    """
    origin = rcsb_origin(rcsb_full_routes)
    async with make_rcsb(origin) as client:
        entry = await client.get_enriched_entry(PDB)
    assert [_core_path(r) for r in origin.requests] == [
        ENTRY_PATH,
        POLYMER_PATH,
        NONPOLYMER_PATH,
        CHEM_PATH,
        INSTANCE_PATH,
    ]
    assert entry.enriched_fields == Enrichment.ALL
    assert entry.mutations_count == {"1": 3} and entry.has_mutations is True
    assert entry.nonpolymer_names == {"2": "M3A"}
    assert entry.ligand_smiles["M3A"] == {
        "smiles": M3A_SMILES,
        "stereo_smiles": M3A_SMILES,
        "inchikey": M3A_INCHIKEY,
    }
    assert entry.ligand_identifiers["M3A"] == ChemComp.model_validate(
        rcsb_full_routes[CHEM_PATH]
    )
    assert entry.polymer_records["1"] == PolymerEntity.model_validate(
        rcsb_full_routes[POLYMER_PATH]
    )
    assert entry.nonpolymer_records["2"] == NonpolymerEntity.model_validate(
        rcsb_full_routes[NONPOLYMER_PATH]
    )
    assert entry.ligand_quality == {
        "2": [NonpolymerEntityInstance.model_validate(rcsb_full_routes[INSTANCE_PATH])]
    }
    (affinity,) = entry.binding_affinities["1"]
    assert (
        affinity.comp_id == "M3A"
        and affinity.source_record
        == TargetCofactor.model_validate(rcsb_cofactor_payload)
    )


@pytest.mark.parametrize(
    "fields",
    [Enrichment(value) for value in range(Enrichment.ALL.value + 1)],
    ids=lambda fields: fields.name.lower(),
)
async def test_selective_enrichment_requests_and_fields(
    fields, make_rcsb, rcsb_full_routes, rcsb_origin
):
    """Test that every combination fetches only its dependencies, once each,
    and populates all outputs from each selected record.
    """
    needs_polymer = bool(
        fields & (Enrichment.MUTATIONS | Enrichment.BINDING_AFFINITIES)
    )
    needs_nonpolymer = bool(fields & (Enrichment.ALL & ~Enrichment.MUTATIONS))
    needs_chemistry = Enrichment.LIGAND_CHEMISTRY in fields
    needs_quality = Enrichment.LIGAND_QUALITY in fields
    needs_affinity = Enrichment.BINDING_AFFINITIES in fields
    expected = Enrichment.NONE
    paths = [ENTRY_PATH]
    if needs_polymer:
        paths.append(POLYMER_PATH)
        expected |= Enrichment.MUTATIONS
    if needs_nonpolymer:
        paths.append(NONPOLYMER_PATH)
        expected |= Enrichment.LIGAND_NAMES
    if needs_chemistry:
        paths.append(CHEM_PATH)
        expected |= Enrichment.LIGAND_CHEMISTRY
    if needs_quality:
        paths.append(INSTANCE_PATH)
        expected |= Enrichment.LIGAND_QUALITY
    if needs_affinity:
        expected |= Enrichment.BINDING_AFFINITIES

    origin = rcsb_origin(rcsb_full_routes)
    async with make_rcsb(origin) as client:
        entry = await client.get_enriched_entry(PDB, fields=fields)
    assert entry is not None
    assert [_core_path(r) for r in origin.requests] == paths
    assert entry.enriched_fields == expected
    assert entry.mutations_count == ({"1": 3} if needs_polymer else None)
    assert entry.nonpolymer_names == ({"2": "M3A"} if needs_nonpolymer else None)
    assert (entry.polymer_records is not None) is needs_polymer
    assert (entry.nonpolymer_records is not None) is needs_nonpolymer
    assert (entry.ligand_smiles is not None) is needs_chemistry
    assert (entry.ligand_identifiers is not None) is needs_chemistry
    assert (entry.ligand_quality is not None) is needs_quality
    assert (entry.binding_affinities is not None) is needs_affinity
    if needs_chemistry:
        assert entry.ligand_smiles["M3A"]["smiles"] == M3A_SMILES
        assert entry.ligand_smiles["M3A"]["inchikey"] == M3A_INCHIKEY
        assert entry.ligand_identifiers["M3A"] == ChemComp.model_validate(
            rcsb_full_routes[CHEM_PATH]
        )
    if needs_quality:
        assert entry.ligand_quality["2"][0].identifiers.comp_id == "M3A"
    if needs_affinity:
        assert entry.binding_affinities["1"][0].comp_id == "M3A"


async def test_enrichment_none_keeps_entry(make_rcsb, rcsb_full_entry_payload):
    """Test that NONE makes no requests and does not modify an existing entry."""
    entry = RCSBEntry.model_validate(rcsb_full_entry_payload)
    before = entry.model_dump()
    async with make_rcsb(_unexpected_request) as client:
        assert await client.enrich(entry, fields=Enrichment.NONE) is entry
    assert entry.model_dump() == before
    assert entry.enriched_fields == Enrichment.NONE


@pytest.mark.parametrize("fields", [None, 0, True, "MUTATIONS"])
async def test_enrichment_rejects_invalid_flags(fields, make_rcsb, rcsb_entry_payload):
    """Test that invalid options are rejected before any request is made."""
    entry = RCSBEntry.model_validate(rcsb_entry_payload)
    async with make_rcsb(_unexpected_request) as client:
        with pytest.raises(TypeError, match="Enrichment"):
            await client.enrich(entry, fields=fields)
        with pytest.raises(TypeError, match="Enrichment"):
            await client.get_enriched_entry(PDB, fields=fields)
    assert entry.enriched_fields == Enrichment.NONE


async def test_progressive_enrichment_preserves_previous_fields(
    make_rcsb, rcsb_full_routes, rcsb_origin
):
    """Test that later enrichment adds fields without clearing previous results."""
    origin = rcsb_origin(rcsb_full_routes)
    async with make_rcsb(origin) as client:
        entry = await client.get_enriched_entry(PDB, fields=Enrichment.MUTATIONS)
        assert entry is not None
        polymer_records = entry.polymer_records
        assert await client.enrich(entry, fields=Enrichment.LIGAND_SMILES) is entry
        assert entry.enriched_fields == (
            Enrichment.MUTATIONS | Enrichment.LIGAND_NAMES | Enrichment.LIGAND_CHEMISTRY
        )
        assert entry.polymer_records is polymer_records
        assert entry.mutations_count == {"1": 3}
        assert entry.ligand_identifiers["M3A"] is not None
        assert entry.ligand_quality is None and entry.binding_affinities is None
        before = entry.model_dump()
        assert await client.enrich(entry, fields=Enrichment.NONE) is entry
        assert entry.model_dump() == before
    assert [_core_path(r) for r in origin.requests] == [
        ENTRY_PATH,
        POLYMER_PATH,
        NONPOLYMER_PATH,
        CHEM_PATH,
    ]


async def test_selective_enrichment_failure_keeps_previous_fields(
    make_rcsb, rcsb_full_routes, rcsb_origin
):
    """Test that failed selective enrichment commits neither dependencies nor flags."""
    routes = {**rcsb_full_routes, CHEM_PATH: httpx.Response(503)}
    origin = rcsb_origin(routes)
    async with make_rcsb(origin) as client:
        entry = await client.get_enriched_entry(PDB, fields=Enrichment.MUTATIONS)
        assert entry is not None
        before = entry.model_dump()
        with pytest.raises(TransientAPIError):
            await client.enrich(entry, fields=Enrichment.LIGAND_IDENTIFIERS)
    assert entry.model_dump() == before
    assert entry.enriched_fields == Enrichment.MUTATIONS
    assert [_core_path(r) for r in origin.requests] == [
        ENTRY_PATH,
        POLYMER_PATH,
        NONPOLYMER_PATH,
        CHEM_PATH,
    ]


async def test_enrichment_tracks_unavailable_affinity(
    make_rcsb, rcsb_full_routes, rcsb_origin
):
    """Test that a requested but unavailable affinity differs from unrequested data."""
    payload = dict(rcsb_full_routes[ENTRY_PATH])
    del payload["rcsb_primary_citation"]
    origin = rcsb_origin({**rcsb_full_routes, ENTRY_PATH: payload})
    async with make_rcsb(origin) as client:
        entry = await client.get_entry(PDB)
        assert entry is not None
        assert entry.binding_affinities is None
        assert entry.enriched_fields == Enrichment.NONE
        await client.enrich(entry, fields=Enrichment.BINDING_AFFINITIES)
    assert entry.binding_affinities is None
    assert entry.enriched_fields == (
        Enrichment.MUTATIONS | Enrichment.LIGAND_NAMES | Enrichment.BINDING_AFFINITIES
    )
    assert [_core_path(r) for r in origin.requests] == [
        ENTRY_PATH,
        POLYMER_PATH,
        NONPOLYMER_PATH,
    ]


async def test_selective_enrichment_ligand_free_entry(
    make_rcsb, rcsb_entry_without_ligands, rcsb_origin
):
    """Test that known absence completes ligand enrichment without extra requests."""
    origin = rcsb_origin({ENTRY_PATH: rcsb_entry_without_ligands})
    async with make_rcsb(origin) as client:
        entry = await client.get_enriched_entry(
            PDB, fields=Enrichment.LIGAND_QUALITY | Enrichment.LIGAND_CHEMISTRY
        )
    assert entry is not None
    assert entry.enriched_fields == (
        Enrichment.LIGAND_NAMES
        | Enrichment.LIGAND_QUALITY
        | Enrichment.LIGAND_CHEMISTRY
    )
    assert entry.nonpolymer_names == entry.nonpolymer_records == {}
    assert entry.ligand_smiles == entry.ligand_identifiers == entry.ligand_quality == {}
    assert entry.mutations_count is None and entry.binding_affinities is None
    assert [_core_path(r) for r in origin.requests] == [ENTRY_PATH]


async def test_enrichment_accessors(
    make_rcsb,
    rcsb_em_entry_payload,
    rcsb_full_routes,
    rcsb_origin,
):
    """Test that the public enrichment methods return mutations, ligand names and
    quality records.
    """
    entry = RCSBEntry.model_validate(rcsb_full_routes[ENTRY_PATH])
    async with make_rcsb(rcsb_origin(rcsb_full_routes)) as client:
        assert await client.mutations_count(entry) == {"1": 3}
        assert await client.nonpolymer_names(entry) == {"2": "M3A"}
        assert await client.ligand_quality(entry) == {
            "2": [
                NonpolymerEntityInstance.model_validate(rcsb_full_routes[INSTANCE_PATH])
            ]
        }
        assert (
            await client.ligand_quality(RCSBEntry.model_validate(rcsb_em_entry_payload))
            == {}
        )


@pytest.mark.parametrize("component", ["M3A", "CL"])
@pytest.mark.parametrize(
    "fields", [Enrichment.ALL, Enrichment.LIGAND_CHEMISTRY | Enrichment.LIGAND_QUALITY]
)
async def test_enrichment_multiple_ligand_entities(
    component,
    fields,
    make_rcsb,
    rcsb_routes,
    rcsb_patch,
    rcsb_origin,
):
    """Test that enrichment preserves each ligand entity and fetches each chemical
    component once.
    """
    entry = rcsb_patch(
        rcsb_routes[ENTRY_PATH], "rcsb_entry_info", nonpolymer_entity_count=2
    )
    entry = rcsb_patch(entry, ENTRY_IDS, non_polymer_entity_ids=["2", "3"])
    nonpoly = rcsb_patch(
        {**rcsb_routes[NONPOLYMER_PATH], "rcsb_id": "6OAV_3"},
        NONPOLYMER_IDS,
        asym_ids=["C"],
    )
    nonpoly = rcsb_patch(nonpoly, "pdbx_entity_nonpoly", comp_id=component)
    instance = rcsb_patch(
        {**rcsb_routes[INSTANCE_PATH], "rcsb_id": "6OAV.C"},
        INSTANCE_IDS,
        asym_id="C",
        entity_id="3",
        comp_id=component,
    )
    routes = {
        **rcsb_routes,
        ENTRY_PATH: entry,
        "nonpolymer_entity/6oav/3": nonpoly,
        "nonpolymer_entity_instance/6oav/C": instance,
        f"chemcomp/{component}": {**rcsb_routes[CHEM_PATH], "rcsb_id": component},
    }
    origin = rcsb_origin(routes)
    async with make_rcsb(origin) as client:
        result = await client.get_enriched_entry(PDB, fields=fields)
    assert result.nonpolymer_names == {"2": "M3A", "3": component}
    assert set(result.ligand_identifiers) == {"M3A", component}
    assert set(result.ligand_quality) == {"2", "3"}
    assert result.ligand_quality["3"][0].identifiers.comp_id == component
    assert result.ligand_quality["3"][0].validation_scores is None
    calls = [_core_path(r) for r in origin.requests]
    assert calls.count(f"chemcomp/{component}") == 1
    assert calls.count("nonpolymer_entity_instance/6oav/C") == 1


@pytest.mark.parametrize(
    "path, replacement, error",
    [
        (POLYMER_PATH, httpx.Response(404), PermanentAPIError),
        (CHEM_PATH, httpx.Response(404), PermanentAPIError),
        (INSTANCE_PATH, httpx.Response(404), PermanentAPIError),
        (INSTANCE_PATH, {"entity_id": "3"}, RCSBPayloadError),
        (INSTANCE_PATH, {"comp_id": "ATP"}, RCSBPayloadError),
    ],
)
async def test_enrichment_failure_keeps_entry(
    path,
    replacement,
    error,
    make_rcsb,
    rcsb_routes,
    rcsb_patch,
    rcsb_origin,
):
    """Test that failed enrichment leaves the original entry unchanged."""
    if isinstance(replacement, dict):
        replacement = rcsb_patch(
            rcsb_routes[INSTANCE_PATH], INSTANCE_IDS, **replacement
        )
    async with make_rcsb(rcsb_origin({**rcsb_routes, path: replacement})) as client:
        entry = await client.get_entry(PDB)
        before = entry.model_dump()
        with pytest.raises(error):
            await client.enrich(entry)
        assert entry.model_dump() == before


async def test_ligand_quality_requires_all_instances(
    make_rcsb,
    rcsb_routes,
    rcsb_patch,
    rcsb_origin,
):
    """Test that a missing ligand instance raises rather than returning partial
    quality data.
    """
    routes = {
        **rcsb_routes,
        NONPOLYMER_PATH: rcsb_patch(
            rcsb_routes[NONPOLYMER_PATH], NONPOLYMER_IDS, asym_ids=["aB", "C"]
        ),
    }
    async with make_rcsb(rcsb_origin(routes, missing_404=True)) as client:
        with pytest.raises(PermanentAPIError) as exc:
            await client.ligand_quality(
                RCSBEntry.model_validate(rcsb_routes[ENTRY_PATH])
            )
    assert exc.value.status_code == 404


async def test_failed_reenrichment_keeps_previous_results(
    make_rcsb,
    rcsb_routes,
    rcsb_origin,
):
    """Test that a failed second enrichment preserves the previously enriched entry."""
    routes = deepcopy(rcsb_routes)
    async with make_rcsb(rcsb_origin(routes)) as client:
        entry = await client.get_enriched_entry("6OAV")
        before = entry.model_dump()
        routes["chemcomp/M3A"] = httpx.Response(503)
        with pytest.raises(TransientAPIError):
            await client.enrich(entry)
        assert entry.model_dump() == before


@pytest.mark.parametrize("fields", [Enrichment.ALL, Enrichment.LIGAND_CHEMISTRY])
async def test_cancelled_enrichment_keeps_entry(
    fields, make_rcsb, rcsb_routes, rcsb_origin
):
    """Test that cancelling enrichment leaves the original entry unchanged."""
    reached = asyncio.Event()
    origin = rcsb_origin(rcsb_routes)

    async def handler(request):
        if request.url.path.endswith("/chemcomp/M3A"):
            reached.set()
            await asyncio.Event().wait()
        return origin(request)

    async with make_rcsb(handler) as client:
        entry = await client.get_entry("6OAV")
        before = entry.model_dump()
        task = asyncio.create_task(client.enrich(entry, fields=fields))
        try:
            await asyncio.wait_for(reached.wait(), 5)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert entry.model_dump() == before


@pytest.mark.parametrize("scores", [None, [], [{"RSCC": 0.0}]])
async def test_ligand_quality_missing_empty_and_zero(
    scores,
    make_rcsb,
    rcsb_routes,
    rcsb_origin,
):
    """Test that missing scores, empty score lists and zero scores remain distinct."""
    payload = {
        **rcsb_routes[INSTANCE_PATH],
        "rcsb_nonpolymer_instance_validation_score": scores,
    }
    async with make_rcsb(
        rcsb_origin({**rcsb_routes, "nonpolymer_entity_instance/6oav/aB": payload})
    ) as client:
        result = await client.get_enriched_entry("6OAV")
    actual = result.ligand_quality["2"][0].validation_scores
    if scores is None:
        assert actual is None
    elif scores == []:
        assert actual == []
    else:
        assert actual[0].rscc == 0.0


@pytest.mark.parametrize("cofactors,expected", [(None, None), ([], [])])
async def test_binding_affinity_missing_and_empty(
    cofactors,
    expected,
    make_rcsb,
    rcsb_routes,
    rcsb_origin,
):
    """Test that missing and empty cofactor lists remain distinct in the affinity
    results.
    """
    payload = {**rcsb_routes[POLYMER_PATH], "rcsb_target_cofactors": cofactors}
    async with make_rcsb(
        rcsb_origin({**rcsb_routes, "polymer_entity/6oav/1": payload})
    ) as client:
        result = await client.get_enriched_entry("6OAV")
    assert result.binding_affinities == {"1": expected}


async def test_ligand_free_entry_enrichment(
    make_rcsb,
    rcsb_polymer_payload,
    rcsb_entry_without_ligands,
    rcsb_origin,
):
    """Test that ligand-free entries have empty ligand data and require no chemical
    requests.
    """
    origin = rcsb_origin(
        {ENTRY_PATH: rcsb_entry_without_ligands, POLYMER_PATH: rcsb_polymer_payload}
    )
    async with make_rcsb(origin) as client:
        result = await client.get_enriched_entry("6OAV")
    assert result.has_ligands is False
    assert result.has_mutations is False
    assert (
        result.nonpolymer_names
        == result.ligand_identifiers
        == result.ligand_smiles
        == result.ligand_quality
        == result.binding_affinities
        == {}
    )
    assert [_core_path(r) for r in origin.requests] == [ENTRY_PATH, POLYMER_PATH]


def test_nonpolymer_names_require_component_id():
    """Test that an incomplete local entity cannot be silently omitted from ligand
    names.
    """
    # Local construction is intentionally allowed to be sparse, but a mapping
    # of retrieved entities must not silently drop such a record.
    with pytest.raises(ValueError, match="Missing component ID"):
        RCSBClient._names_from({"2": NonpolymerEntity()})


async def test_duplicate_local_entity_ids_rejected(make_rcsb, rcsb_routes, rcsb_origin):
    """Test that duplicate local polymer entity IDs are rejected rather than
    overwritten.
    """
    entry = RCSBEntry.model_validate(rcsb_routes[ENTRY_PATH])
    entry.rcsb_entry_container_identifiers.polymer_entity_ids.append("1")
    async with make_rcsb(rcsb_origin(rcsb_routes)) as client:
        with pytest.raises(RCSBPayloadError, match="Duplicate polymer entity ID"):
            await client.mutations_count(entry)


async def test_duplicate_ligand_instance_ids_rejected(
    make_rcsb,
    rcsb_routes,
    rcsb_origin,
):
    """Test that two nonpolymer entities cannot share the same asym ID."""
    payload = rcsb_routes[ENTRY_PATH]
    payload["rcsb_entry_info"]["nonpolymer_entity_count"] = 2
    payload["rcsb_entry_container_identifiers"]["non_polymer_entity_ids"] = ["2", "3"]
    routes = {
        **rcsb_routes,
        "nonpolymer_entity/6oav/3": {
            **rcsb_routes[NONPOLYMER_PATH],
            "rcsb_id": "6OAV_3",
        },
    }
    async with make_rcsb(rcsb_origin(routes)) as client:
        with pytest.raises(RCSBPayloadError, match="Duplicate instance ID"):
            await client.ligand_quality(RCSBEntry.model_validate(payload))


@pytest.mark.parametrize(
    "kind, case",
    [
        ("polymer", "missing"),
        ("nonpolymer", "missing"),
        ("polymer", "wrong_key"),
        ("polymer", "wrong_model"),
        ("polymer", "wrong_entry"),
        ("nonpolymer", "wrong_entry"),
    ],
)
async def test_supplied_entity_mapping_validation(
    kind,
    case,
    make_rcsb,
    rcsb_entry_payload,
    rcsb_polymer_payload,
    rcsb_nonpolymer_payload,
):
    """Test that supplied entity mappings are complete and match the expected model
    and entry.
    """
    if case == "missing":
        records = {}
    elif case == "wrong_key":
        records = {"9": PolymerEntity.model_validate(rcsb_polymer_payload)}
    elif case == "wrong_model":
        records = {"1": NonpolymerEntity.model_validate(rcsb_nonpolymer_payload)}
    elif kind == "polymer":
        records = {
            "1": PolymerEntity.model_validate(
                {**rcsb_polymer_payload, "rcsb_id": "1ABC_1"}
            )
        }
    else:
        records = {
            "2": NonpolymerEntity.model_validate(
                {**rcsb_nonpolymer_payload, "rcsb_id": "1ABC_2"}
            )
        }
    entry = RCSBEntry.model_validate(rcsb_entry_payload)
    async with make_rcsb(_unexpected_request) as client:
        with pytest.raises(RCSBPayloadError):
            if kind == "polymer":
                await client.binding_affinities(entry, polymers=records)
            else:
                await client.ligand_quality(entry, nonpolymers=records)


async def test_supplied_instance_ids_revalidated(
    make_rcsb,
    rcsb_entry_payload,
    rcsb_nonpolymer_payload,
):
    """Test that in-place edits to supplied instance IDs are validated before
    retrieval.
    """
    entry = RCSBEntry.model_validate(rcsb_entry_payload)
    record = NonpolymerEntity.model_validate(rcsb_nonpolymer_payload)
    record.rcsb_nonpolymer_entity_container_identifiers.asym_ids.append("aB")
    async with make_rcsb(_unexpected_request) as client:
        with pytest.raises(RCSBPayloadError, match="duplicate"):
            await client.ligand_quality(entry, nonpolymers={"2": record})


async def test_binding_affinities_use_verified_component_ids(
    make_rcsb,
    rcsb_entry_payload,
    rcsb_polymer_payload,
    rcsb_cofactor_payload,
    rcsb_nonpolymer_payload,
):
    """Test that supplied ligand names cannot override the verified chemical component
    ID.
    """
    entry = RCSBEntry.model_validate(
        {**rcsb_entry_payload, "nonpolymer_names": {"2": "ATP"}}
    )
    polymer = PolymerEntity.model_validate(
        {**rcsb_polymer_payload, COFACTORS: [rcsb_cofactor_payload]}
    )
    async with make_rcsb(_unexpected_request) as client:
        result = await client.binding_affinities(
            entry,
            polymers={"1": polymer},
            nonpolymers={"2": NonpolymerEntity.model_validate(rcsb_nonpolymer_payload)},
        )
    assert result["1"][0].comp_id == "M3A"


# Structure downloads are opaque text, not molecular parsing.


@pytest.mark.parametrize(
    "pdb_id, paths, expected_format",
    [
        ("6OAV", ["6oav.pdb"], "pdb"),
        ("pdb_00006oav", ["6oav.pdb"], "pdb"),
        ("6OAV", ["6oav.pdb", "6oav.cif"], "cif"),
        ("pdb_12345678", ["pdb_12345678.cif"], "cif"),
    ],
)
async def test_structure_download_and_fallback(
    pdb_id,
    paths,
    expected_format,
    make_rcsb,
    mock_origin,
):
    """Test that structure downloads preserve the text and fall back from PDB to mmCIF
    on 404.
    """
    body = "opaque text, not a parsed structure\r\n"
    replies = [httpx.Response(404)] * (len(paths) - 1)
    origin = mock_origin.sequence(*replies, httpx.Response(200, content=body.encode()))
    async with make_rcsb(origin) as client:
        assert await client.get_structure(pdb_id) == (body, expected_format)
    assert [r.url.path.rsplit("/", 1)[-1] for r in origin.requests] == paths


@pytest.mark.parametrize(
    "status, headers, body",
    [
        (206, {}, b"partial download"),
        (204, {}, b""),
        (200, {"content-range": "bytes 0-3/10"}, b"part"),
        (200, {"content-type": "text/html"}, b"<html>error</html>"),
        (200, {}, b"\xff"),
    ],
)
async def test_structure_parse_error_does_not_fall_back(
    status,
    headers,
    body,
    make_rcsb,
    mock_origin,
):
    """Test that unusable structure responses raise without trying another file
    format.
    """
    origin = mock_origin.reply(status, headers=headers, content=body)
    async with make_rcsb(origin) as client:
        with pytest.raises(ResponseParseError) as exc:
            await client.get_structure(PDB)
    assert exc.value.response.content == body
    assert exc.value.status_code == status and origin.calls == 1
    assert isinstance(exc.value.original_error, ValueError)


@pytest.mark.parametrize("statuses", [(403,), (404, 403)])
async def test_structure_permanent_error_propagates(statuses, make_rcsb, mock_origin):
    """Test that a non-404 HTTP failure raises instead of returning a missing
    structure.
    """
    origin = mock_origin.sequence(*(httpx.Response(status) for status in statuses))
    async with make_rcsb(origin) as client:
        with pytest.raises(PermanentAPIError) as exc:
            await client.get_structure(PDB)
    assert exc.value.status_code == 403 and origin.calls == len(statuses)


async def test_structure_not_found(make_rcsb, mock_origin):
    """Test that missing PDB and mmCIF files return None."""
    origin = mock_origin.reply(404)
    async with make_rcsb(origin) as client:
        assert await client.get_structure("9ZZZ") is None
    assert [r.url.path.rsplit("/", 1)[-1] for r in origin.requests] == [
        "9zzz.pdb",
        "9zzz.cif",
    ]


# Actual persistent-cache tests (mocked origin, no live API calls).
@pytest.mark.parametrize(
    "body, media",
    [
        (b'{"rcsb_id":', "application/json"),
        (b"<html>maintenance</html>", "text/html"),
        (b'{"bad":"\xff"}', "application/json"),
        (None, "application/json"),
    ],
)
async def test_unusable_cached_body_is_replaced(
    body,
    media,
    cached_rcsb,
    mock_origin,
    rcsb_entry_payload,
):
    """Test that unusable responses are replaced and the valid entry is subsequently
    cached.
    """
    if body is None:
        body = json.dumps(rcsb_entry_payload).encode()[:-1] + b',"rcsb_id":"6OAV"}'
    origin = mock_origin.sequence(
        httpx.Response(200, content=body, headers={"Content-Type": media}),
        httpx.Response(200, json=rcsb_entry_payload),
    )
    async with cached_rcsb(origin) as client:
        with pytest.raises(ResponseParseError):
            await client.get_entry(PDB)
        assert (await client.get_entry(PDB)).pdb_id == PDB
        assert (await client.get_entry(PDB)).pdb_id == PDB
    assert origin.calls == 2


@pytest.mark.parametrize("policy", [AlwaysCachePolicy, RFCCachePolicy])
async def test_invalid_record_is_not_cached(
    policy, cached_rcsb, mock_origin, rcsb_entry_payload
):
    """Test that invalid identities are rejected before cache admission."""
    payload = {**rcsb_entry_payload, "rcsb_id": "1ABC"}
    headers = {"cache-control": "max-age=60"}
    origin = mock_origin.sequence(
        httpx.Response(200, json=payload, headers=headers),
        httpx.Response(200, json=rcsb_entry_payload, headers=headers),
    )
    async with cached_rcsb(origin, policy=policy) as client:
        with pytest.raises(RCSBPayloadError) as exc:
            await client.get_entry(PDB)
        assert exc.value.payload == payload
        assert origin.calls == 1
        assert (await client.get_entry(PDB)).pdb_id == PDB
        assert (await client.get_entry(PDB)).pdb_id == PDB
    assert origin.calls == 2


@pytest.mark.parametrize("policy", [AlwaysCachePolicy, RFCCachePolicy])
async def test_invalid_cached_record_is_refreshed(
    policy, cached_rcsb, mock_origin, rcsb_entry_payload
):
    """Test that an invalid record cached through a raw GET is replaced once."""
    headers = {"cache-control": "max-age=60"}
    bad = {**rcsb_entry_payload, "rcsb_id": "1ABC"}
    origin = mock_origin.sequence(
        httpx.Response(200, json=bad, headers=headers),
        httpx.Response(200, json=rcsb_entry_payload, headers=headers),
    )
    async with cached_rcsb(origin, policy=policy) as client:
        assert (await client._get(f"core/{ENTRY_PATH}")).json() == bad
        assert (await client.get_entry(PDB)).pdb_id == PDB
        assert (await client.get_entry(PDB)).pdb_id == PDB
    assert origin.calls == 2


async def test_invalid_cache_replacement_is_not_retried(
    cached_rcsb, mock_origin, rcsb_entry_payload
):
    """Test that a failed semantic cache refresh does not loop."""
    bad = {**rcsb_entry_payload, "rcsb_id": "1ABC"}
    origin = mock_origin.reply(200, json=bad)
    async with cached_rcsb(origin) as client:
        await client._get(f"core/{ENTRY_PATH}")
        with pytest.raises(RCSBPayloadError):
            await client.get_entry(PDB)
        assert origin.calls == 2
        with pytest.raises(RCSBPayloadError):
            await client.get_entry(PDB)
    assert origin.calls == 3


async def test_invalid_structure_is_not_cached(cached_rcsb, mock_origin):
    """Test that invalid structure responses cannot poison the file cache."""
    origin = mock_origin.sequence(
        httpx.Response(
            200, text="<html>error</html>", headers={"content-type": "text/html"}
        ),
        httpx.Response(200, text="ATOM coordinates"),
    )
    async with cached_rcsb(origin) as client:
        with pytest.raises(ResponseParseError):
            await client.get_structure(PDB)
        assert await client.get_structure(PDB) == ("ATOM coordinates", "pdb")
        assert await client.get_structure(PDB) == ("ATOM coordinates", "pdb")
    assert origin.calls == 2


@pytest.mark.parametrize("compressed", [False, True])
async def test_cache_returns_independent_models(
    compressed,
    cached_rcsb,
    mock_origin,
    rcsb_entry_payload,
):
    """Test that cached responses produce independent models, including compressed
    responses.
    """
    if compressed:
        origin = mock_origin.reply(
            200,
            content=gzip.compress(json.dumps(rcsb_entry_payload).encode()),
            headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
        )
    else:
        origin = mock_origin.reply(200, json=rcsb_entry_payload)
    async with cached_rcsb(origin) as client:
        first = await client.get_entry(PDB)
        first.rcsb_entry_info.resolution = [5.0]
        second = await client.get_entry(PDB)
    assert (
        first is not second and first.resolution == 5.0 and second.resolution == 1.939
    )
    assert origin.calls == 1


async def test_multiple_clients_share_entry_cache(
    cached_rcsb,
    mock_origin,
    rcsb_entry_payload,
):
    """Test that cached entries remain distinct by PDB ID and are reused across
    clients.
    """

    def respond(_, request):
        return httpx.Response(
            200,
            json={
                **rcsb_entry_payload,
                "rcsb_id": request.url.path.rsplit("/", 1)[-1].upper(),
            },
        )

    origin = mock_origin(respond)
    async with cached_rcsb(origin) as client:
        a, b = await asyncio.gather(client.get_entry(PDB), client.get_entry("1ABC"))
    async with cached_rcsb(origin) as client:
        c, d = await client.get_entry(PDB), await client.get_entry("1ABC")
    assert (a.pdb_id, b.pdb_id, c.pdb_id, d.pdb_id) == (PDB, "1ABC", PDB, "1ABC")
    assert origin.calls == 2


async def test_progressive_enrichment_reuses_cached_dependencies(
    cached_rcsb, rcsb_full_routes, rcsb_origin
):
    """Test that a later enrichment reuses an already cached nonpolymer response."""
    origin = rcsb_origin(rcsb_full_routes)
    async with cached_rcsb(origin) as client:
        entry = await client.get_enriched_entry(PDB, fields=Enrichment.LIGAND_QUALITY)
        assert entry is not None
        quality = entry.ligand_quality
        await client.enrich(entry, fields=Enrichment.LIGAND_CHEMISTRY)
    assert entry.ligand_quality is quality
    assert entry.enriched_fields == (
        Enrichment.LIGAND_NAMES
        | Enrichment.LIGAND_QUALITY
        | Enrichment.LIGAND_CHEMISTRY
    )
    assert [_core_path(r) for r in origin.requests] == [
        ENTRY_PATH,
        NONPOLYMER_PATH,
        INSTANCE_PATH,
        CHEM_PATH,
    ]


async def test_repeat_entry_get_without_cache_headers(
    cached_rcsb,
    mock_origin,
    tmp_path,
    rcsb_entry_payload,
):
    """Test that AlwaysCachePolicy and RFCCachePolicy handle repeated entry requests
    as expected.
    """
    origin = mock_origin.reply(200, json=rcsb_entry_payload)
    async with cached_rcsb(origin) as client:
        assert (
            (await client.get_entry(PDB)).resolution
            == (await client.get_entry(PDB)).resolution
            == 1.939
        )
    assert (tmp_path / "c.db").exists() and origin.calls == 1
    async with cached_rcsb(origin, policy=RFCCachePolicy) as client:
        assert (
            (await client.get_entry(PDB)).resolution
            == (await client.get_entry(PDB)).resolution
            == 1.939
        )
    assert origin.calls == 3


# Live smoke tests: schema compatibility, not repeat coverage of mocked cases.
@pytest.mark.live
async def test_live_entry_and_enrichment(rcsb):
    """Test entry retrieval, enrichment and ligand metadata against the live RCSB API."""
    entry = await rcsb.get_entry(PDB)
    extended = await rcsb.get_entry("pdb_00006oav")
    assert entry is not None and extended is not None
    assert entry.pdb_id.lower() == extended.pdb_id.lower() and entry.is_xray
    assert entry.entity_ids["polymer"] == ["1"]
    assert entry.entity_ids["nonpolymer"][0] == "2" and entry.has_ligands
    assert await rcsb.enrich(entry) is entry
    assert entry.mutations_count["1"] == 3 and entry.has_mutations
    assert entry.nonpolymer_names == await rcsb.nonpolymer_names(entry)
    assert "M3A" in entry.nonpolymer_names.values()
    assert entry.rcsb_primary_citation.pubmed_id == PMID
    assert entry.rcsb_primary_citation.doi == "10.1021/acs.jmedchem.0c00192"
    assert entry.quality_metrics["resolution"] == 1.939
    assert entry.quality_metrics["r_free"] == 0.236
    assert await rcsb.get_ligand_smiles("M3A") == {
        "smiles": M3A_SMILES,
        "stereo_smiles": M3A_SMILES,
        "inchikey": M3A_INCHIKEY,
    }
    assert await rcsb.get_ligand_inchikey("M3A") == M3A_INCHIKEY
    raw = await rcsb._get_chemcomp("M3A")
    assert RCSBClient.extract_inchikey(entry.ligand_identifiers["M3A"]) == M3A_INCHIKEY
    assert (
        entry.ligand_identifiers["M3A"].rcsb_chem_comp_related
        == raw.rcsb_chem_comp_related
    )
    (instance,) = [
        i
        for rows in entry.ligand_quality.values()
        for i in rows
        if i.identifiers.comp_id == "M3A"
    ]
    ids = instance.identifiers
    assert (ids.asym_id, ids.auth_asym_id, ids.auth_seq_id) == ("B", "A", "901")
    assert entry.binding_affinities is not None
    for affinities in entry.binding_affinities.values():
        for a in affinities or []:
            assert a.comp_id in entry.nonpolymer_names.values()
            assert a.value_type in {"pAC50", "pEC50", "pIC50", "pKd", "pKi"}
            assert a.source in {"ChEMBL", "DrugBank", "Pharos"}


@pytest.mark.live
@pytest.mark.parametrize(
    "pdb_id,fmt", [(PDB, "pdb"), ("pdb_00006oav", "pdb"), ("10AD", "cif")]
)
async def test_live_structure_download(rcsb, pdb_id, fmt):
    """Test that the live file service returns nonempty structures in the expected
    format.
    """
    result = await rcsb.get_structure(pdb_id)
    assert result is not None and result[0] and result[1] == fmt


@pytest.mark.live
async def test_live_extended_component_ids_and_ions(rcsb):
    """Test that live enrichment retains extended chemical component IDs and ions."""
    entry = await rcsb.get_enriched_entry("10AD")
    assert entry is not None
    assert set(entry.ligand_smiles) == set(entry.nonpolymer_names.values())
    assert {"CA", "MG", "A1E02"} <= set(entry.ligand_smiles)


async def test_enrichment_invalidates_changed_dependencies(
    make_rcsb, rcsb_full_routes, rcsb_origin
):
    """Test that changed ligand records invalidate dependent enrichment only."""
    routes = deepcopy(rcsb_full_routes)
    origin = rcsb_origin(routes)
    async with make_rcsb(origin) as client:
        entry = await client.get_enriched_entry(PDB)
        assert entry is not None
        polymers = entry.polymer_records
        routes[NONPOLYMER_PATH][NONPOLYMER_IDS]["asym_ids"] = ["C"]
        await client.enrich(entry, fields=Enrichment.LIGAND_NAMES)
    assert entry.polymer_records is polymers
    assert entry.ligand_quality is None
    assert entry.ligand_smiles is None and entry.ligand_identifiers is None
    assert entry.binding_affinities is None
    assert entry.enriched_fields == Enrichment.MUTATIONS | Enrichment.LIGAND_NAMES
    assert [_core_path(r) for r in origin.requests][-1] == NONPOLYMER_PATH
    assert len(origin.requests) == 6


@pytest.mark.live
async def test_live_selective_enrichment(rcsb):
    """Test that selective enrichment works with actual RCSB records."""
    entry = await rcsb.get_enriched_entry(PDB, fields=Enrichment.MUTATIONS)
    assert entry is not None and entry.mutations_count == {"1": 3}
    assert entry.ligand_quality is None and entry.ligand_identifiers is None
    await rcsb.enrich(entry, fields=Enrichment.LIGAND_CHEMISTRY)
    assert entry.mutations_count == {"1": 3}
    assert "M3A" in entry.ligand_identifiers
    assert entry.ligand_quality is None
    assert entry.enriched_fields == (
        Enrichment.MUTATIONS | Enrichment.LIGAND_NAMES | Enrichment.LIGAND_CHEMISTRY
    )


@pytest.mark.parametrize("valid", [False, True])
async def test_endpoint_validation_marks_response_for_storage(
    valid, mock_origin, rcsb_entry_payload
):
    """Test that endpoint checks mark invalid responses before cache admission."""
    payload = {**rcsb_entry_payload, "rcsb_id": PDB if valid else "1ABC"}
    origin = mock_origin.reply(200, json=payload)

    def factory(**kwargs):
        return httpx.AsyncClient(
            transport=_MarkUnusable(httpx.MockTransport(origin)), **kwargs
        )

    async with RCSBClient(client_factory=factory) as client:
        if valid:
            assert (await client.get_entry(PDB)).pdb_id == PDB
        else:
            with pytest.raises(RCSBPayloadError) as exc:
                await client.get_entry(PDB)
            assert exc.value.response.headers["cache-control"] == "no-store"
            assert exc.value.response.headers["x-reqadence-unusable"] == "1"
    assert origin.calls == 1


async def test_semantic_refresh_uses_cached_timestamp(
    make_rcsb, mock_origin, rcsb_entry_payload
):
    """Test that semantic validation refreshes a bad cached response once."""
    bad = {**rcsb_entry_payload, "rcsb_id": "1ABC"}

    def respond(n, request):
        if n == 1:
            return httpx.Response(
                200,
                json=bad,
                extensions={
                    _call_context.FROM_CACHE: True,
                    _call_context.CACHED_AT: 123.0,
                },
            )
        assert _call_context.cache_refresh_cutoff() == 123.0
        return httpx.Response(200, json=rcsb_entry_payload)

    origin = mock_origin(respond)
    async with make_rcsb(origin) as client:
        assert (await client.get_entry(PDB)).pdb_id == PDB
    assert origin.calls == 2
    assert _call_context.cache_refresh_cutoff() is None


async def test_rcsb_parse_error_preserves_original_error(make_rcsb, mock_origin):
    """Test that RCSBClient JSON parse failures populate ResponseParseError.original_error."""
    origin = mock_origin.reply(200, content=b"{invalid")
    async with make_rcsb(origin) as client:
        with pytest.raises(ResponseParseError) as exc:
            await client.get_entry(PDB)
    assert isinstance(exc.value.original_error, ValueError)
    assert exc.value.__cause__ is exc.value.original_error


async def test_structure_download_sets_text_accept_header(make_rcsb, mock_origin):
    """Test that structure downloads request text/plain instead of application/json."""
    origin = mock_origin.reply(200, content=b"ATOM      1  N   ALA A   1\n")
    async with make_rcsb(origin) as client:
        result = await client.get_structure(PDB)
    assert result == ("ATOM      1  N   ALA A   1\n", "pdb")
    assert origin.requests[0].headers["accept"] == "text/plain, */*"


async def test_get_ligand_inchikey_and_public_exports(
    make_rcsb, rcsb_full_routes, rcsb_origin
):
    """Test get_ligand_inchikey and that RCSB model types are exported from reqadence.api.rcsb."""
    import reqadence.api.rcsb as rcsb_pkg

    for name in (
        "BindingAffinity",
        "ChemComp",
        "ChemCompRelated",
        "Enrichment",
        "LigandValidationScore",
        "NonpolymerEntity",
        "NonpolymerEntityInstance",
        "PolymerEntity",
        "RCSBEntry",
        "TargetCofactor",
    ):
        assert hasattr(rcsb_pkg, name)
        assert name in rcsb_pkg.__all__

    async with make_rcsb(rcsb_origin(rcsb_full_routes)) as client:
        assert await client.get_ligand_inchikey("m3a") == M3A_INCHIKEY
