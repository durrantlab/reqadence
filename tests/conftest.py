# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""Shared pytest fixtures and HTTP test utilities."""

import json
import os
import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Self

import httpx
import pytest
import pytest_asyncio
from aiolimiter import AsyncLimiter
from loguru import logger

from reqadence import enable_logging
from reqadence.api.base import BaseAPI, ClientConfig
from reqadence.api.cache import AlwaysCachePolicy
from reqadence.api.rcsb import RCSBClient
from reqadence.api.retry import RetryPolicy

TEST_DIR = os.path.dirname(__file__)
BASE_URL = "https://example.test"


@pytest.fixture(scope="session", autouse=True)
def turn_on_logging():
    """Enable logging for the test session."""
    enable_logging(10)


@pytest.fixture
def sleep_recorder():
    """An async ``sleep`` function that records the delays it was called with."""
    calls: list[float] = []

    async def sleep(delay: float) -> None:
        calls.append(delay)

    setattr(sleep, "calls", calls)
    return sleep


@pytest.fixture
def log_lines():
    """Every log line reqadence writes during the test, at any level."""
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level=0)
    try:
        yield lines
    finally:
        logger.remove(sink)


type Result = httpx.Response | Awaitable[httpx.Response]
type Responder = Callable[[int, httpx.Request], Result]
type Handler = Callable[[httpx.Request], Result]
type Reply = httpx.Response | type[httpx.RequestError]


class _MockOrigin:
    """Record each network attempt and provide a response for it."""

    def __init__(self, respond: Responder) -> None:
        self.requests: list[httpx.Request] = []
        self._respond = respond

    @property
    def calls(self) -> int:
        return len(self.requests)

    def __call__(self, request: httpx.Request) -> Result:
        self.requests.append(request)
        return self._respond(self.calls, request)

    @staticmethod
    def _resolve(reply: Reply, request: httpx.Request) -> httpx.Response:
        if isinstance(reply, httpx.Response):
            return reply
        raise reply("simulated transport failure", request=request)

    @classmethod
    def reply(cls, status: int = 200, **kwargs: Any) -> Self:
        """Return a fresh response with the same content on every request."""
        return cls(lambda n, r: httpx.Response(status, **kwargs))

    @classmethod
    def counting(cls, headers: dict[str, str] | None = None) -> Self:
        """Return the network call number in a JSON response."""
        return cls(lambda n, r: httpx.Response(200, json={"call": n}, headers=headers))

    @classmethod
    def sequence(cls, *replies: Reply) -> Self:
        """Consume responses or exceptions in order; reject unexpected requests."""

        def respond(n: int, request: httpx.Request) -> httpx.Response:
            assert n <= len(replies), (
                f"Unexpected origin request #{n}: {request.method} {request.url}"
            )
            return cls._resolve(replies[n - 1], request)

        return cls(respond)

    @classmethod
    def routes(
        cls,
        replies: Mapping[str, Reply],
        *,
        key: Callable[[httpx.Request], str] = lambda r: r.url.path,
    ) -> Self:
        """Select a reply by path or another request attribute.

        Response templates must have buffered, uncompressed bodies. Use sequence()
        for one-shot or compressed responses, or a custom responder for dynamic data.
        """

        def respond(n: int, request: httpx.Request) -> httpx.Response:
            route = key(request)
            assert route in replies, (
                f"Unexpected origin route {route!r}: {request.method} {request.url}"
            )
            reply = cls._resolve(replies[route], request)
            return httpx.Response(
                reply.status_code, content=reply.content, headers=reply.headers
            )

        return cls(respond)

    @classmethod
    def fail_then_succeed(
        cls,
        fail_times: int,
        status: int | type[httpx.RequestError] = 429,
        *,
        headers: dict[str, str] | None = None,
    ) -> Self:
        """Fail a fixed number of times, then return successful JSON."""

        def respond(n: int, request: httpx.Request) -> httpx.Response:
            if n <= fail_times:
                if isinstance(status, int):
                    return httpx.Response(status, headers=headers)
                return cls._resolve(status, request)
            return httpx.Response(200, json={"ok": True})

        return cls(respond)


class _CountingLimiter(AsyncLimiter):
    """Count acquisitions without meaningfully throttling the tests."""

    def __init__(self) -> None:
        super().__init__(10_000, 1)
        self.taken = 0

    async def acquire(self, amount: float = 1) -> None:
        self.taken += 1
        await super().acquire(amount)


def _mock_factory(handler: Handler) -> Callable[..., httpx.AsyncClient]:
    """Create an HTTPX client factory backed by a mock transport."""

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), **kwargs)

    return factory


def _cache_factory(tmp_path: Path, handler: Handler, policy=None, **options: Any):
    """Use a real cache policy and a test-local database with a mocked origin."""
    policy = AlwaysCachePolicy if policy is None else policy
    return policy(database_path=str(tmp_path / "c.db"), **options).build_client_factory(
        next_transport=httpx.MockTransport(handler)
    )


def _make_api(
    handler: Handler | None = None,
    *,
    base_url: str = BASE_URL,
    config: ClientConfig | None = None,
    client_factory: Callable[..., httpx.AsyncClient] | None = None,
    sleep=None,
    rate_limiter: AsyncLimiter | None = None,
) -> BaseAPI:
    """Build a client; keep real defaults unless a test explicitly overrides them."""
    if handler is not None and client_factory is not None:
        raise ValueError("Pass either a handler or a client factory, not both")
    if client_factory is None:
        client_factory = _mock_factory(
            handler if handler is not None else _MockOrigin.reply()
        )
    extra = {"sleep": sleep} if sleep is not None else {}
    return BaseAPI(
        base_url,
        config=config,
        client_factory=client_factory,
        rate_limiter=rate_limiter,
        **extra,
    )


def _retrying_api(handler: Handler, sleep, **retry_overrides: Any) -> BaseAPI:
    """Build a client with deterministic jitter and a recorded retry sleep."""
    config = ClientConfig(
        retry_policy=RetryPolicy(random_gen=random.Random(0), **retry_overrides)
    )
    return _make_api(handler, config=config, sleep=sleep)


def _assert_secrets_not_cached(tmp_path: Path, secrets: Sequence[str]) -> None:
    """Check all cache files for the supplied synthetic secrets."""
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files
    for path in files:
        contents = path.read_bytes()
        assert all(secret.encode() not in contents for secret in secrets)


def _cached_api(
    tmp_path: Path,
    origin: Handler,
    policy=None,
    *,
    cache_options: Mapping[str, Any] | None = None,
    **client_options: Any,
) -> BaseAPI:
    """Build one cached client; use _cache_factory for multi-client tests."""
    factory = _cache_factory(tmp_path, origin, policy, **(cache_options or {}))
    return _make_api(client_factory=factory, **client_options)


@pytest.fixture
def mock_origin():
    """Factory for fixed, scripted or request-dependent mock responses."""
    return _MockOrigin


@pytest.fixture
def counting_limiter():
    """A fresh limiter that records acquisitions for each test."""
    return _CountingLimiter()


@pytest.fixture
def mock_factory():
    """Build an HTTPX client factory around a mock origin."""
    return _mock_factory


@pytest.fixture
def make_api():
    """Build an API client without overriding production defaults."""
    return _make_api


@pytest.fixture
def retrying_api(sleep_recorder):
    """Build a client with deterministic jitter and recorded retry delays."""
    return partial(_retrying_api, sleep=sleep_recorder)


@pytest.fixture
def cache_factory(tmp_path):
    """Build a cache factory using the test's isolated database."""
    return partial(_cache_factory, tmp_path)


@pytest.fixture
def cached_api(tmp_path):
    """Build a cached client using the test's isolated database."""
    return partial(_cached_api, tmp_path)


@pytest.fixture
def assert_secrets_not_cached(tmp_path):
    """Check the test's cache files for synthetic credentials."""
    return partial(_assert_secrets_not_cached, tmp_path)


def _make_rcsb(
    handler: Handler,
    *,
    attempts: int = 1,
    sleep: Callable[[float], Awaitable[None]],
) -> RCSBClient:
    """Build an RCSB client with a mock origin and recorded retry delays."""
    config = ClientConfig(
        retry_policy=RetryPolicy(max_attempts=attempts, initial_backoff=0)
    )
    return RCSBClient(client_factory=_mock_factory(handler), config=config, sleep=sleep)


def _cached_rcsb(tmp_path: Path, handler: Handler, **options: Any) -> RCSBClient:
    """Build an RCSB client using the test's isolated cache database."""
    return RCSBClient(
        client_factory=_cache_factory(tmp_path, handler, **options),
        config=ClientConfig(retry_policy=RetryPolicy(max_attempts=1)),
    )


def _rcsb_origin(
    routes: Mapping[str, object], *, missing_404: bool = False
) -> _MockOrigin:
    """Build a mock origin from RCSB payloads or HTTP response templates."""

    def respond(n: int, request: httpx.Request) -> httpx.Response:
        path = request.url.path.split("/core/", 1)[-1]
        if path not in routes and missing_404:
            return httpx.Response(404)
        assert path in routes, f"Unexpected request: {request.url}"
        value = routes[path]
        if isinstance(value, httpx.Response):
            return httpx.Response(
                value.status_code, content=value.content, headers=value.headers
            )
        return httpx.Response(
            200,
            content=json.dumps(value).encode(),
            headers={"content-type": "application/json"},
        )

    return _MockOrigin(respond)


@pytest.fixture
def make_rcsb(sleep_recorder):
    """Build a mocked RCSB client with recorded retry delays."""
    return partial(_make_rcsb, sleep=sleep_recorder)


@pytest.fixture
def cached_rcsb(tmp_path):
    """Build a cached RCSB client using a test-local database."""
    return partial(_cached_rcsb, tmp_path)


@pytest.fixture
def rcsb_origin():
    """Build an origin that records requests and serves RCSB payloads by path."""
    return _rcsb_origin


@pytest_asyncio.fixture
async def rcsb():
    """Open and close an uncached RCSB client for live integration tests."""
    async with RCSBClient(client_factory=httpx.AsyncClient) as client:
        yield client


# RCSB response fixtures. Values are illustrative unless independently verified.
_RCSB_PDB = "6OAV"
_RCSB_ENTRY_PATH = "entry/6oav"
_RCSB_POLYMER_PATH = "polymer_entity/6oav/1"
_RCSB_NONPOLYMER_PATH = "nonpolymer_entity/6oav/2"
_RCSB_INSTANCE_PATH = "nonpolymer_entity_instance/6oav/aB"
_RCSB_CHEM_PATH = "chemcomp/M3A"
_RCSB_ENTRY_IDS = "rcsb_entry_container_identifiers"
_RCSB_NONPOLYMER_IDS = "rcsb_nonpolymer_entity_container_identifiers"
_RCSB_INSTANCE_IDS = "rcsb_nonpolymer_entity_instance_container_identifiers"
_RCSB_SCORES = "rcsb_nonpolymer_instance_validation_score"
_RCSB_COFACTORS = "rcsb_target_cofactors"
_RCSB_M3A_SMILES = "c1ccc(cc1)NC(=O)n2c(nc(n2)Nc3ccc(cc3)C#N)N"
_RCSB_M3A_INCHIKEY = "CYMJSSGSRPDYFG-UHFFFAOYSA-N"
_RCSB_PMID = 32329617


@pytest.fixture
def rcsb_entry_payload():
    """A minimal valid X-ray entry response."""
    return {
        "rcsb_id": _RCSB_PDB,
        "exptl": [{"method": "X-RAY DIFFRACTION"}],
        "rcsb_entry_info": {
            "resolution_combined": [1.939],
            "inter_mol_covalent_bond_count": 0,
            "nonpolymer_entity_count": 1,
        },
        _RCSB_ENTRY_IDS: {"polymer_entity_ids": ["1"], "non_polymer_entity_ids": ["2"]},
        "rcsb_primary_citation": {"pdbx_database_id_PubMed": _RCSB_PMID},
    }


@pytest.fixture
def rcsb_full_entry_payload(rcsb_entry_payload):
    """The entry with refinement, geometry and citation metadata."""
    return {
        **rcsb_entry_payload,
        "rcsb_entry_info": {
            **rcsb_entry_payload["rcsb_entry_info"],
            "deposited_polymer_entity_instance_count": 1,
            "deposited_unmodeled_polymer_monomer_count": 5,
            "deposited_hydrogen_atom_count": 0,
        },
        "refine": [
            {
                "ls_R_factor_R_work": 0.2001,
                "ls_R_factor_R_free": 0.236,
                "correlation_coeff_Fo_to_Fc": 0.93,
                "correlation_coeff_Fo_to_Fc_free": 0.91,
            }
        ],
        "pdbx_vrpt_summary_geometry": [
            {
                "clashscore": 4.25,
                "percent_ramachandran_outliers": 0.0,
                "percent_rotamer_outliers": 1.2,
                "bonds_RMSZ": 0.31,
                "angles_RMSZ": 0.52,
            }
        ],
        "pdbx_vrpt_summary_diffraction": [
            {
                "Wilson_B_estimate": 29.663,
                "DCC_R": 0.201,
                "DCC_Rfree": 0.238,
                "Fo_Fc_correlation": 0.95,
                "percent_RSRZ_outliers": 2.5,
                "data_completeness": 98.1,
                "data_anisotropy": 0.25,
            }
        ],
        "exptl_crystal_grow": [
            {
                "method": "VAPOR DIFFUSION, SITTING DROP",
                "pH": 7.5,
                "temp": 293,
                "pdbx_details": "PEG 3350, HEPES pH 7.5",
            }
        ],
        "rcsb_primary_citation": {
            "pdbx_database_id_PubMed": _RCSB_PMID,
            "pdbx_database_id_DOI": "10.1021/acs.jmedchem.0c00192",
        },
    }


@pytest.fixture
def rcsb_em_entry_payload():
    """A sparse electron microscopy entry response."""
    return {
        "rcsb_id": "10UJ",
        "exptl": [{"method": "ELECTRON MICROSCOPY"}],
        "rcsb_entry_info": {"resolution_combined": [3.9], "nonpolymer_entity_count": 0},
        "pdbx_vrpt_summary_geometry": [{"clashscore": 2.62}],
    }


@pytest.fixture
def rcsb_polymer_payload():
    """A polymer entity with a reported zero mutation count."""
    return {"rcsb_id": "6OAV_1", "entity_poly": {"rcsb_mutation_count": 0}}


@pytest.fixture
def rcsb_cofactor_payload():
    """A publication-matched candidate binding measurement."""
    return {
        "binding_assay_value": 6.0,
        "binding_assay_value_type": "pKd",
        "cofactor_chem_comp_id": "M3A",
        "neighbor_flag": "Y",
        "pubmed_ids": [_RCSB_PMID],
        "resource_name": "ChEMBL",
    }


@pytest.fixture
def rcsb_full_polymer_payload(rcsb_polymer_payload, rcsb_cofactor_payload):
    """A polymer with mutations and binding-measurement filter cases."""
    return {
        **rcsb_polymer_payload,
        "entity_poly": {"rcsb_mutation_count": 3},
        _RCSB_COFACTORS: [
            rcsb_cofactor_payload,
            {
                **rcsb_cofactor_payload,
                "binding_assay_value": 5.5,
                "binding_assay_value_type": "pIC50",
                "pubmed_ids": [30000000],
            },
            {**rcsb_cofactor_payload, "cofactor_chem_comp_id": "M3Y"},
            {
                **rcsb_cofactor_payload,
                "cofactor_chem_comp_id": "ABC",
                "pubmed_ids": [11111111],
            },
            {**rcsb_cofactor_payload, "neighbor_flag": "N"},
            {**rcsb_cofactor_payload, "binding_assay_value": None},
        ],
    }


@pytest.fixture
def rcsb_nonpolymer_payload():
    """A ligand entity with a case-sensitive instance identifier."""
    return {
        "rcsb_id": "6OAV_2",
        "pdbx_entity_nonpoly": {"comp_id": "M3A"},
        _RCSB_NONPOLYMER_IDS: {"asym_ids": ["aB"], "auth_asym_ids": ["A"]},
    }


@pytest.fixture
def rcsb_instance_payload():
    """A ligand instance without reported validation scores."""
    return {
        "rcsb_id": "6OAV.aB",
        _RCSB_INSTANCE_IDS: {
            "asym_id": "aB",
            "auth_asym_id": "A",
            "auth_seq_id": "901",
            "comp_id": "M3A",
            "entity_id": "2",
        },
    }


@pytest.fixture
def rcsb_full_instance_payload(rcsb_instance_payload):
    """A ligand instance with illustrative validation measurements."""
    return {
        **rcsb_instance_payload,
        _RCSB_SCORES: [
            {
                "RSCC": 0.91,
                "RSR": 0.12,
                "average_occupancy": 1,
                "completeness": 1,
                "intermolecular_clashes": 0,
                "is_best_instance": "Y",
                "is_subject_of_investigation": "Y",
                "mogul_angle_outliers": 2,
                "mogul_angles_RMSZ": 1.1,
                "mogul_bond_outliers": 1,
                "mogul_bonds_RMSZ": 0.9,
                "ranking_model_fit": 0.55,
                "ranking_model_geometry": 0.6,
                "stereo_outliers": 0,
                "type": "RCSB_LIGAND_QUALITY_SCORE_2021",
            }
        ],
    }


@pytest.fixture
def rcsb_chem_payload():
    """A chemical component with a single SMILES descriptor."""
    return {"rcsb_id": "M3A", "rcsb_chem_comp_descriptor": {"SMILES": "CCO"}}


@pytest.fixture
def rcsb_full_chem_payload(rcsb_chem_payload):
    """A chemical component with descriptors and external references."""
    return {
        **rcsb_chem_payload,
        "rcsb_chem_comp_descriptor": {
            "InChIKey": _RCSB_M3A_INCHIKEY,
            "SMILES": _RCSB_M3A_SMILES,
            "SMILES_stereo": _RCSB_M3A_SMILES,
        },
        "rcsb_chem_comp_related": [
            {
                "resource_name": "PubChem",
                "resource_accession_code": "145998260",
                "related_mapping_method": "matching InChIKey in PubChem",
            },
            {"resource_name": "ChEMBL", "resource_accession_code": "CHEMBL-TEST"},
            {"resource_name": "Pharos", "resource_accession_code": "CHEMBL-TEST"},
        ],
    }


@pytest.fixture
def rcsb_routes(
    rcsb_entry_payload,
    rcsb_polymer_payload,
    rcsb_nonpolymer_payload,
    rcsb_instance_payload,
    rcsb_chem_payload,
):
    """Minimal mock REST responses for all five RCSB endpoints."""
    return {
        _RCSB_ENTRY_PATH: rcsb_entry_payload,
        _RCSB_POLYMER_PATH: rcsb_polymer_payload,
        _RCSB_NONPOLYMER_PATH: rcsb_nonpolymer_payload,
        _RCSB_INSTANCE_PATH: rcsb_instance_payload,
        _RCSB_CHEM_PATH: rcsb_chem_payload,
    }


@pytest.fixture
def rcsb_full_routes(
    rcsb_full_entry_payload,
    rcsb_full_polymer_payload,
    rcsb_full_instance_payload,
    rcsb_full_chem_payload,
    rcsb_routes,
):
    """Mock REST responses with enrichment metadata."""
    return {
        **rcsb_routes,
        _RCSB_ENTRY_PATH: rcsb_full_entry_payload,
        _RCSB_POLYMER_PATH: rcsb_full_polymer_payload,
        _RCSB_INSTANCE_PATH: rcsb_full_instance_payload,
        _RCSB_CHEM_PATH: rcsb_full_chem_payload,
    }


@pytest.fixture
def rcsb_patch():
    """Return a helper for replacing one nested category without mutating the input."""

    def patch(payload, block, **updates):
        return {**payload, block: {**payload.get(block, {}), **updates}}

    return patch


@pytest.fixture
def rcsb_entry_without_ligands(rcsb_entry_payload, rcsb_patch):
    """An entry with explicitly confirmed absence of nonpolymer entities."""
    payload = rcsb_patch(
        rcsb_entry_payload, "rcsb_entry_info", nonpolymer_entity_count=0
    )
    return rcsb_patch(payload, _RCSB_ENTRY_IDS, non_polymer_entity_ids=[])
