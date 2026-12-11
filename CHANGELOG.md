# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-11

### Added

- Idempotency-aware retry logic, `UnknownOutcomeError`, and `ResponseParseError` preserving `response` and `original_error` (#36, #6).
- HTTP-date `Retry-After` parsing, bounded retry waits, shared cross-request `Retry-After` cooldowns with jitter, and `ClientConfig.total_timeout` (#36, #6).
- Shared JSON/XML body parsing with configurable invalid UTF-8 handling (`decode_errors="strict" | "replace"`) and `gather_settled()` for partial-failure concurrent batches (#36).
- Origin-scoped private headers and `ClientConfig.query_credentials` with credential-partitioned cache files, plus diagnostic URL redaction across logs and exceptions (#36, #6).
- Per-request `headers` support on `BaseAPI` and `Accept: text/plain, */*` on RCSB `.pdb`/`.cif` structure downloads (#6).
- Selective `RCSBClient` enrichment (`Enrichment` flags) with automatic dependency resolution, atomic in-place updates, and stale derived-field invalidation (#6).
- Ligand validation scores (`ligand_quality`, `NonpolymerEntityInstance`, `LigandValidationScore`), publication-matched binding affinities (`binding_affinities`, `BindingAffinity`), InChIKey extraction (`get_ligand_inchikey`, `extract_inchikey`, and `"inchikey"` in `extract_smiles` / `get_ligand_smiles`), and summary entry properties (`quality_metrics`, `experimental_conditions`) (#6).
- `RCSBPayloadError` and pre-cache schema/identity validation for RCSB endpoints, plus public model exports from `reqadence.api.rcsb` (#6).
- `@pytest.mark.live` marker and `pixi run tests-live` task to separate live RCSB integration tests from the default offline unit suite (#6).

### Changed

- Migrated documentation from MkDocs to Zensical with curated `mkdocstrings` + `griffe-pydantic` API reference pages and strict builds (#37).
- Made `RetryPolicy` immutable with strict parameter validation and restricted response caching to `GET` requests (#36).
- Applied rate limiting strictly to outgoing network requests (including redirects and cache revalidations) so cache hits consume no tokens (#36).
- `RCSBClient.extract_inchikey()` now returns `None` instead of `""` when unavailable, and `RCSBClient` requires `decode_errors="strict"` (#6).
- Relaxed the `anysqlite` upper version bound in `pyproject.toml` (#6).

### Fixed

- Prevented caching of unusable HTML/malformed responses and added automatic single-retry recovery from stale invalid cached entries (#36, #6).
- Hardened shared SQLite cache concurrency and lifecycle: coalesced concurrent identical `GET` misses, guarded cross-loop pending closes, cleaned up abandoned cached clients and SQLite handles on GC, and reference-counted shared `next_transport` instances (#36, #6).
- Scoped `enable_logging()` handlers to the `reqadence` namespace without wiping host `loguru` sinks, disabled ANSI color codes on file sinks, and accepted named levels in `REQADENCE_LOG_LEVEL` (#6).
- Fixed docstring cross-reference paths across `reqadence.api` (#37).

## [0.3.0] - 2026-09-16

### Added

- Pydantic models for RCSB entry, polymer/nonpolymer entity, and chemical component payloads (#5).
- PEP 561 `py.typed` package marker (#5).

### Fixed

- Declared missing runtime dependencies (`pydantic`, `anysqlite`) in package metadata and tightened static type annotations (#5).

## [0.2.0] - 2026-08-25

### Added

- Built-in `RCSBClient` for the RCSB Protein Data Bank supporting entry metadata retrieval, enrichment, ligand SMILES lookups, and structure downloads with PDB-to-mmCIF fallback (#4).

## [0.1.0] - 2026-08-15

### Added

- Initial release of `reqadence`: async `httpx`-based `BaseAPI`, `ClientConfig`, exponential-backoff `RetryPolicy` with full jitter, `aiolimiter` leaky-bucket rate limiting, `hishel` response caching (`RFCCachePolicy` and `AlwaysCachePolicy`), `APIError` hierarchy (`PermanentAPIError`, `TransientAPIError`), `loguru` logging helpers, and `setuptools-scm` versioning (#1, #2, #3).

[Unreleased]: https://github.com/durrantlab/reqadence/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/durrantlab/reqadence/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/durrantlab/reqadence/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/durrantlab/reqadence/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/durrantlab/reqadence/releases/tag/v0.1.0
