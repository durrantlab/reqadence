# API Reference

`reqadence` is organized around a reusable asynchronous HTTP client layer (`reqadence.api`) and a built-in client for the RCSB Protein Data Bank (`reqadence.api.rcsb`).

## Core API (`reqadence.api`)

- **[Base Client](base.md)**: `BaseAPI`, `ClientConfig`, `APIResponseType`, `DEFAULT_RATE_PER_SECOND`, and `gather_settled`.
- **[Caching](cache.md)**: `CachePolicy`, `RFCCachePolicy`, and `AlwaysCachePolicy`.
- **[Retries](retry.md)**: `RetryPolicy` and `parse_retry_after`.
- **[Errors](errors.md)**: `APIError`, `PermanentAPIError`, `TransientAPIError`, `UnknownOutcomeError`, and `ResponseParseError`.
- **[Parsing](parsing.md)**: Shared JSON/XML body parsing and `JSONValue`.

## RCSB Client (`reqadence.api.rcsb`)

- **[Client](rcsb/client.md)**: `RCSBClient`, `RCSB_BASE_URL`, and `RCSB_FILES_URL`.
- **[Models](rcsb/model.md)**: `RCSBEntry`, `Enrichment`, `PolymerEntity`, `NonpolymerEntity`, `NonpolymerEntityInstance`, `LigandValidationScore`, `BindingAffinity`, `TargetCofactor`, `ChemComp`, and `ChemCompRelated`.
- **[Errors](rcsb/errors.md)**: `RCSBPayloadError`.

## Logging

::: reqadence.enable_logging
