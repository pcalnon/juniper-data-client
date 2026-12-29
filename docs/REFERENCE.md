# Reference

## juniper-data-client Technical Reference

**Version:** 0.5.6
**Status:** Active
**Last Updated:** November 28, 2026
**Project:** Juniper - Dataset Service Client Library

---

## Table of Contents

- [Client API](#client-api)
- [Constructor Parameters](#constructor-parameters)
- [Methods Reference](#methods-reference)
- [Convenience Methods](#convenience-methods)
- [Batch Operations](#batch-operations)
- [Versioning Methods](#versioning-methods)
- [Exception Hierarchy](#exception-hierarchy)
- [Testing Utilities](#testing-utilities)
- [Configuration Reference](#configuration-reference)
- [Public API Reference](#public-api-reference)
- [Directory Structure Reference](#directory-structure-reference)
- [Key Files Reference](#key-files-reference)
- [Architecture and Design Patterns Reference](#architecture-and-design-patterns-reference)
- [Constants Reference](#constants-reference)
- [CI/CD Reference](#cicd-reference)
- [Sequence Safety (required check)](#sequence-safety-required-check)
- [Post-merge main verification](#post-merge-main-verification)
- [Memory Budget (required check)](#memory-budget-required-check)
- [Open-PR budget alarm](#open-pr-budget-alarm)
- [Secret scan (Gitleaks)](#secret-scan-gitleaks)
- [NPZ Artifact Schema](#npz-artifact-schema)
- [Three-way `train` / `val` / `test`](#three-way-train--val--test)
- [`validate_npz_contract`](#validate_npz_contract)
- [HTTP Behavior](#http-behavior)
- [Environment Variables](#environment-variables)
- [Coverage Gate Reference](#coverage-gate-reference)
- [Running Tests Locally](#running-tests-locally)
- [Test Markers and Commands](#test-markers-and-commands)

---

## Project Overview Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

`juniper-data-client` is the official Python client library for the JuniperData dataset generation service. It is a shared dependency used by both **JuniperCascor** (neural network backend) and **JuniperCanopy** (web dashboard).

### Consumers

- **JuniperCascor**: `SpiralDataProvider` uses this client for dataset retrieval
- **JuniperCanopy**: `DemoMode` and `CascorIntegration` use this client

### Data Contract

NPZ artifacts with keys: `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test` (all `float32`). A stored artifact produced before 2026-09-05 also carries `X_full` / `y_full`; readers tolerate them and no reader requires them (decision 11). `val` is presence-conditional — see [Three-way `train` / `val` / `test`](#three-way-train--val--test).

### Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `JUNIPER_DATA_API_KEY` | API key for authentication (sent as `X-API-Key` header) | None (optional) |
| `JUNIPER_DATA_URL` | Service URL (used by consuming applications) | `http://localhost:8100` |

> **This table is the relocated summary, not the canonical list.** [§ Environment Variables](#environment-variables) below is authoritative: it also documents `JUNIPER_DATA_API_KEY_FILE` (Docker-secret indirection) and the precedence between the three. Prefer it, and update it rather than this table.

---

## Client API

### Import

```python
from juniper_data_client import JuniperDataClient
```

### Constructor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `base_url` | `str` | `"http://localhost:8100"` | JuniperData service URL. Normalized at construction (see [URL Normalization](#url-normalization)). Hostless values raise `JuniperDataConfigurationError` immediately. |
| `timeout` | `int` | `30` | Request timeout in seconds |
| `retries` | `int` | `3` | Number of retry attempts for failed requests (idempotent methods only; see [Retry Strategy](#retry-strategy)) |
| `backoff_factor` | `float` | `0.5` | Backoff multiplier between retries |
| `api_key` | `Optional[str]` | `None` | API key. Wins over both env vars. If omitted, the client reads `JUNIPER_DATA_API_KEY_FILE` then `JUNIPER_DATA_API_KEY`. |
| `on_request` | `Optional[RequestHook]` | no-op | Instrumentation hook `(method, url, status, duration_ms, error)` fired once per HTTP call. Hook exceptions are logged at WARNING and never crash the request. |

### Context Manager

```python
with JuniperDataClient("http://localhost:8100") as client:
    # Use client
    pass
# Session automatically closed
```

---

## Methods Reference

### Health and Readiness

| Method | Returns | Description |
|--------|---------|-------------|
| `health_check()` | `Dict[str, Any]` | Service health status (`{"status": "ok", "version": "..."}`) |
| `is_ready()` | `bool` | `True` if service is ready, `False` otherwise |
| `wait_for_ready(timeout=30.0, poll_interval=0.5)` | `bool` | Block until service ready or timeout |

### Generator Discovery

| Method | Returns | Description |
|--------|---------|-------------|
| `list_generators()` | `List[Dict]` | All available generators with descriptions |
| `get_generator_schema(name)` | `Dict` | JSON schema for a generator's parameters |

### Dataset Operations

| Method | Returns | Description |
|--------|---------|-------------|
| `create_dataset(generator, params, persist=True, name=None, description=None, created_by=None, parent_dataset_id=None, tags=None, ttl_seconds=None)` | `Dict` | Create dataset; returns `dataset_id`, `generator`, `meta`, `artifact_url` |
| `list_datasets(limit=100, offset=0)` | `List[str]` | List dataset ID strings with pagination |
| `get_dataset_metadata(dataset_id)` | `Dict` | Metadata for a specific dataset |
| `delete_dataset(dataset_id)` | `bool` | Delete a dataset; returns `True` on success |

#### `create_dataset` Optional Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name` | `Optional[str]` | `None` | Dataset name for versioning. When provided, the service automatically assigns an incrementing version number. |
| `description` | `Optional[str]` | `None` | Human-readable description of the dataset. |
| `created_by` | `Optional[str]` | `None` | Identifier for the creator (user or system). |
| `parent_dataset_id` | `Optional[str]` | `None` | ID of the parent dataset this was derived from. |
| `tags` | `Optional[List[str]]` | `None` | Tags forwarded to the server's `CreateDatasetRequest.tags`. Searchable via `list_datasets` filters. |
| `ttl_seconds` | `Optional[int]` | `None` | Time-to-live in seconds. Must be `>= 1` when provided; the fake client raises `JuniperDataValidationError` with `status_code=422` for a non-positive value, matching FastAPI/pydantic. |

### Artifact Download

| Method | Returns | Description |
|--------|---------|-------------|
| `download_artifact_npz(dataset_id)` | `Dict[str, ndarray]` | Download and parse NPZ artifact into numpy arrays |
| `download_artifact_bytes(dataset_id)` | `bytes` | Download raw NPZ file bytes |
| `get_preview(dataset_id, n=100)` | `Dict` | JSON preview of first `n` samples (max 1000) |

### Session Management

| Method | Returns | Description |
|--------|---------|-------------|
| `close()` | `None` | Close the HTTP session and release resources |

---

## Convenience Methods

### `create_spiral_dataset(**kwargs)`

Convenience wrapper for creating spiral datasets without building the params dict manually.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_spirals` | `int` | `2` | Number of spiral arms |
| `n_points_per_spiral` | `int` | `100` | Points per spiral arm |
| `noise` | `float` | `0.1` | Noise level |
| `seed` | `Optional[int]` | `None` | Random seed for reproducibility |
| `algorithm` | `str` | `"modern"` | `"modern"` or `"legacy_cascor"` |
| `train_ratio` | `float` | `0.8` | Fraction of data for training split |
| `**kwargs` | `Any` | -- | Additional parameters passed to generator |

**Returns:** `Dict[str, Any]` -- Dataset creation response with `dataset_id` and metadata.

---

## Batch Operations

Methods for operating on multiple datasets in a single request.

### `batch_delete(dataset_ids: List[str])`

Delete multiple datasets in a single request.

| Parameter | Type | Description |
|-----------|------|-------------|
| `dataset_ids` | `List[str]` | List of dataset IDs to delete (1-100) |

**Returns:** `Dict[str, Any]` -- Dictionary with `deleted`, `not_found`, and `total_deleted`.

### `batch_create(datasets: List[Dict[str, Any]])`

Create multiple datasets in a single request. Each item should have `generator` and `params` keys, and optionally `persist`, `tags`, and `ttl_seconds`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `datasets` | `List[Dict[str, Any]]` | List of dataset specifications (1-50) |

**Returns:** `Dict[str, Any]` -- Dictionary with `results`, `total_created`, and `total_failed`.

### `batch_update_tags(dataset_ids: List[str], add_tags: Optional[List[str]] = None, remove_tags: Optional[List[str]] = None)`

Add or remove tags from multiple datasets. Uses PATCH method.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset_ids` | `List[str]` | -- | List of dataset IDs to update (1-100) |
| `add_tags` | `Optional[List[str]]` | `None` | Tags to add to all specified datasets |
| `remove_tags` | `Optional[List[str]]` | `None` | Tags to remove from all specified datasets |

**Returns:** `Dict[str, Any]` -- Dictionary with `updated`, `not_found`, and `total_updated`.

### `batch_export(dataset_ids: List[str])`

Export multiple datasets as a ZIP archive of NPZ files.

| Parameter | Type | Description |
|-----------|------|-------------|
| `dataset_ids` | `List[str]` | List of dataset IDs to export (1-50) |

**Returns:** `bytes` -- Raw bytes of the ZIP archive.

**Raises:** `JuniperDataNotFoundError` if none of the datasets exist.

---

## Versioning Methods

Methods for working with named dataset versions. When a dataset is created with a `name` parameter, the service automatically assigns an incrementing version number.

### `list_versions(name: str)`

List all versions of a named dataset.

| Parameter | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Dataset name to list versions for |

**Returns:** `Dict[str, Any]` -- Dictionary with `dataset_name`, `versions` list, `total` count, and `latest_version`.

### `get_latest(name: str)`

Get the latest version of a named dataset.

| Parameter | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Dataset name to get latest version of |

**Returns:** `Dict[str, Any]` -- Dataset metadata for the latest version.

**Raises:** `JuniperDataNotFoundError` if no versions exist for the given name.

---

## Exception Hierarchy

```
JuniperDataClientError (base)
├── JuniperDataConnectionError     # Connection to service failed
├── JuniperDataTimeoutError        # Request timed out
├── JuniperDataNotFoundError       # 404 - Resource not found
├── JuniperDataValidationError     # 400/422 - Invalid parameters
├── JuniperDataConfigurationError  # Missing or invalid config
└── JuniperDataContractError       # NPZ contract violation (also a ValueError)
```

### Import

```python
from juniper_data_client import (
    JuniperDataClientError,
    JuniperDataConfigurationError,
    JuniperDataConnectionError,
    JuniperDataContractError,
    JuniperDataNotFoundError,
    JuniperDataTimeoutError,
    JuniperDataValidationError,
)
```

### Exception context

Every exception in the hierarchy carries four attributes set by the base `__init__`. The extra parameters are **keyword-only**, so `raise JuniperDataNotFoundError("missing")` still works.

| Attribute | Meaning |
|-----------|---------|
| `message` | Human-readable summary; also what `str(exc)` returns. |
| `status_code` | HTTP status of the originating response, or `None` when the error was raised without one (configuration, connection, timeout, retry-exhausted, contract). |
| `detail` | The server's `detail` payload **exactly as decoded** — a `str` for most handlers, a `list[dict]` for FastAPI's 422. Never stringified. |
| `response` | The originating `requests.Response`, when there was one. |

`status_code` is the **only** thing separating a 400 from a 422 — both raise `JuniperDataValidationError`.

A FastAPI 422 `detail` list stays on `exc.detail` unmodified. The message renders it as `body.seed: Field required` via `_render_error_detail`. Interpolating the list into the message produced an unparseable Python repr.

Locally raised errors (`JuniperDataConfigurationError`, connection, timeout, `JuniperDataContractError`) leave `status_code` / `detail` / `response` as `None`.

`FakeDataClient` populates `status_code` on every error it raises (400 unknown generator, 422 `ttl_seconds` violation, 404 missing resource). A double that raised the right type with `status_code=None` would let a consumer test pass against behaviour production does not have.

`JuniperDataContractError` subclasses **both** `JuniperDataClientError` and `ValueError`, so `except ValueError` still catches `validate_npz_contract` failures (the original documented contract).

### HTTP Status Code Mapping

| Status Code | Exception Raised |
|-------------|-----------------|
| 400 | `JuniperDataValidationError` |
| 404 | `JuniperDataNotFoundError` |
| 422 | `JuniperDataValidationError` |
| Connection failure | `JuniperDataConnectionError` |
| Timeout | `JuniperDataTimeoutError` |
| Other 4xx/5xx | `JuniperDataClientError` |
| Hostless `base_url` | `JuniperDataConfigurationError` (`status_code=None`) |
| NPZ contract violation | `JuniperDataContractError` (`status_code=None`) |

---

## Testing Utilities

### FakeDataClient

Drop-in replacement for `JuniperDataClient` that generates synthetic datasets in-memory. No HTTP calls are made. `base_url` is stored as-is and is **not** run through `_normalize_url`, so a hostless fake URL does not raise. Errors it raises do populate `status_code` (400 unknown generator, 422 non-positive `ttl_seconds`, 404 missing resource). After #187, downloaded fakes include `X_val` / `y_val` and metadata includes `n_val`.

```python
from juniper_data_client.testing import FakeDataClient

with FakeDataClient() as client:
    result = client.create_spiral_dataset(n_spirals=2, seed=42)
    arrays = client.download_artifact_npz(result["dataset_id"])
    X_train = arrays["X_train"]
```

### Synthetic Generators

Available via `juniper_data_client.testing`:

| Function | Description |
|----------|-------------|
| `generate_spiral(...)` | Synthetic spiral dataset |
| `generate_xor(...)` | XOR classification dataset |
| `generate_circle(...)` | Concentric circles dataset |
| `generate_moon(...)` | Half-moon classification dataset |

---

## Testing Utilities Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

The `juniper_data_client.testing` submodule ships with the package and provides tools for consumer projects to test without a live juniper-data service.

### FakeDataClient

Drop-in replacement for `JuniperDataClient` that stores datasets in memory using synthetic generators. Implements the same public API — no network calls required.

```python
from juniper_data_client.testing import FakeDataClient

client = FakeDataClient()
result = client.create_spiral_dataset(n_spirals=2, n_points_per_spiral=100)
data = client.download_artifact_npz(result["dataset_id"])
```

### Synthetic Generators

```python
from juniper_data_client.testing import generate_spiral, generate_xor, generate_circle, generate_moon
```

| Generator | Description | Output |
|-----------|-------------|--------|
| `generate_spiral(n_spirals, n_points_per_spiral, noise, seed)` | Archimedean spiral classification | Dict with X_train, y_train, etc. |
| `generate_xor(n_points, noise, seed)` | XOR classification | Dict with X_train, y_train, etc. |
| `generate_circle(n_points, noise, factor, seed)` | Concentric circles | Dict with X_train, y_train, etc. |
| `generate_moon(n_points, noise, seed)` | Two half-moons | Dict with X_train, y_train, etc. |

All four generators return `Dict[str, np.ndarray]` with keys `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test` (all `float32`). They share `_split_dataset`, which carves `val` at `FAKE_VAL_RATIO_DEFAULT` (0.1). A 200-row fake at the default 0.8 train ratio is **160 / 20 / 20**, not 160 / 40.

---

---

## Configuration Reference

### Constructor Defaults (Class Constants)

| Constant | Value | Description |
|----------|-------|-------------|
| `DEFAULT_TIMEOUT` | `30` | Request timeout in seconds |
| `DEFAULT_RETRIES` | `3` | Retry attempts for transient failures |
| `DEFAULT_BACKOFF_FACTOR` | `0.5` | Exponential backoff multiplier |

### URL Normalization

`JuniperDataClient.__init__` calls `_normalize_url` before any request (`APD-DCLIENT-004`, hardened in `#166`):

1. `url.strip()` — surrounding whitespace is ignored.
2. If the stripped URL does not **case-insensitively** start with `http://` or `https://`, prefix `http://`. Scheme matching follows RFC 3986 §3.1: a case-sensitive `startswith` would re-prefix `HTTPS://host` into `http://HTTPS://host` — a silent TLS downgrade that sends the API key over HTTP to hostname `https`.
3. `urlparse`; empty **`hostname`** (not `netloc`) raises `JuniperDataConfigurationError(f"base_url must include a host; got {url!r}")` with `status_code=None`. `netloc` is truthy for a userinfo-only `http://user:secret@` while `hostname` is `None`.
4. Rebuild `f"{parsed.scheme}://{parsed.netloc}{parsed.path}"` (scheme stored lowercase by `urlparse`) then `rstrip("/")`.
5. Strip a trailing `/v1` — the client adds `/v1/` to every endpoint path.

Valid forms that still construct: schemeless hosts (`localhost:8100`), trailing slashes, `/v1` suffixes, mixed-case `Http://`, uppercase `HTTPS://`.

Hostless shapes that fail at construction: `""`, `"   "`, `"http://"`, `"https://"`, `"/v1"`, `"http:///v1"`, `"http://user:secret@"`.

**Deliberate gap:** `FakeDataClient` stores `base_url` as-is and never contacts it. A hostless fake URL does **not** raise. Do not use the fake to pin construction-time URL guards.

### URL Normalization (examples)

```python
JuniperDataClient("localhost:8100").base_url          # http://localhost:8100
JuniperDataClient("HTTPS://api.example.com:8100").base_url  # https://api.example.com:8100
JuniperDataClient("http://localhost:8100/v1/").base_url     # http://localhost:8100
JuniperDataClient("http://")  # raises JuniperDataConfigurationError
```

---

## Public API Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### Quick Start

```python
from juniper_data_client import JuniperDataClient

client = JuniperDataClient("http://localhost:8100")
client.health_check()
client.create_spiral_dataset(n_spirals=2, n_points_per_spiral=100, noise=0.1, seed=42)
client.download_artifact_npz(dataset_id)
```

### Method Reference

#### Health & Readiness

| Method | Endpoint | Description |
|--------|----------|-------------|
| `health_check()` | GET /v1/health | Returns service health status |
| `is_ready()` | GET /v1/health/ready | Returns boolean readiness |
| `wait_for_ready(timeout, poll_interval)` | GET /v1/health/ready | Polls until service is ready |

#### Generator Discovery

| Method | Endpoint | Description |
|--------|----------|-------------|
| `list_generators()` | GET /v1/generators | Lists available dataset generators |
| `get_generator_schema(name)` | GET /v1/generators/{name}/schema | Returns parameter schema for a generator |

#### Dataset Creation

| Method | Endpoint | Description |
|--------|----------|-------------|
| `create_dataset(generator, params, ...)` | POST /v1/datasets | Creates a dataset with any generator |
| `create_spiral_dataset(**kwargs)` | POST /v1/datasets | Convenience method for spiral datasets |

#### Dataset Versioning

| Method | Endpoint | Description |
|--------|----------|-------------|
| `list_versions(name)` | GET /v1/datasets/versions | Lists all versions of a named dataset |
| `get_latest(name)` | GET /v1/datasets/latest | Gets the latest version metadata |

#### Dataset Operations

| Method | Endpoint | Description |
|--------|----------|-------------|
| `list_datasets(limit, offset)` | GET /v1/datasets | Lists dataset IDs with pagination |
| `get_dataset_metadata(dataset_id)` | GET /v1/datasets/{id} | Returns dataset metadata |
| `delete_dataset(dataset_id)` | DELETE /v1/datasets/{id} | Deletes a dataset |

#### Artifact Download

| Method | Endpoint | Description |
|--------|----------|-------------|
| `download_artifact_bytes(dataset_id)` | GET /v1/datasets/{id}/artifact | Returns raw NPZ bytes |
| `download_artifact_npz(dataset_id)` | GET /v1/datasets/{id}/artifact | Returns numpy dict with array keys |

#### Previews

| Method | Endpoint | Description |
|--------|----------|-------------|
| `get_preview(dataset_id, n)` | GET /v1/datasets/{id}/preview | Returns JSON preview of first n rows |

#### Batch Operations

| Method | Endpoint | Description |
|--------|----------|-------------|
| `batch_delete(dataset_ids)` | POST /v1/datasets/batch-delete | Deletes multiple datasets |
| `batch_create(datasets)` | POST /v1/datasets/batch-create | Creates multiple datasets |
| `batch_update_tags(dataset_ids, add_tags, remove_tags)` | PATCH /v1/datasets/batch-tags | Updates tags on multiple datasets |
| `batch_export(dataset_ids)` | POST /v1/datasets/batch-export | Exports multiple datasets as ZIP |

#### Resource Management

| Pattern | Description |
|---------|-------------|
| `client.close()` | Closes the HTTP session |
| `with JuniperDataClient(...) as client:` | Context manager (auto-closes) |

---

---

## Directory Structure Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

```bash
juniper-data-client/
├── juniper_data_client/           # Main Python package
│   ├── __init__.py                # Public API exports, __version__
│   ├── client.py                  # JuniperDataClient class (all API methods)
│   ├── exceptions.py              # Exception hierarchy
│   ├── py.typed                   # PEP 561 type hint marker
│   └── testing/                   # Testing utilities submodule (ships with package)
│       ├── __init__.py            # Exports FakeDataClient + generators
│       ├── fake_client.py         # Drop-in mock client for consumer testing
│       └── generators.py          # Synthetic dataset generators (spiral, xor, circle, moon)
├── tests/                         # Test suite (pytest)
│   ├── conftest.py                # Shared fixtures (FakeDataClient)
│   ├── test_client.py             # JuniperDataClient unit tests (HTTP mocking)
│   ├── test_fake_client.py        # FakeDataClient tests
│   ├── test_fake_client_batch.py  # Batch operation tests
│   ├── test_performance.py        # Performance benchmarks
│   └── test_versioning.py         # Dataset versioning tests
├── docs/                          # User documentation
│   ├── DOCUMENTATION_OVERVIEW.md  # Navigation index
│   ├── QUICK_START.md             # 5-minute getting started guide
│   ├── REFERENCE.md               # Complete API reference
│   └── DEVELOPER_CHEATSHEET.md    # Developer quick-reference card
├── notes/                         # Developer notes and procedures
│   ├── history/                   # Archived procedures
│   └── pull_requests/             # PR tracking notes
├── scripts/                       # Utility scripts
│   ├── check_doc_links.py         # Documentation link validator
│   └── generate_dep_docs.sh       # Dependency docs generator
├── util/                          # Shell utilities
│   └── run_all_tests.bash         # Full test runner script
├── .github/                       # GitHub configuration
│   ├── workflows/ci.yml           # CI pipeline (multi-version tests, security, quality gate)
│   ├── workflows/publish.yml      # PyPI publishing (trusted publishing + attestations)
│   ├── workflows/security-scan.yml# Weekly security scanning (Bandit + pip-audit)
│   ├── CODEOWNERS                 # Code Overtoadship routing
│   └── dependabot.yml             # Automated dependency updates
├── AGENTS.md                      # This file
├── CLAUDE.md -> AGENTS.md         # Symlink for Claude Code
├── CHANGELOG.md                   # Version history
├── README.md                      # PyPI landing page / project overview
├── pyproject.toml                 # Package metadata, dependencies, tool config
├── .pre-commit-config.yaml        # Pre-commit hooks (20+ hooks)
├── .sops.yaml                     # SOPS encryption config for secrets
├── .env.example                   # Environment variables template
└── LICENSE                        # MIT License
```

---

---

## Key Files Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

| File | Purpose |
|------|---------|
| `juniper_data_client/client.py` | `JuniperDataClient` class — all HTTP API methods |
| `juniper_data_client/constants.py` | Module-level constants (endpoint paths, header names, defaults, generator parameter defaults) |
| `juniper_data_client/exceptions.py` | Exception hierarchy (5 specific exception types) |
| `juniper_data_client/__init__.py` | Public API exports and `__version__` |
| `juniper_data_client/py.typed` | PEP 561 marker enabling type checking for consumers |
| `juniper_data_client/testing/fake_client.py` | `FakeDataClient` — drop-in mock for consumer tests |
| `juniper_data_client/testing/generators.py` | Synthetic dataset generators (spiral, xor, circle, moon) |
| `tests/` | Test suite — unit, integration, performance, versioning |
| `docs/REFERENCE.md` | Complete API reference documentation |
| `docs/QUICK_START.md` | Getting started guide |
| `pyproject.toml` | Package config, dependencies, tool settings |
| `.pre-commit-config.yaml` | Pre-commit hooks configuration |
| `.github/workflows/ci.yml` | CI pipeline (Python 3.12/3.13/3.14, plus informational Python 3.15 test legs that block nothing; coverage, security) |
| `.github/workflows/publish.yml` | PyPI publishing with trusted publishing (OIDC) |
| `CHANGELOG.md` | Version history and release notes |
| `scripts/check_doc_links.py` | Documentation link validator |
| `util/run_all_tests.bash` | Full test runner script |

---

---

## Architecture and Design Patterns Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### Connection Management

- Uses `requests.Session` with `HTTPAdapter` for connection pooling
- Max connections: 10, max pool size: 10
- Automatic retry via `urllib3.util.Retry` on status codes 429, 500, 502, 503, 504
- **Retried methods:** `HEAD`, `GET`, `PUT` only (`RETRY_ALLOWED_METHODS`). POST, PATCH, and DELETE are not auto-retried (XREPO-11: duplicate creates / repeated deletes).
- Configurable retry count (default: 3) and exponential backoff factor (default: 0.5)

### URL Normalization

`JuniperDataClient._normalize_url` runs at construction (`APD-DCLIENT-004`, `#166`):

- Strip surrounding whitespace
- If the URL does not **case-insensitively** start with `http://` or `https://`, prefix `http://` (a case-sensitive check would re-prefix `HTTPS://host` into `http://HTTPS://host` — silent TLS downgrade, API key sent to hostname `https`)
- `urlparse`; empty **`hostname`** (not `netloc`) raises `JuniperDataConfigurationError` naming the value. `netloc` is truthy for userinfo-only `http://user:secret@`
- Rebuild scheme/netloc/path, strip trailing `/`, then strip trailing `/v1` (the client adds `/v1/` to every endpoint)

`FakeDataClient` stores `base_url` as-is and does not run this guard.

### API Key Handling

- Constructor `api_key=` wins over both environment variables
- Else `JUNIPER_DATA_API_KEY_FILE` (path whose stripped contents are the key, e.g. `/run/secrets/juniper_data_api_keys`); unreadable or empty file falls through
- Else `JUNIPER_DATA_API_KEY`
- Sent as `X-API-Key` header on all requests when configured

### Constructor Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `base_url` | str | required | JuniperData service URL |
| `timeout` | int | 30 | Request timeout in seconds |
| `retries` | int | 3 | Max retry attempts |
| `backoff_factor` | float | 0.5 | Exponential backoff multiplier |
| `api_key` | str | None | API key (or use env var) |

---

---

## Constants Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

All numeric, string, and structural defaults used by the client and its testing utilities are centralized in `juniper_data_client/constants.py`. Application code (`client.py`, `testing/fake_client.py`, `testing/generators.py`) imports from this module rather than embedding inline literals.

### Categories

| Prefix / Group | Examples | Purpose |
|----------------|----------|---------|
| `API_KEY_*`, `API_VERSION_*` | `API_KEY_HEADER_NAME='X-API-Key'`, `API_KEY_ENV_VAR='JUNIPER_DATA_API_KEY'`, `API_VERSION_PATH_SUFFIX='/v1'` | Wire-protocol identifiers shared with the `juniper-data` server |
| `ENDPOINT_*` | `ENDPOINT_DATASETS='/v1/datasets'`, `ENDPOINT_HEALTH='/v1/health'`, `ENDPOINT_DATASET_BY_ID_TEMPLATE` | Full HTTP paths for every server endpoint the client calls (incl. f-string templates) |
| `DEFAULT_*` | `DEFAULT_TIMEOUT_SECONDS=30`, `DEFAULT_RETRIES=3`, `DEFAULT_BACKOFF_FACTOR=0.5` | Constructor defaults for `JuniperDataClient` |
| `RETRY_*` | `RETRY_STATUS_CODES_DEFAULT`, `RETRY_TOTAL_DEFAULT` | Retry/backoff tuning |
| Generator parameter defaults | `SPIRAL_*`, `XOR_*`, `CIRCLES_*`, `GAUSSIAN_*`, `CHECKERBOARD_*` | Default values for the synthetic dataset generators in `testing/generators.py` |
| `NPZ_*`, `FAKE_VAL_*` | `NPZ_SPLITS=("train", "val", "test")`, `FAKE_VAL_RATIO_DEFAULT=0.1` | Per-split key suffixes and the fake's validation share (`"val"` added by #187, `"full"` removed by #190). `validate_npz_contract` skips a listed split the artifact does not carry. |

### Alignment with `juniper-data`

`API_KEY_HEADER_NAME` and `API_VERSION_PATH_SUFFIX` are bit-identical to the corresponding values on the server side (`juniper_data.api.constants.HEADER_X_API_KEY` and the `/v1` router prefix). All `ENDPOINT_*` paths equal `<server router prefix> + <relative route>`.

### Modifying

When adding a new HTTP endpoint or constructor parameter:

1. Add the constant to `constants.py` first (with a docstring noting any cross-repo coupling)
2. Reference it from `client.py` (or `fake_client.py` / `generators.py`)
3. Never embed the literal value inline in application code

---

---

## CI/CD Reference

Relocated verbatim from `AGENTS.md` (P3 of the shared-session-memory plan) so it is read on demand rather than loaded into every session.

### GitHub Actions Workflows

| Workflow | Trigger | Description |
|----------|---------|-------------|
| `ci.yml` | Push/PR to main | Pre-commit, tests (Python 3.12/3.13/3.14 matrix, plus informational Python 3.15 unit and integration legs that no ruleset requires and whose failure blocks nothing), coverage (80% min), doc link validation, security scanning (Gitleaks, Bandit, pip-audit), build verification, quality gate. The Gitleaks steps are in [Secret scan (Gitleaks)](#secret-scan-gitleaks) |
| `publish.yml` | GitHub Release (`v*` tags); `workflow_dispatch` from a release tag, republish only | Builds once; TestPyPI, then PyPI, upload that one artifact, each checked by sha256 against TestPyPI's JSON; install verification from TestPyPI, in a job of its own that cannot mint a credential; trusted publishing (OIDC); build attestations. The dispatch republishes TestPyPI's files once the release run passed its TestPyPI jobs. See [Publishing and Recovery](#publishing-and-recovery) |
| `security-scan.yml` | Weekly schedule | Bandit code scanning + pip-audit dependency vulnerability check. It does not run Gitleaks |
| `sequence-safety.yml` | PR to `main` / `develop` | **Required** check `Sequence Safety` on the default branch (ruleset `data-client-rules`). Symbol-loss screen (`juniper_data_client/**/*.py`, `tests/**/*.py`) plus docs deletion-magnitude, from `juniper-ci-tools>=0.11.1,<0.12.0`. Absent from the Quality Gate `needs:`. See [Sequence Safety](#sequence-safety-required-check) |
| `main-verify.yml` | Push to `main`, and `workflow_dispatch` | Post-merge run of the same two screens over the catch-up base .. tip. A finding fails `Assert screens clean` and files one issue titled `main-verify: post-merge verification failing` per red streak. Per-SHA group, `cancel-in-progress: false`. See [Post-merge main verification](#post-merge-main-verification) |
| `ci.yml` job `memory-budget` | Pull request | **Required** check `Memory Budget` on the default branch (ruleset `data-client-rules`). Character ceiling for `AGENTS.md` in `conf/memory_budget.json`. Absent from the Quality Gate `needs:`. See [Memory Budget](#memory-budget-required-check) |
| `pr-budget-alarm.yml` | Daily 14:00 UTC, `workflow_dispatch` | Report-only open-PR count. Defaults `PR_BUDGET_WARN` 15 / `PR_BUDGET_ALARM` 30, on the total or the `cursor/` prefix. A breach stays green. See [Open-PR budget alarm](#open-pr-budget-alarm) |

### Publishing and Recovery

`publish.yml` builds once and hands both publish jobs one artifact:

1. `Build and Validate` builds the sdist and wheel (`python -m build`, `twine check`), records their sha256 in `SHA256SUMS` and uploads both as one artifact, `juniper-data-client-dist`, kept 90 days; a re-run attempt reuses that artifact instead of building again. It runs for a published `v*` Release only
2. `Publish to TestPyPI` checks the files against `SHA256SUMS`, uploads them (`attestations`, `verbose`; never `skip-existing`) and requires TestPyPI's JSON to list exactly those sha256. It holds `id-token: write` alone: it checks nothing out and runs no install check
3. `Verify the TestPyPI install`, a job of its own after it (ruling 2 of 2026-11-16), verifies the install (`--no-deps`, TestPyPI index only, the version read from a sparse checkout of `pyproject.toml`) from `$RUNNER_TEMP`, outside any checkout, and requires the wheel to hold the `juniper_data_client` package (`importlib.util.find_spec`, which does not run it). It installs the package TestPyPI serves, so it holds `contents: read` alone, with no environment and no `id-token`. It makes 5 tries, 10 s apart, after a 30 s wait, and then fails with an error that names index lag
4. `Publish to PyPI`, behind the `pypi` approval, needs both TestPyPI jobs. It checks the same files against `SHA256SUMS` and TestPyPI's JSON again, uploads them (`attestations`; trusted publishing / OIDC), then checks PyPI's JSON. Only the jobs that upload hold `id-token: write`

The steps marked `One-artifact publish template`, and the `republish` job, are verbatim copies of juniper-cascor's `publish.yml` (juniper-cascor#763, #767, #777). They read only the workflow `env` values `PUBLISH_PACKAGE`, `PUBLISH_DIST_DIR` and `PUBLISH_TAG_PREFIX`, the prefix of this package's release tags, `v`; the build job's guard repeats it, since a job-level `if:` cannot read `env`. `tests/test_publish_one_artifact.py` pins them to juniper-cascor's text, each `uses:` line compared by its action's name, so a Dependabot bump of an action needs no re-port; change them there first. The contract: juniper-cascor's [`docs/ci_cd/MANUAL.md` § One Artifact, Checked Against TestPyPI](https://github.com/pcalnon/juniper-cascor/blob/main/docs/ci_cd/MANUAL.md#one-artifact-checked-against-testpypi).

**A release that did not reach PyPI**: the Overtoad's recovery ladder (ruling of 2026-11-15), in this order ([§ Recovering a Release That Did Not Reach PyPI](https://github.com/pcalnon/juniper-cascor/blob/main/docs/ci_cd/MANUAL.md#recovering-a-release-that-did-not-reach-pypi)):

1. **Republish TestPyPI's files**: `gh workflow run publish.yml --repo pcalnon/juniper-data-client --ref v<version> -f republish_from_testpypi=true`. Only `Republish the tested files (dispatch only)` runs, behind the `pypi` gate; it builds nothing. It refuses unless the tag's newest release run exists and both its TestPyPI jobs, `Publish to TestPyPI` and `Verify the TestPyPI install`, concluded success in their latest attempt (ruling 1 of 2026-11-16). It takes the version from the tag after `v`, so a tag that is not `v` and the exact version (`v0.3.1-beta`, which shipped 0.3.1's files) cannot be republished, and the job fails without publishing.
2. **If that fails, within 30 days of the release run**: **Re-run failed jobs** on the release run, which reuses the run's artifact.
3. **Otherwise**: cut a new patch version.

When rung 1 refuses, or a release run failed before PyPI:

- **A TestPyPI job failed on index lag** (a JSON check gave up, or the install check stopped after its last try with `… is not installable from TestPyPI after 5 tries (index lag?)`): within 30 days, **Re-run failed jobs** on the release run. A re-run `Publish to TestPyPI` uploads the same bytes from the run's artifact, which the index accepts, and both checks run again.
- **The install check failed for real** (the package does not install, or the wheel lacks the package, and a re-run fails the same way): cut a new patch version. Neither a re-run nor a same-version re-cut can fix it: the index refuses new bytes under a file name it already holds.
- **A Release that was re-cut**: never delete a Release and publish it again to retry. The re-cut's run builds again, TestPyPI refuses its files, and that failed run is then the tag's newest, so rung 1 refuses the tag for good. Rung 2 still applies to the original release run, within 30 days of it; then rung 3.

A failed `Verify PyPI serves exactly these files` comes after the upload, so the run's files are already on PyPI, and what it needs depends on why it failed:

- **PyPI lists a file this run did not build, or one with another sha256**: another upload put it there. Compare PyPI's JSON for the version with TestPyPI's to find which upload did; only a new patch version ships tested files under a clean version.
- **The check gave up waiting** (PyPI's JSON did not list the files in time): index lag, not a wrong file. **Re-run failed jobs** on that run: the job uploads the same bytes again, which the index accepts, and the check runs again. Re-running the job needs a fresh `pypi` approval.

Each rung acts on the workflow file as of the tag: a tag cut before juniper-data-client#264 merged (2026-11-16), every release up to `v0.6.0` included, has no rung 1, and one cut before this change runs rung 1 without the check of the release run's TestPyPI jobs.
Never "Re-run all jobs" on a publish run, nor `gh run rerun <id>` without `--failed`.

### Pre-Commit Hooks

20+ hooks enforcing: Black formatting (line-length=512), isort import sorting, Flake8 linting (strict for source, relaxed for tests), MyPy type checking, Bandit security scanning, markdownlint, shellcheck, yamllint, SOPS `.env` file blocking.

### Tool Configuration (pyproject.toml)

| Tool | Key Setting |
|------|-------------|
| Black | line-length=512, target py312/py313 |
| isort | profile=black, line-length=512 |
| MyPy | strict=true, python_version=3.12 |
| Coverage | fail_under=80, branch=true |
| Pytest | timeout=30s, markers: unit, integration, performance |

---

### PR base-branch guard (required check)

`.github/workflows/pr-base-branch-guard.yml` fails any PR whose base branch is not the
default branch. Its job name -- **`Guard PR base branch`** -- is a **required status check**
in this repo's ruleset, so renaming the job or deleting the file makes `main` unmergeable
until the context is un-required first.

**What it protects against.** A PR based on another feature branch can squash-merge into
that branch, stranding its content off `main` behind a green **MERGED** badge. It has
happened three times in this ecosystem (`juniper-recurrence#7`/`#8`, `juniper-canopy#365`).

**Why it matters more than it looks.** Both rulesets here are scoped to `~DEFAULT_BRANCH`, so
a PR whose base is a feature branch is governed by **no ruleset at all** -- it has zero
required status checks and merges clean with nothing having run:

```bash
gh api repos/pcalnon/<repo>/rules/branches/feature%2Fanything --jq length   # -> 0
gh api repos/pcalnon/<repo>/rules/branches/main               --jq length   # -> 9
```

This workflow carries no `branches:` filter, so it is the **only** check that runs on such a
PR. It cannot block the merge there -- no ruleset applies -- but it turns a silent merge into
a visibly red one.

**If it fails.** Re-open the work against the default branch. The house practice is
**close and re-open** a fresh PR titled `[retarget #NNN]`. Retargeting in place is *not*
sufficient on its own: every `ci*.yml` here uses the default `pull_request` types
`[opened, synchronize, reopened]`, which exclude `edited`, so a retarget re-runs this guard
and nothing else -- the PR stays blocked on its other required contexts until a push or a
close/re-open.

**`stacked-pr` label.** Silences this guard for a deliberate stack. It does **not** make the
PR mergeable into `main`, and it does **not** re-land the stack -- do that separately.

Rollout and rationale: [juniper-ml#434](https://github.com/pcalnon/juniper-ml/issues/434).

### Sequence Safety (required check)

`.github/workflows/sequence-safety.yml` publishes the status check **`Sequence Safety`**. Ruleset `data-client-rules` (id `13316681`) requires that context on the default branch, so a red run blocks merge. The workflow also runs for pull requests into `develop`; required enforcement is the default-branch ruleset. Read the ruleset when the header and this page disagree:

```bash
gh api repos/pcalnon/juniper-data-client/rulesets/13316681 \
  --jq '.rules[] | select(.type=="required_status_checks") | .parameters.required_status_checks[].context'
```

**Quality Gate and the ruleset are different levers.** `sequence-safety.yml` is its own workflow, so its job is not in `ci.yml`'s Quality Gate `needs:` (a `needs:` entry can only name a job in the same workflow). Being required is a ruleset property. #198 corrected the workflow header, which still called the check advisory after the ruleset promotion; the workflow table above carried the same stale sentence afterwards.

**Screens.** Both commands come from `juniper-ci-tools>=0.11.1,<0.12.0` and compare the pull request's base SHA to `HEAD`. Exit `0` is clean, exit `1` is an unwaived finding, exit `2` is an invocation error. `--advisory` masks exit `1`, except while a lost test remains, and still fails on exit `2`. JSON reports upload as artifact `sequence-safety-report` (kept 30 days).

| Screen | Invocation | What fails the check |
|--------|------------|----------------------|
| Symbol loss | `juniper-symbol-loss-check --scope 'juniper_data_client/**/*.py' --scope 'tests/**/*.py'` | Unwaived `LOST` def/class/method, `WEAKENED` body (at most 0.6 of the base line count and at least 4 lines shorter), or a `DUPLICATED` def/class/method. Removed imports and module constants are WARN. A same-length body swap is invisible to `WEAKENED`. |
| Docs magnitude | `juniper-docs-additions-check` (no `--scope`) | A deleted Markdown heading, or a run of 5 or more consecutive deleted lines with no adjacent addition. A retitle in the same hunk, and smaller edits, are WARN. A large delete that also adds a line in the hunk can stay WARN. |

The symbol screen's package default (`tests/*.py` plus `util/**`) misses a deletion under `juniper_data_client/`, which is why this repo passes the two `--scope` globs. The docs screen's default surface is `AGENTS.md`, `CLAUDE.md`, `docs/**/*.md`, and `notes/**/*.md`.

**Waiver.** Put the trailer on a commit in the base..HEAD range; both screens read trailers from the commit messages in that range. On a squash merge, carry the trailer into the squash commit message: that commit is what `main-verify.yml` screens on `main`, and a pull-request label is invisible on a push to `main`.

```text
Allow-Symbol-Loss: method:ClassName.method_name
Allow-Docs-Rewrite: docs/REFERENCE.md
```

- A symbol token matches the qualified key (`method:Class.name`, `func:name`, `class:Name`, `const:NAME`, `import:name`) or the same name with the kind prefix removed. `Allow-Symbol-Loss: *` waives nothing and is reported.
- A docs token is a repo path. `Allow-Docs-Rewrite: *` waives every docs path in the diff.
- The Overtoad labels `allow-symbol-loss` and `docs-rewrite` pass `--advisory` for that one screen: findings still print and the exit becomes `0`, except while a lost test remains: only an `Allow-Test-Loss` trailer waives one. `gh pr view` reads labels live, so apply the label and re-run the job. The label does not clear the post-merge net.

Concurrency group `sequence-safety-${{ github.ref }}` cancels the in-progress run. The ruleset waits on the latest push.

### Post-merge main verification

`main-verify.yml` (workflow name `Post-Merge Main Verification`) runs on push to `main` and on `workflow_dispatch`. It is outside the required-check list above, because it runs after the merge. Concurrency group `main-verify-${{ github.sha }}` sets `cancel-in-progress: false`, so a merge storm queues every SHA. `ci.yml` uses one group for `refs/heads/main` and cancels, which drops every merge except the last.

The catch-up base is the `head_sha` of the newest of the last 20 completed main-verify runs on `main` whose `Assert screens reached a verdict` step succeeded, when that SHA is an ancestor of `HEAD`. A run with a finding still counts: its window was screened. If none qualifies, the resolver falls back to the latest successful run's `head_sha` (the legacy tier), then `github.event.before`, then `HEAD^1`. A quoted `[skip ci]` in a merge-commit body skips the workflow; the next ancestor base sweeps the skipped window. The chosen base and the reason are written to the step summary.

The screen step always exits `0` and publishes `src` / `drc`. Two later steps split "the window was screened" from "the window was clean":

| Step | Fails when |
|------|------------|
| `Assert screens reached a verdict` | Either exit is `>= 2` (no verdict, so the catch-up base stays put). A finding (exit `1`) passes this step. |
| `Assert screens clean` | Either exit is `>= 1`. This step is the job's red/green, and it triggers `Notify on Failure`. |

`Assert screens reached a verdict` is load-bearing. The catch-up resolver queries that step's conclusion by name through the Actions API. Renaming the step leaves the job able to pass and silently drops the resolver to the legacy tier, which restores the recurring-red defect: after a finding the base stays pinned to the last green run, so every later merge re-screens the same window and fails. There is no regression battery in this workflow; `ci.yml` still runs the suite before merge.

`Notify on Failure` keeps one open issue per red streak, titled `main-verify: post-merge verification failing`. Dedup matches creator `github-actions[bot]`, that exact title, and an issue that is not a pull request. Later failing SHAs comment on the same issue. A green run leaves the issue open for the Overtoad to close. The waiver trailers above are the remediation the issue body names.

### Memory Budget (required check)

The `memory-budget` job in `.github/workflows/ci.yml` publishes the status check **`Memory Budget`**. Ruleset `data-client-rules` (id `13316681`) requires that context on `~DEFAULT_BRANCH`, so a red run blocks merge into the default branch. Confirm the live list rather than this page:

```bash
gh api repos/pcalnon/juniper-data-client/rulesets/13316681 \
  --jq '.rules[] | select(.type=="required_status_checks") | .parameters.required_status_checks[].context'
```

**Quality Gate and the ruleset are different levers.** Job `required-checks` depends on `pre-commit`, `unit-tests`, `integration-tests`, `generator-parity`, `build`, `dependency-docs`, `security`, and `docs`. `memory-budget` is absent from that list. A `needs:` entry would fail the gate on events where this job does not run.

**When the job runs.** Its `if` allows `pull_request` and `merge_group`. The workflow `on:` is push to `main`/`develop`, `pull_request` to those branches, and `workflow_dispatch`. `merge_group` is not in `on:`, so the job runs for pull requests and is skipped on push and manual dispatch. The ruleset requires the context on the default branch; a pull request into `develop` still runs the job.

**What it measures.** `util/memory_budget_check.py` loads `conf/memory_budget.json`. The governed set is `AGENTS.md` only. `ceiling_chars` is **17604**, counted with Python `len` of the UTF-8 text (characters, not bytes). `docs/REFERENCE.md` is outside the set: it is the relocation destination, and a ceiling there would punish the move this gate exists to force.

The comment above the job still describes the 2026-08-26 ceiling of 30,442. The checker reads the JSON. After the 2026-08-28 cut, `ceiling_chars` in that file is the ceiling.

| Situation | Exit |
|-----------|------|
| Over the ceiling and larger than the base (or the base blob cannot be resolved) | 1 |
| `ceiling_chars` raised against the base budget, with no raise trailer | 1, including when the file is under the new ceiling |
| Governed file missing, budget missing, unreadable, or empty, or a non-positive ceiling | 2 (`BudgetError`) |
| Over the ceiling but the same size or smaller than the base | 0 (no-worsening) |
| Waiver or declared raise | 0 (`WAIVED` or `RAISE-WAIVED`; the finding is still printed) |

The CLI still accepts `--advisory`, which reports a violation and exits 0. The workflow does not pass that flag (removed 2026-08-26).

**Trailers.** The job writes `git log --format=%B FETCH_HEAD..HEAD` after fetching the base and passes that file. A trailer that exists only in the pull-request description is invisible. Put it on a commit in the base..HEAD range, one path per line. A reason may follow a hyphen or an en/em dash. The two keywords do not cross-match. Two paths on one line, or a keyword with no path, are printed as a `::warning::` and ignored.

```text
Allow-Budget-Overrun: AGENTS.md
Allow-Ceiling-Raise: AGENTS.md — re-measured slack
```

- `Allow-Budget-Overrun` is a loan. This run passes and the ceiling stays, so the next growth fails again.
- `Allow-Ceiling-Raise` moves the ceiling. An overrun trailer cannot authorize that edit.

**Tightening.** `python3 util/memory_budget_check.py --ratchet` rewrites each ceiling down to the current character count and never up, which leaves zero headroom. After a cut, set `ceiling_chars` by hand to the new size plus slack you re-measure. The 2,073-character slack recorded in the JSON note is the 2026-08-28 figure, not a number to copy forward.

```bash
python3 util/memory_budget_check.py --base-ref origin/main
```

### Open-PR budget alarm

`.github/workflows/pr-budget-alarm.yml` (workflow **PR Budget Alarm**) counts open pull requests. It runs on cron `0 14 * * *` (14:00 UTC) and on `workflow_dispatch`. It does not run on pull requests, and it is not a required status check. A breach is a green run: the workflow is an alarm, not a merge gate.

| Input | Behavior |
|-------|----------|
| Thresholds | Repo variables `PR_BUDGET_WARN` (default **15**) and `PR_BUDGET_ALARM` (default **30**). Comparison is `>=`. An empty variable uses the default. |
| Level | `ALARM` when the total or the `cursor/`-prefixed count meets the alarm; otherwise `WARN` when either meets the warn; otherwise `OK`. |
| Query | `gh pr list --repo "$GH_REPO" --state open --limit 500 --json number,headRefName` |
| Summary | Written on every run that reaches a level, and on a failed `gh` query. A `jq` failure fails the step before the summary is written. |
| Slack | Step runs only when `level` is not `OK`, with `continue-on-error: true`. The text is the level, both counts, both thresholds, and the run URL. |

An empty `SLACK_WEBHOOK_URL` prints a `::warning::` titled `PR budget <level> with no Slack webhook` and exits 0. A POST failure does not fail the job.

**Which failures stay green.** A failing `gh pr list` prints `::warning title=pr-budget-alarm::`, writes a summary that the query failed, sets `level=OK` (so Slack does not run), and exits 0. A `jq` failure after a successful list is outside that arm: `set -euo pipefail` fails the step.

`--limit 500` caps both counts. With the default thresholds that cannot hide a breach (500 listed PRs is already `ALARM`), but a threshold set above 500 can never fire.

Concurrency group `pr-budget-alarm` uses `cancel-in-progress: true`. Permissions are `contents: read` and `pull-requests: read`.

### Secret scan (Gitleaks)

Gitleaks runs in one place, the `security` job (`Security Scans`) of `.github/workflows/ci.yml`. The weekly `security-scan.yml` does not run it. The engine is gitleaks **8.24.3** on every event. This repository has no `.gitleaks.toml` and no `.gitleaksignore`, so the engine runs its built-in ruleset. It would auto-discover either file at the repo root, and a `.gitleaks.toml` without `[extend] useDefault = true` loads only the rules written in it.

| Event | Step | What is scanned |
|-------|------|-----------------|
| `push` to `main` / `develop` | `gitleaks/gitleaks-action` at `e0c47f4f8be36e29cdc102c57e68cb5cbf0e8d1e` (v3.0.0) | `--no-merges --first-parent <first>^..<last>` across the push payload's commits, `git log -1` when the payload holds one commit, and nothing when it holds none |
| `workflow_dispatch` | The same action | No `--log-opts`, so gitleaks runs `git log -p -U0 --full-history --all`: every commit reachable from every branch and tag of the `fetch-depth: 0` checkout |
| `pull_request` | `Install Gitleaks (pull request)`, then `Run Gitleaks over the pull request (Secrets Detection)` | Every commit in `<base>..<head>`, from the event payload's `pull_request.base.sha` and `pull_request.head.sha`, with `--remerge-diff`, which adds what each two-parent merge commit changed itself |

**Engine pin.** The action step sets `GITLEAKS_VERSION: "8.24.3"`. That is the action's own default at the pinned SHA (`src/index.js`) and the version its log named here before the variable was set (`gitleaks version: 8.24.3`, pull request #259's run on 2026-11-11), so setting it changes no engine. It is set so that a bump of the action SHA cannot move the engine on `push` while pull requests stay on the installed one. The install step carries the same version and `GITLEAKS_SHA256` (`9991e0b2903da4c8f6122b5c3186448b927a5da4deef1fe45271c3793f4ee29c`, the `linux_x64` line of the release's `gitleaks_8.24.3_checksums.txt`), and runs `sha256sum --check --strict` before it unpacks the tarball. A bump moves both versions and the digest together.

**Pull requests.** The two pull-request steps are juniper-data's (juniper-data#530), ported under ruling 10 in section 8 of juniper-ml's `notes/JUNIPER_2026-11-06_JUNIPER-ECOSYSTEM_CURSOR-FLOOD-4-DISPOSITION.md`; the scan step's shell is unchanged. gitleaks-action lists a pull request's commits with one unpaginated request (30 per page, oldest first) and scans `--no-merges --first-parent <page[0]>^..<page[-1]>`. Commit 31 onwards is never scanned, and from the page's last commit `--first-parent` drops every commit a merge brought into the branch: on juniper-ml#1797 (88 commits) the action logged `12 commits scanned.`, 11 of them already on `main`. Neither loss has happened in this repository. Of the 257 pull requests before this change (#1 to #259, read on 2026-11-12), the largest had 10 commits, and in each of the 45 that hold a merge commit every merge's first parent is the pull request's own previous commit, with no side branch of the pull request merged in. What no pull-request scan here saw is what those merge commits changed themselves, because the action passes `--no-merges`. The scan step:

- refuses a base or head SHA that is not a 40-hex commit in the checkout, before it scans
- logs `Scanning N commit(s) in <base>..<head>; the pull request reports M.`, and warns when N and M differ
- refuses a range that holds an octopus merge, for which git prints no `--remerge-diff` patch
- puts a `git` filter first on the engine's `PATH`, which deletes the `remerge ...` notes git writes into a merge's file headers and exits with `git`'s status; with the notes left in, gitleaks 8.24.3 can report a finding in a merge's own changes as `b/<path>`, or without its commit
- runs the action's detect flags, `detect --redact -v --exit-code=2 --report-format=sarif --log-level=debug`, with `--log-opts=--remerge-diff <base>..<head>` and the report at `reports/security/gitleaks.sarif`
- fails the way the action does: a leak (gitleaks exit 2) fails the step with 1, and any other non-zero gitleaks exit fails it with that code

The scan makes no API call, reads no token and posts no review comment (the action's comments needed `pull-requests: write`, which this job does not grant). A finding is in the step log, with its `Fingerprint:` line, and in the report. The job summary carries the range's commit count and gitleaks' exit code. Gitleaks' own `N commits scanned.` line counts only the commits for which `git log -p` printed a patch of a text file that is not a deletion (`detect/git.go` in 8.24.3), so it is smaller than N when the range holds clean merges: juniper-data#532 logged `Scanning 5 commit(s)` and `1 commits scanned.` for one commit and four clean merges of `main`.

**Reports.** On a pull request the redacted report is `gitleaks.sarif` in the `security-reports` artifact (30 days), beside Bandit's SARIF and pip-audit's requirements. The action's own `gitleaks-results.sarif` artifact is still uploaded on `push` and `workflow_dispatch`, and no longer on a pull request.

**Tests.** `tests/test_gitleaks_pr_scan.py` has 25 cases. Six read `ci.yml`: the engine version on both paths, the digest and its check line, the action's `if`, the scan's event range and step order, `fetch-depth: 0`, the unit lane's unfiltered `pytest tests/`, and the wiring that makes a leak fail the required check. For that wiring, the job must keep the name `Security Scans` with no `if` and no `continue-on-error`, the install step, the scan step and the self-test must carry no `continue-on-error`, the self-test's `run:` must be exactly the `python -m pytest` command below, and `Upload Security Reports` must run under `if: always()` on `reports/security/`, after the scan, so that a failed scan still uploads its report. Eleven run the scan step's own `run:` under `bash -e` with a stand-in `gitleaks`. Eight run it with the real engine in a scratch repository: a token in the 1st and the 35th commit of a 35-commit range, one a merge brought in, one that only a merge commit's own changes hold, a finding's commit and path under a conflict note that says `commit`, a clean range, and a clean merge of a base branch that holds a token. Two lanes run the file. The `unit-tests` job collects all of `tests/` on each of its four legs, where the eight real-engine cases skip when no `gitleaks` is on `PATH`. The `security` job then runs the file alone with `GITLEAKS_PARITY_REQUIRED=1`, which turns a missing binary into a failure:

```bash
GITLEAKS_PARITY_REQUIRED=1 python -m pytest tests/test_gitleaks_pr_scan.py -v -v --timeout=120
```

The binary is the one the action put on `PATH`, or on a pull request the one the install step put there. Locally, set `GITLEAKS_BIN` to a gitleaks 8.24.3 binary. `util/ad-hoc/2026-11-11_verify_gitleaks_pr_scan_tests_are_not_vacuous.py` undoes one property at a time, nearly always by an edit of `ci.yml`, and shows the cases that pin it fail. `util/ad-hoc/2026-11-11_reproduce_gitleaks_pr_commit_window.py` rebuilds the action's window and the new range in a scratch repository. CI calls neither.

**A finding that is a false positive.** Commit a `.gitleaksignore` at the repo root holding the finding's `Fingerprint:` line as the log prints it, `<40-hex commit>:<file>:<rule>:<line>`, under a comment that names the class. A fingerprint that does not start with a commit is file-scoped and would hide a later secret on that line: never add one.

**Not covered on a pull request**, as before this change: a commit that a force-push removed from the branch before any run scanned it (`cancel-in-progress` cancels the run that would have), and whatever a `.gitleaks.toml` or `.gitleaksignore` added by the pull request itself allows, because the scan reads both from the merge checkout. On `push`, the action's `--first-parent` still leaves out the commits a merge commit brought in; the pull-request scan covered them when they came through a pull request.

**When a step fails.**

- `Install Gitleaks (pull request)` fails at `sha256sum`: the downloaded tarball does not match `GITLEAKS_SHA256`. After an engine bump, set `GITLEAKS_VERSION` on this step and on the action step, and take the digest from the `linux_x64` line of the new release's `gitleaks_<version>_checksums.txt`, never from the file the runner downloaded. The step also refuses a runner that is not `Linux/X64`.
- The scan fails with `is not a commit in this checkout`: `pull_request.base.sha` or `pull_request.head.sha` is not a commit the checkout holds. Check that the job's checkout still sets `fetch-depth: 0`.
- The scan fails with `octopus merge(s)`: redo the merge as two-parent merges, one branch at a time, and push.
- The self-test errors at setup with `GITLEAKS_PARITY_REQUIRED=1 but no gitleaks binary`: neither path put the binary on `PATH`. `ci.yml` runs on `push`, `pull_request` and `workflow_dispatch`; an event added to `on:` that the action rejects fails `test_the_action_no_longer_scans_a_pull_request` first.
- A token you planted stays green: on a pull request a commit already on the base branch is outside `<base>..<head>`, a `push` whose payload has no commits scans nothing, and a `.gitleaks.toml` without `[extend] useDefault = true` loads no built-in rule.

Local commands, run at the repo root:

```bash
gitleaks git --redact .
gitleaks dir --redact .
gitleaks git --redact --log-opts="--remerge-diff origin/main..HEAD" .
```

`git` scans history and `dir` scans the working tree, gitignored files included. The third scans what a pull request from the current branch into an up-to-date `main` would, without the step's `git` filter.

---

## NPZ Artifact Schema

`validate_npz_contract` requires `float32` on `X`, `y`, and `y_reg` only. That rule runs for a 2-D artifact and a 3-D artifact. No other key is required to be `float32`.

### Tabular keys

| Key | Shape | Description |
|-----|-------|-------------|
| `X_train` | `(n_train, n_features)` | Training features |
| `y_train` | `(n_train, n_classes)` | Training labels (one-hot) |
| `X_val` | `(n_val, n_features)` | In-loop validation features (presence-conditional) |
| `y_val` | `(n_val, n_classes)` | In-loop validation labels (one-hot; presence-conditional) |
| `X_test` | `(n_test, n_features)` | Test features |
| `y_test` | `(n_test, n_classes)` | Test labels (one-hot) |

`y_reg_{split}`, when present, must also be `float32`. Its shape is not part of this gate.

`NPZ_SPLITS` is `("train", "val", "test")` — `"val"` joined in #187 and `"full"` left in #190. Fake producers default to 0.8 / 0.1 / remainder (`FAKE_VAL_RATIO_DEFAULT`). Live artifacts may omit `val`.

### Sequence keys (3-D `X`)

These apply when `X_train` is `(W, L, F)`. `{split}` is each of `train` / `val` / `test` that carries `X_{split}`. A split with no `X_{split}` is not sequence-checked. An omitted optional key is skipped, never required.

| Key | Shape the validator requires | Rule |
|-----|------------------------------|------|
| `dt_{split}` | `(W, L)` | Required unless `t_{split}` is present. After the shape check: finite, then `>= 0`, then column 0 is `0`. `-inf` / `NaN` / `+inf` are reported as non-finite, not as a negative gap or a first-column breach. Dtype is not checked. |
| `t_{split}` | not shape-checked on its own | Required unless `dt_{split}` is present. When both are present they must agree under `np.allclose(..., atol=dt_atol)` (`dt_atol` default `1e-6`; numpy's default `rtol` of `1e-5` also applies, so the tolerance grows with the gap): the comparison uses `0` in column 0 and `diff(t)` after that. `t` itself is not finiteness-checked. |
| `target_dt_{split}` | `(W,)` | Optional. Finite and `>= 0`. Zero is allowed. A `(W, 1)` column is rejected. Dtype is not checked. |
| `seq_lengths_{split}` | `(W,)` | Optional. An integer dtype. `bool` and floating dtypes are refused, even when every value is a whole number. Every value in `[1, L]`, where `L` is that split's `X` window length (`X.shape[1]`). |
| `observed_mask_{split}`, `padding_mask_{split}` | `(W, L)` | Optional. Every value is `0` or `1`. Where both masks are present, `observed_mask` must be `0` wherever `padding_mask == 0`. |
| `date_{split}`, `window_end_date_{split}`, `ticker_code_{split}`, `ticker_vocab` | not checked | The gate does not read them. |

A zero-window partition (`W == 0`) passes the per-window comparisons. A legacy `*_full` array is not a partition: nothing here requires it, checks it, or forbids it, including a `float64` `X_full` or a `dt_full` the sequence rules would refuse. Missing `X_train` raises `KeyError` from the rank probe; it is not a `JuniperDataContractError`.

### Three-way `train` / `val` / `test`

#187 is the client-side half of the three-way partition contract (design decision O-1; Chunk 2 of the juniper-ml partition plan `notes/JUNIPER_2026-08-30_JUNIPER-ECOSYSTEM_PARTITION-IMPLEMENTATION-PLAN.md`, which also closes that plan's S-3). Pairs with juniper-data#353 (producer-side sizing). It is **not** a breaking validator change.

#190 then removed `"full"` from the same constant for decision 11 (juniper-ml `notes/JUNIPER_2026-08-29_JUNIPER-ECOSYSTEM_TRAIN-EVAL-TEST-PARTITION-DESIGN.md` §9.5). That half **is** breaking, for anything that imported `"full"` or read `X_full` off the fakes.

| Surface | Now (#187, then #190) | Constraint |
|---------|-----------------------|------------|
| `NPZ_SPLITS` | `("train", "val", "test")` | `"full"` is gone — decision 11 shipped here in #190 and producer-side in juniper-data#369. An artifact produced before 2026-09-05 still carries `*_full`; consumers keep tolerating it (present but unvalidated), nothing requires it, and nothing asserts it is absent. |
| `validate_npz_contract` | Iterates `NPZ_SPLITS` under `if x_key in arrays` | A split the artifact does not carry is skipped, so a missing `X_val` does not `KeyError`. The `float32` rule still applies to every `X` / `y` / `y_reg` partition that is present, including a two-partition artifact. |
| `testing/generators._split_dataset` | Three contiguous, index-disjoint blocks of one shuffled array | `train` = `train_ratio` (default 0.8); `val` = `FAKE_VAL_RATIO_DEFAULT` (0.1); `test` takes the remainder so no row is dropped. |
| `FakeDataClient` metadata | Gains `n_val`; `n_full` is the partition sum | Length identity is `n_full == n_train + n_val + n_test` (risk R-5). Pins assert `n_val > 0` so the sum cannot pass vacuously. Since #190 `n_full` is computed from the three counts rather than `len(X_full)`, matching `DatasetMeta.n_samples` (juniper-data#358). |
| `FakeDataClient.get_preview` | Serves the first `n` rows of `X_train` | It read `X_full` until #190. For a shuffled tabular artifact `train` is distributionally the whole set; for a **sequence** artifact it is the chronologically earliest block, so a preview no longer samples the later rows. |

**Consumer pitfall.** At the default 0.8 train ratio a 200-row fake (`n_spirals=2`, `n_points_per_spiral=100`) splits **160 / 20 / 20**, not 160 / 40. Assertions that pin `X_test`'s size against `FakeDataClient` will move. `JuniperDataClient.download_artifact_npz` still returns whatever the server wrote — this change does not alter the HTTP payload.

Pins: `tests/test_fake_client.py` (`test_metadata_total_equals_the_partition_sum` — #190 rewrote the union pin, which had compared against `X_full`, into this reference-free form — and `test_create_dataset_returns_metadata`); `tests/test_npz_val_partition.py` (`test_npz_splits_is_train_val_test`, `test_npz_splits_does_not_readmit_full`); `_NPZ_KEYS` in `tests/test_fake_client.py` and `tests/test_fake_client_batch.py`, now the six contract keys asserted by set equality.

### `validate_npz_contract`

Public helper that classifies a loaded artifact, enforces the Data Contract's `float32` dtype, and enforces the WS-1 sequence rules.

```python
from juniper_data_client import validate_npz_contract, ContractKind

kind: ContractKind = validate_npz_contract(arrays)  # "tabular" or "sequence"
```

| Return | Meaning |
|--------|---------|
| `"tabular"` | 2-D `X` (legacy path). Only the dtype rule applies: `X` / `y` / `y_reg` are `float32` in every partition present. |
| `"sequence"` | 3-D `X` `(W, L, F)` with irregular-Δt keys. The same dtype rule, plus: `dt` finite, `dt >= 0`, `dt[:, 0] == 0`; consistent `t` / `dt`; `target_dt` (if present) `(W,)`, finite, `>= 0`; `seq_lengths` (if present) `(W,)`, an integer dtype, every value in `[1, L]`; optional binary masks. |

**Raises:** `JuniperDataContractError` (also a `ValueError`) when `X` is neither 2-D nor 3-D, when an `X` / `y` / `y_reg` partition is not `float32`, or when any 3-D rule fails. Contract violations are detected locally after download, so `status_code` stays `None`. The return type is `ContractKind` (`Literal["tabular", "sequence"]`); `CONTRACT_KIND_TABULAR` / `CONTRACT_KIND_SEQUENCE` are `Final[ContractKind]`.

**Scope of the W1.4 rules** (findings F-P3 / F-S3 and ruling R2 of juniper-ml `notes/JUNIPER_2026-10-03_JUNIPER-RECURRENCE_EQUITIES-END-TO-END-AUDIT-AND-DEVELOPMENT-PLAN.md`). Every rule is presence-conditional: a partition or optional key the artifact does not carry is skipped, never required. The dtype rule covers `X` / `y` / `y_reg` only. `dt`, `t`, `target_dt`, the masks, `date`, `window_end_date`, `ticker_code` and `ticker_vocab` are not dtype-checked (a producer may emit `observed_mask` as `uint8` and `date` as `int32`; other dtypes on those keys still pass). A big-endian `>f4` array counts as `float32` because the check compares the scalar type, not dtype equality. A legacy `*_full` pair is not a partition, so no rule reaches it: tolerated, never required, never forbidden. The `float32` enforcement **applies the plan's recommended R2 pending the Overtoad's ruling (the alternative is documented dtype tolerance)**.

Check order is the order of the messages below: `X_train` rank, then the dtype rule across every present partition, then the sequence rules for each split that has `X_{split}`. An `np.lib.npyio.NpzFile` is accepted (it supports `in` and `[]`). Keyword-only `dt_atol` (default `1e-6`) is the absolute tolerance for the `t` / `dt` consistency check; it is passed to `np.allclose`, whose default relative tolerance (`1e-5`) also applies.

#### Rejection messages

`str(exc)` is the whole message. `{split}` is `train`, `val`, or `test`. `{key}` is the stem plus that split (`X_train`, `dt_val`, …).

| Rule | Message |
|------|---------|
| Rank of `X_train` | `X must be 2-D (tabular) or 3-D (sequence), got {ndim}-D` |
| Dtype | `{key} must be float32, got {dtype}` |
| 3-D split has neither `t` nor `dt` | `{split}: a 3-D artifact needs at least one of '{t_key}' / '{dt_key}'` |
| `dt` shape | `{dt_key} shape {actual} != {expected}` |
| `dt` not finite | `{dt_key} has non-finite values` |
| `dt` negative | `{dt_key} has negative gaps` |
| `dt` first column | `{dt_key}[:, 0] must be 0 by convention` |
| `t` vs `dt` | `{split}: t_ and dt_ are inconsistent` |
| `target_dt` shape | `{target_dt_key} shape {actual} != {expected}` |
| `target_dt` not finite | `{target_dt_key} has non-finite values` |
| `target_dt` negative | `{target_dt_key} has negative horizons` |
| `seq_lengths` shape | `{seq_lengths_key} shape {actual} != {expected}` |
| `seq_lengths` dtype | `{seq_lengths_key} must be an integer dtype, got {dtype}` |
| `seq_lengths` below 1 | `{seq_lengths_key} has values below 1 (must be in [1, {L}])` |
| `seq_lengths` above `L` | `{seq_lengths_key} has values above the window length {L} (must be in [1, {L}])` |
| Mask shape | `{mask_key} shape {actual} != {expected}` |
| Mask values | `{mask_key} must be binary (0/1)` |
| Observed on a padded step | `{split}: observed_mask=1 on a padded (padding_mask=0) step` |

Pins: `tests/test_contract.py` (one rejection test per new W1.4 rule, plus the earlier WS-1 raise sites). Download does not call this helper; `download_artifact_npz` returns the arrays the server wrote.

---

## HTTP Behavior

### Retry Strategy

- **Retried status codes:** 429, 500, 502, 503, 504
- **Retried methods:** `HEAD`, `GET`, `PUT` only (`RETRY_ALLOWED_METHODS`). POST, PATCH, and DELETE are **not** auto-retried — a transient 5xx after the server had already applied the mutation used to duplicate dataset creation or repeat deletes (XREPO-11). Callers that need retry for mutations must layer their own idempotency (for example a client-supplied dataset `name` so POST collapses via server-side dedupe).
- **Backoff:** Exponential with configurable factor (default 0.5s)
- **Connection pooling:** 10 connections, 10 max pool size

### Authentication

If `api_key` is provided, it is sent as `X-API-Key` on every request. Otherwise the client reads `JUNIPER_DATA_API_KEY_FILE` (a path whose stripped contents are the key, e.g. `/run/secrets/juniper_data_api_keys`) and then `JUNIPER_DATA_API_KEY`. An unreadable or empty `_FILE` falls through to the plain env var.

### Request correlation

When `juniper-observability` is installed and the calling thread has a non-empty `request_id_var`, `_request()` copies it into outbound `X-Request-ID`. `ImportError` and `LookupError` silently no-op. Caller-supplied `X-Request-ID` headers always win. Standalone install: `pip install juniper-data-client[observability]`.

### API Prefix

All requests target `/v1/` endpoints on the configured `base_url`.

---

## Environment Variables

| Variable | Purpose | Used By |
|----------|---------|---------|
| `JUNIPER_DATA_API_KEY` | API key for authentication (fallback if `api_key=` and `_FILE` are unset) | `JuniperDataClient.__init__` |
| `JUNIPER_DATA_API_KEY_FILE` | Path to a file whose stripped contents are the API key (Docker-secret indirection; wins over the plain env var, loses to `api_key=`) | `_resolve_api_key_from_env` |
| `JUNIPER_DATA_URL` | Service URL used by consuming applications (not read by this client) | juniper-cascor, juniper-canopy |

---

## Coverage Gate Reference

Relocated verbatim from `AGENTS.md` § Quick Reference → Coverage (2026-10-26, to keep the always-loaded file under its memory budget when the Overtoad's revised `tmp/` counting ruling landed) so it is read on demand rather than loaded into every session.

Reproduce the CI coverage gate locally (full suite):

```bash
make coverage                 # convenience wrapper
bash util/run_coverage.bash   # source of truth (mirrors .github/workflows/ci.yml)
```

Gate: 80% aggregate (override with `COVERAGE_FAIL_UNDER=<n>`). The script runs the full suite by design so the percentage matches CI; for a narrower run use plain `pytest`.

`python3 util/run_tests.py unit` runs the same gate with the commands `ci.yml` runs, the per-file gate included: see [Running Tests Locally](#running-tests-locally).

---

## Running Tests Locally

`util/run_tests.py` runs any subset of this repo's tests with the commands CI runs. It reads them from the workflows on every run, so it cannot drift from CI. It installs nothing: install the `[test]` extra (`pip install -e ".[test]"`) into the environment you run it with. The extra carries `juniper-ci-tools>=0.10.0,<0.12.0`, which is both the runner's engine and the per-file gate; without it the script prints the `pip install` that adds it and exits `3`.

```bash
python3 util/run_tests.py                       # what a pull request gates on: unit-tests and integration-tests
python3 util/run_tests.py unit                  # the unit tests, then the coverage floor and the per-file gate
python3 util/run_tests.py client -- -x -vv      # tests/test_client.py alone (gates off); after -- goes to pytest
python3 util/run_tests.py --changed             # the lanes and test files the branch touches (vs origin/main)
python3 util/run_tests.py --failed              # the failures of the last run, again
python3 util/run_tests.py --help                # every selector, option and exit code
```

**Lanes.** Each lane is a workflow job that runs pytest, named by its job id:

| Selector | What it runs |
|---|---|
| `unit-tests` (`unit`) | `ci.yml`'s unit tests: pytest on `tests/` with coverage, then `coverage report --fail-under=${COVERAGE_FAIL_UNDER}` (80, from the workflow's `env:`) and `juniper-coverage-gap-map --enforce`. `tests` names it too |
| `integration-tests` (`integration`) | `ci.yml`'s `-m integration` run. Exit 5 (no tests collected, which is today's state) passes, as the step's `rc=$?` rule makes it pass in CI |
| `generator-parity` | optional: `tests/test_generator_parity.py` with `JUNIPER_DATA_CLIENT_REQUIRE_LIVE_REGISTRY=1`, which makes its skip a failure. Needs `juniper-data[api]` installed; no service runs, as the test imports juniper-data's registry |
| `security` | optional: the `Security Scans` job's test step, `tests/test_gitleaks_pr_scan.py` with `GITLEAKS_PARITY_REQUIRED=1`. Needs the gitleaks binary on `PATH`, or named by `GITLEAKS_BIN`. The job's Bandit, pip-audit and Gitleaks scans are left out: they run no test, and pre-commit runs Bandit and Gitleaks locally |
| `slow-or-integration-tests` (`slow-or-integration`) | optional: `scheduled-tests.yml`'s nightly `-m integration` run, which CI never runs on a pull request |
| `all` (the default) | `unit-tests` and `integration-tests`: every lane a pull request gates on that the `[test]` extra can run |
| `optional` | `generator-parity`, `security` and `slow-or-integration-tests`; each runs only when named |
| `unittest` | every suite a workflow runs with `python3 -m unittest`: none today, as every test here is pytest's |

A test file under `tests/` can be named by path, file name or stem (`tests/test_client.py`, `test_client.py`, `test_client`, `client`), by a glob (`'*gitleaks*'`), or narrowed to a class or test (`tests/test_client.py::TestHealthEndpoints`, or `tests.test_client.TestHealthEndpoints`). `unit-tests`' pytest then runs on it alone, with the coverage gates off.

**How a lane is read.** A job's steps that run pytest, `coverage report` or a command given `--coverage-json` are its commands. `--list` names every other step as left out, and a left-out step that runs a test is refused instead, so no test is dropped unseen. The runner expands `${{ env.NAME }}`, `$NAME` and `${NAME}` from the workflow's, the job's and the step's `env:` blocks, runs each step with those variables set, and reads the rc-capture idiom (`set +e`, the command, `rc=$?`, `if [ "$rc" = "5" ]; then exit 0; fi`, `exit "$rc"`) as "exit 5 passes". A command it still cannot run without a shell is a usage error that names the step: teach the runner that shape in the same change.

**How it runs.** Every selected job runs (CI stops at the first failure), each step in its own process group with stdin from /dev/null, `-j auto` jobs at a time. A job that fails alongside others is re-run alone, and passes as `RERUN-PASS` if it then passes. Each child gets `PYTHONPATH` set to this checkout, so a lane tests this checkout's code: the preflight refuses a lane whose package would import from somewhere else, and names any missing requirement with the `pip install` that adds it. `TMPDIR` is never the system temp directory, `DISPLAY` and `WAYLAND_DISPLAY` are removed, and the D-Bus session address points nowhere. The coverage data, every `--cov-report` file and the `--junitxml` report go to the run directory, never into the checkout, whose `reports/` is not gitignored.

| Option | Effect |
|---|---|
| `-k EXPR` | only tests whose name matches (pytest `-k` / unittest `-k`; repeatable). Turns the coverage gates off |
| `--changed`, `--base REF` | add what the branch touches, against the merge base with `--base` (default `origin/main`): each gating lane whose workflow, installed package, `pyproject.toml` or test directory a changed file is in, else the test files that name a changed file |
| `--failed`, `--lf` | add the jobs that failed or timed out in the last recorded run of this checkout |
| `-l`, `--list` | list what the selectors select, the steps left out and why a lane is optional, and exit |
| `-j N`, `--jobs N` | jobs at once (`auto`: half the CPUs, at most 8). `-j 1` runs them in order |
| `-x`, `--fail-fast` | start nothing new after the first failure |
| `--timeout SECONDS` | per step (default 900; `0`: none); the step's process group is killed when it expires |
| `--no-rerun` | do not re-run a failed job alone |
| `--no-coverage` | run pytest without coverage and skip the coverage gates |
| `--python PATH` | the interpreter for every command (default: the one running the script), for example `"$VIRTUAL_ENV/bin/python"` |
| `-n`, `--dry-run` | print the environment, the preflight and every command; run and write nothing |
| `--clean-env` | also remove `CLAUDE*`, `JUNIPER_*` and `WTC_*` variables from the children, as on a CI runner |
| `--tmpdir DIR` | the children's `TMPDIR` (default: the inherited one, else the primary checkout's `tmp/`) |
| `-s`, `--stream` | show each step's output live (the default when one job is selected) |
| `-q`, `--quiet` | print only failures and the summary |
| `--tail N` | lines of a failing step's output to print (default 30) |
| `--color WHEN` | `auto`, `always` or `never` |
| `--log-dir DIR` | where run directories go |
| `--checkout DIR` | the checkout to test (default: the one holding the script) |

Arguments after `--` go to the runner of the selected jobs (`-- -x -vv` for pytest).

**Records.** Each run writes one log per step, `summary.json` (schema 1) and `summary.txt` under the primary checkout's `tmp/run-tests/<checkout name>/<UTC stamp>/`, with a `latest` link, and each lane's coverage data, coverage reports and JUnit XML beside its logs. Nothing is pruned.

**Exit codes.** `0` passed; `1` a job failed or timed out; `2` a usage error, or a workflow the runner cannot read; `3` nothing failed, but a lane could not run (UNAVAILABLE); `5` `-k` matched no test; `130` interrupted.

`util/run_tests.py` is a thin spec over the shared engine, `juniper_ci_tools.run_tests` (juniper-ci-tools 0.10, whose canonical home is juniper-ml's `juniper-ci-tools/` tree). The spec declares this repo's lane strategies, the `OPT_IN` table and the `--help` text as a `RepoSpec`; everything that runs is the engine's. `tests/test_run_tests.py` pins the spec against the real workflows and this section, through the engine's public API only, and the `unit-tests` job collects it with the rest of `tests/`. The engine's own suite is juniper-ml's `juniper-ci-tools/tests/test_run_tests.py`. The `[test]` extra and the two later `juniper-ci-tools` installs in jobs that install it (the per-file gate's, and `dependency-docs`') ask for the same range, the script's `ENGINE_REQUIREMENT`, so no later step replaces the engine a job's tests ran with. `util/run_coverage.bash` (`make coverage`) still reproduces the coverage floor on its own.

---

## Test Markers and Commands

### Running Tests

```bash
python3 util/run_tests.py           # CI's test lanes, as CI runs them: see Running Tests Locally
pytest tests/ -v                    # All tests
pytest tests/ -m unit -v            # Unit tests only
pytest tests/ --cov=juniper_data_client --cov-report=term-missing --cov-fail-under=80
```

### Test Files

| File | Purpose |
|------|---------|
| `tests/test_client.py` | Unit tests for `JuniperDataClient` (includes URL normalization) |
| `tests/test_fake_client.py` | Tests for `FakeDataClient` testing utility |
| `tests/test_contract.py` | `validate_npz_contract` raise sites |
| `tests/test_retry_policy.py` | `RETRY_ALLOWED_METHODS` / `RETRYABLE_STATUS_CODES` |
| `tests/test_gitleaks_pr_scan.py` | The `Security Scans` job's Gitleaks wiring and its pull-request scan step; see [Secret scan (Gitleaks)](#secret-scan-gitleaks) |
| `tests/test_run_tests.py` | `util/run_tests.py`, the local test runner; see [Running Tests Locally](#running-tests-locally) |
| `tests/conftest.py` | Shared fixtures |

### Quality Checks

```bash
mypy juniper_data_client --strict    # Type checking
flake8 juniper_data_client           # Linting
black --check juniper_data_client    # Format check
isort --check-only juniper_data_client  # Import order
```

---

**Last Updated:** November 28, 2026
**Version:** 0.5.6
**Maintainer:** Paul Calnon
