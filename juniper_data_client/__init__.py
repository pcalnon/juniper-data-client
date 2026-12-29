"""JuniperData Client - Python client library for the JuniperData REST API.

This package provides a simple, robust client for interacting with the JuniperData
dataset generation service, used by both JuniperCascor and juniper-canopy.
"""

import logging

from juniper_data_client.client import JuniperDataClient, RequestHook
from juniper_data_client.constants import ContractKind
from juniper_data_client.contract import validate_npz_contract
from juniper_data_client.exceptions import JuniperDataClientError, JuniperDataConfigurationError, JuniperDataConnectionError, JuniperDataContractError, JuniperDataNotFoundError, JuniperDataTimeoutError, JuniperDataValidationError

# LR-85 (juniper-ml notes/JUNIPER_2026-12-24_JUNIPER-ECOSYSTEM_LOGGING-REQUIREMENTS.md): a library configures no handler
# and writes no file. The NullHandler on the package's top-level logger keeps a host that configures no logging from
# getting this package's WARNING and ERROR records on stderr through logging's last-resort handler. A host that does
# configure logging gets every record, at the level it sets.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = "0.6.0"

__all__ = [
    "JuniperDataClient",
    "validate_npz_contract",
    "JuniperDataClientError",
    "JuniperDataConfigurationError",
    "JuniperDataConnectionError",
    "JuniperDataContractError",
    "JuniperDataNotFoundError",
    "JuniperDataTimeoutError",
    "JuniperDataValidationError",
    # METRICS-MON R4.3 / seed-13: instrumentation hook type alias
    # exported so consumers can type their hook closures.
    "RequestHook",
    # APD-DCLIENT-006: the validate_npz_contract return Literal, exported so
    # consumers can annotate and exhaustively match on the result.
    "ContractKind",
    "__version__",
]
