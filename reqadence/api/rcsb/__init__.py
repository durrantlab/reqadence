# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 University of Pittsburgh — Of the Commonwealth System of Higher Education
# Source: https://github.com/durrantlab/reqadence

"""RCSB Data API client and entry model."""

from .client import RCSB_BASE_URL, RCSB_FILES_URL, RCSBClient
from .errors import RCSBPayloadError
from .model import (
    BindingAffinity,
    ChemComp,
    ChemCompRelated,
    Enrichment,
    LigandValidationScore,
    NonpolymerEntity,
    NonpolymerEntityInstance,
    PolymerEntity,
    RCSBEntry,
    TargetCofactor,
)

__all__: list[str] = [
    "RCSB_BASE_URL",
    "RCSB_FILES_URL",
    "BindingAffinity",
    "ChemComp",
    "ChemCompRelated",
    "Enrichment",
    "LigandValidationScore",
    "NonpolymerEntity",
    "NonpolymerEntityInstance",
    "PolymerEntity",
    "RCSBClient",
    "RCSBEntry",
    "RCSBPayloadError",
    "TargetCofactor",
]
