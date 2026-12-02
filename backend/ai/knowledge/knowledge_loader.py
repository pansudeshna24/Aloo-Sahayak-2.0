"""
===============================================================================
Open Knowledge Framework (OKF) Knowledge Loader

Loads validated and linked OKF documents from disk into memory.

Responsibilities
----------------
1. Load OKF JSON documents.
2. Validate loaded documents.
3. Cache frequently accessed documents.
4. Search loaded documents.
5. Provide graph-ready documents for GraphBuilder.

Pipeline

JSON File
     │
     ▼
Load
     │
     ▼
Deserialize
     │
     ▼
Validate
     │
     ▼
Cache
     │
     ▼
Search
     │
     ▼
Graph Builder

===============================================================================
"""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.ai.knowledge.okf_schema import (
    OKFDocument,
)

from backend.ai.knowledge.validator import (
    OKFValidator,
)

# =============================================================================
# Logger
# =============================================================================

logger = logging.getLogger(__name__)

# =============================================================================
# Loader Configuration
# =============================================================================

DEFAULT_ENCODING = "utf-8"

SUPPORTED_EXTENSION = ".json"

ENABLE_VALIDATION = True

ENABLE_CACHE = True

RECURSIVE_LOADING = True

# =============================================================================
# Cache Configuration
# =============================================================================

MAX_CACHE_SIZE = 500

# =============================================================================
# Loader Result
# =============================================================================

@dataclass
class LoaderResult:
    """
    Stores the result of the knowledge loading process.
    """

    documents: List[OKFDocument] = field(
        default_factory=list
    )

    loaded_documents: int = 0

    cached_documents: int = 0

    failed_documents: int = 0

    confidence: float = 1.0

    warnings: List[str] = field(
        default_factory=list
    )

    errors: List[str] = field(
        default_factory=list
    )

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )

    # -------------------------------------------------------------------------
    # Error Handling
    # -------------------------------------------------------------------------

    def add_error(
        self,
        message: str,
    ) -> None:
        """
        Add an error.
        """

        self.errors.append(
            message
        )

    # -------------------------------------------------------------------------
    # Warning Handling
    # -------------------------------------------------------------------------

    def add_warning(
        self,
        message: str,
    ) -> None:
        """
        Add a warning.
        """

        self.warnings.append(
            message
        )

    # -------------------------------------------------------------------------
    # Metadata
    # -------------------------------------------------------------------------

    def update_metadata(
        self,
        key: str,
        value: Any,
    ) -> None:
        """
        Update metadata.
        """

        self.metadata[key] = value

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    def summary(
        self,
    ) -> Dict[str, Any]:
        """
        Return loading summary.
        """

        return {

            "loaded_documents": self.loaded_documents,

            "cached_documents": self.cached_documents,

            "failed_documents": self.failed_documents,

            "warnings": len(
                self.warnings
            ),

            "errors": len(
                self.errors
            ),

            "confidence": self.confidence,

        }

    # -------------------------------------------------------------------------
    # String Representation
    # -------------------------------------------------------------------------

    def __str__(
        self,
    ) -> str:
        """
        Human-readable representation.
        """

        return (

            f"LoaderResult("

            f"loaded={self.loaded_documents}, "

            f"cached={self.cached_documents}, "

            f"failed={self.failed_documents}, "

            f"errors={len(self.errors)}, "

            f"warnings={len(self.warnings)})"

        )

