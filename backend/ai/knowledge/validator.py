"""
===============================================================================
Open Knowledge Framework (OKF) Validator

Validates structured OKF documents before they are stored,
linked into Neo4j, or indexed for retrieval.

Pipeline

OKFDocument
     │
     ▼
Schema Validation
     │
     ▼
Entity Validation
     │
     ▼
Relationship Validation
     │
     ▼
Knowledge Graph Validation
     │
     ▼
Validation Report

===============================================================================
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from backend.ai.knowledge.okf_schema import (
    CropType,
    EntityType,
    ImageReference,
    OKFDocument,
    OKFEntity,
    OKFMetadata,
    OKFRelationship,
    OKFSection,
    Reference,
    RelationType,
)

# =============================================================================
# Logger
# =============================================================================

logger = logging.getLogger(__name__)

# =============================================================================
# Validator Configuration
# =============================================================================

DEFAULT_MAX_WARNINGS = 100

DEFAULT_MAX_ERRORS = 100

MIN_ENTITY_CONFIDENCE = 0.40

MIN_RELATIONSHIP_CONFIDENCE = 0.40

STRICT_MODE = False

# =============================================================================
# Validation Severity
# =============================================================================

SEVERITY_INFO = "INFO"

SEVERITY_WARNING = "WARNING"

SEVERITY_ERROR = "ERROR"

# =============================================================================
# Validation Report
# =============================================================================

@dataclass
class ValidationReport:
    """
    Stores the results of validating an OKF document.
    """

    valid: bool = True

    errors: List[str] = field(default_factory=list)

    warnings: List[str] = field(default_factory=list)

    info: List[str] = field(default_factory=list)

    statistics: Dict[str, Any] = field(default_factory=dict)

    # -------------------------------------------------------------------------
    # Error Handling
    # -------------------------------------------------------------------------

    def add_error(
        self,
        message: str,
    ) -> None:
        """
        Add an error message.
        """

        self.valid = False

        if len(self.errors) < DEFAULT_MAX_ERRORS:

            self.errors.append(message)

    # -------------------------------------------------------------------------
    # Warning Handling
    # -------------------------------------------------------------------------

    def add_warning(
        self,
        message: str,
    ) -> None:
        """
        Add a warning message.
        """

        if len(self.warnings) < DEFAULT_MAX_WARNINGS:

            self.warnings.append(message)

    # -------------------------------------------------------------------------
    # Information
    # -------------------------------------------------------------------------

    def add_info(
        self,
        message: str,
    ) -> None:
        """
        Add informational message.
        """

        self.info.append(message)

    # -------------------------------------------------------------------------
    # Statistics
    # -------------------------------------------------------------------------

    def update_statistics(
        self,
        key: str,
        value: Any,
    ) -> None:
        """
        Update validation statistics.
        """

        self.statistics[key] = value

    # -------------------------------------------------------------------------
    # Merge Reports
    # -------------------------------------------------------------------------

    def merge(
        self,
        other: "ValidationReport",
    ) -> None:
        """
        Merge another validation report.
        """

        if not other.valid:

            self.valid = False

        self.errors.extend(other.errors)

        self.warnings.extend(other.warnings)

        self.info.extend(other.info)

        self.statistics.update(other.statistics)

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    def summary(
        self,
    ) -> Dict[str, Any]:
        """
        Return validation summary.
        """

        return {

            "valid": self.valid,

            "errors": len(self.errors),

            "warnings": len(self.warnings),

            "info": len(self.info),

            "statistics": self.statistics,

        }

    # -------------------------------------------------------------------------
    # String Representation
    # -------------------------------------------------------------------------

    def __str__(
        self,
    ) -> str:

        return (

            f"ValidationReport("
            f"valid={self.valid}, "
            f"errors={len(self.errors)}, "
            f"warnings={len(self.warnings)}, "
            f"info={len(self.info)})"

        )

# =============================================================================
# OKF Validator
# =============================================================================

class OKFValidator:
    """
    Validator for Open Knowledge Framework (OKF) documents.

    Responsibilities
    ----------------
    1. Validate document metadata.
    2. Validate document sections.
    3. Validate entities.
    4. Validate relationships.
    5. Validate references.
    6. Validate image information.
    7. Validate graph consistency.
    """

    def __init__(
        self,
        strict_mode: bool = STRICT_MODE,
    ) -> None:
        """
        Initialize the validator.
        """

        logger.info("Initializing OKF Validator...")

        self.strict_mode = strict_mode

        #
        # Runtime Statistics
        #

        self.documents_validated = 0

        self.total_errors = 0

        self.total_warnings = 0

        logger.info(
            "OKF Validator initialized successfully."
        )

    # =========================================================================
    # Internal Helpers
    # =========================================================================

    @staticmethod
    def _is_empty(
        value: Optional[str],
    ) -> bool:
        """
        Check whether a string is empty.
        """

        return value is None or not value.strip()

    @staticmethod
    def _is_confidence_valid(
        confidence: float,
    ) -> bool:
        """
        Validate confidence score.
        """

        return 0.0 <= confidence <= 1.0

    @staticmethod
    def _normalize_name(
        name: str,
    ) -> str:
        """
        Normalize names for duplicate detection.
        """

        return " ".join(

            name.lower().split()

        )

    # =========================================================================
    # Runtime Management
    # =========================================================================

    def reset_statistics(
        self,
    ) -> None:
        """
        Reset runtime statistics.
        """

        self.documents_validated = 0

        self.total_errors = 0

        self.total_warnings = 0

    # =========================================================================
    # Runtime Statistics
    # =========================================================================

    def runtime_statistics(
        self,
    ) -> Dict[str, Any]:
        """
        Return validator runtime statistics.
        """

        return {

            "documents_validated": self.documents_validated,

            "total_errors": self.total_errors,

            "total_warnings": self.total_warnings,

            "strict_mode": self.strict_mode,

        }

    # =========================================================================
    # Metadata Validation
    # =========================================================================

    def validate_metadata(
        self,
        metadata: OKFMetadata,
    ) -> ValidationReport:
        """
        Validate document metadata.
        """

        report = ValidationReport()

        logger.info(
            "Validating metadata..."
        )

        if metadata is None:

            report.add_error(
                "Metadata is missing."
            )

            return report

        #
        # Title
        #

        if self._is_empty(metadata.title):

            report.add_error(
                "Document title is missing."
            )

        #
        # Document ID
        #

        if self._is_empty(metadata.document_id):

            report.add_error(
                "Document ID is missing."
            )

        #
        # Version
        #

        if self._is_empty(metadata.version):

            report.add_warning(
                "Document version is missing."
            )

        #
        # Generated Time
        #

        if self._is_empty(metadata.generated_at):

            report.add_warning(
                "Generation timestamp is missing."
            )

        report.update_statistics(

            "metadata_validated",

            True,

        )

        return report

    # =========================================================================
    # Crop Validation
    # =========================================================================

    def validate_crop(
        self,
        metadata: OKFMetadata,
    ) -> ValidationReport:
        """
        Validate crop information.
        """

        report = ValidationReport()

        if metadata.crop is None:

            report.add_error(
                "Crop information missing."
            )

            return report

        if not isinstance(

            metadata.crop,

            CropType,

        ):

            report.add_error(

                "Invalid crop type."

            )

            return report


        #
        # Potato-specific validation
        #

        if metadata.crop != CropType.POTATO:

            report.add_warning(

                f"Expected crop POTATO, found '{metadata.crop.name}'."

            )

        return report

    # =========================================================================
    # Fingerprint Validation
    # =========================================================================

    def validate_fingerprint(
        self,
        metadata: OKFMetadata,
    ) -> ValidationReport:
        """
        Validate document fingerprint.
        """

        report = ValidationReport()

        fingerprint = metadata.fingerprint

        if fingerprint is None:

            report.add_warning(
                "Fingerprint missing."
            )

            return report

        if "sha256" not in fingerprint:

            report.add_warning(
                "SHA256 fingerprint missing."
            )

        if "md5" not in fingerprint:

            report.add_warning(
                "MD5 fingerprint missing."
            )

        return report

    # =========================================================================
    # Statistics Validation
    # =========================================================================

    def validate_statistics(
        self,
        metadata: OKFMetadata,
    ) -> ValidationReport:
        """
        Validate metadata statistics.
        """

        report = ValidationReport()

        statistics = metadata.statistics

        if statistics is None:

            report.add_warning(
                "Statistics missing."
            )

            return report

        required = [

            "sections",

            "entities",

            "relationships",

            "references",

            "images",

        ]

        for key in required:

            if key not in statistics:

                report.add_warning(

                    f"Missing statistic: {key}"

                )

        return report

    # =========================================================================
    # Section Validation
    # =========================================================================

    def validate_sections(
        self,
        sections: List[OKFSection],
    ) -> ValidationReport:
        """
        Validate document sections.
        """

        report = ValidationReport()

        logger.info(
            "Validating sections..."
        )

        if not sections:

            report.add_error(
                "Document contains no sections."
            )

            return report

        report.update_statistics(
            "sections",
            len(sections),
        )

        return report

    # =========================================================================
    # Section Title Validation
    # =========================================================================

    def validate_section_titles(
        self,
        sections: List[OKFSection],
    ) -> ValidationReport:
        """
        Validate section titles.
        """

        report = ValidationReport()

        seen_titles: Set[str] = set()

        for section in sections:

            if self._is_empty(section.title):

                report.add_error(
                    "Section title is missing."
                )

                continue

            title = self._normalize_name(
                section.title
            )

            if title in seen_titles:

                report.add_warning(
                    f"Duplicate section title: {section.title}"
                )

            else:

                seen_titles.add(title)

        return report

    # =========================================================================
    # Section Content Validation
    # =========================================================================

    def validate_section_content(
        self,
        sections: List[OKFSection],
    ) -> ValidationReport:
        """
        Validate section content.
        """

        report = ValidationReport()

        for section in sections:

            if self._is_empty(section.content):

                report.add_warning(

                    f"Section '{section.title}' has no content."

                )

        return report

    # =========================================================================
    # Section Order Validation
    # =========================================================================

    def validate_section_order(
        self,
        sections: List[OKFSection],
    ) -> ValidationReport:
        """
        Validate section ordering.
        """

        report = ValidationReport()

        seen_orders: Set[int] = set()

        for section in sections:

            if section.order < 0:

                report.add_error(

                    f"Invalid section order: {section.order}"

                )

            if section.order in seen_orders:

                report.add_warning(

                    f"Duplicate section order: {section.order}"

                )

            else:

                seen_orders.add(section.order)

        return report

    # =========================================================================
    # Entity Validation
    # =========================================================================

    def validate_entities(
        self,
        entities: List[OKFEntity],
    ) -> ValidationReport:
        """
        Validate extracted entities.
        """

        report = ValidationReport()

        logger.info(
            "Validating entities..."
        )

        if not entities:

            report.add_error(
                "Document contains no entities."
            )

            return report

        report.update_statistics(
            "entities",
            len(entities),
        )

        return report

    # =========================================================================
    # Entity Name Validation
    # =========================================================================

    def validate_entity_names(
        self,
        entities: List[OKFEntity],
    ) -> ValidationReport:
        """
        Validate entity names.
        """

        report = ValidationReport()

        seen: Set[str] = set()

        for entity in entities:

            if self._is_empty(entity.name):

                report.add_error(
                    "Entity name is missing."
                )

                continue

            normalized = self._normalize_name(
                entity.name
            )

            if normalized in seen:

                report.add_warning(
                    f"Duplicate entity: {entity.name}"
                )

            else:

                seen.add(normalized)

        return report

    # =========================================================================
    # Entity Type Validation
    # =========================================================================

    def validate_entity_types(
        self,
        entities: List[OKFEntity],
    ) -> ValidationReport:
        """
        Validate entity types.
        """

        report = ValidationReport()

        for entity in entities:

            if not isinstance(
                entity.entity_type,
                EntityType,
            ):

                report.add_error(
                    f"Invalid entity type for '{entity.name}'."
                )

        return report

    # =========================================================================
    # Entity Confidence Validation
    # =========================================================================

    def validate_entity_confidence(
        self,
        entities: List[OKFEntity],
    ) -> ValidationReport:
        """
        Validate entity confidence scores.
        """

        report = ValidationReport()

        for entity in entities:

            if not self._is_confidence_valid(
                entity.confidence,
            ):

                report.add_error(
                    f"Invalid confidence for '{entity.name}'."
                )

                continue

            if entity.confidence < MIN_ENTITY_CONFIDENCE:

                report.add_warning(
                    f"Low confidence entity: {entity.name}"
                )

        return report

    # =========================================================================
    # Entity Description Validation
    # =========================================================================

    def validate_entity_descriptions(
        self,
        entities: List[OKFEntity],
    ) -> ValidationReport:
        """
        Validate entity descriptions.
        """

        report = ValidationReport()

        for entity in entities:

            if hasattr(entity, "description"):

                if self._is_empty(entity.description):

                    report.add_info(
                        f"No description for '{entity.name}'."
                    )

        return report

    # =========================================================================
    # Entity Metadata Validation
    # =========================================================================

    def validate_entity_metadata(
        self,
        entities: List[OKFEntity],
    ) -> ValidationReport:
        """
        Validate entity metadata.
        """

        report = ValidationReport()

        for entity in entities:

            if hasattr(entity, "metadata"):

                if entity.metadata is None:

                    report.add_info(
                        f"No metadata for '{entity.name}'."
                    )

        return report

    # =========================================================================
    # Relationship Validation
    # =========================================================================

    def validate_relationships(
        self,
        relationships: List[OKFRelationship],
    ) -> ValidationReport:
        """
        Validate extracted relationships.
        """

        report = ValidationReport()

        logger.info(
            "Validating relationships..."
        )

        if not relationships:

            report.add_warning(
                "Document contains no relationships."
            )

            return report

        report.update_statistics(
            "relationships",
            len(relationships),
        )

        return report

    # =========================================================================
    # Relationship Source / Target Validation
    # =========================================================================

    def validate_relationship_nodes(
        self,
        relationships: List[OKFRelationship],
    ) -> ValidationReport:
        """
        Validate relationship endpoints.
        """

        report = ValidationReport()

        for relationship in relationships:

            if self._is_empty(relationship.source):

                report.add_error(
                    "Relationship source is missing."
                )

            if self._is_empty(relationship.target):

                report.add_error(
                    "Relationship target is missing."
                )

        return report

    # =========================================================================
    # Relationship Type Validation
    # =========================================================================

    def validate_relationship_types(
        self,
        relationships: List[OKFRelationship],
    ) -> ValidationReport:
        """
        Validate relationship types.
        """

        report = ValidationReport()

        for relationship in relationships:

            if not isinstance(

                relationship.relation_type,

                RelationType,

            ):

                report.add_error(

                    f"Invalid relationship type between "

                    f"{relationship.source} "

                    f"and "

                    f"{relationship.target}."

                )

        return report

    # =========================================================================
    # Relationship Confidence Validation
    # =========================================================================

    def validate_relationship_confidence(
        self,
        relationships: List[OKFRelationship],
    ) -> ValidationReport:
        """
        Validate relationship confidence.
        """

        report = ValidationReport()

        for relationship in relationships:

            if not self._is_confidence_valid(

                relationship.confidence,

            ):

                report.add_error(

                    f"Invalid confidence for relationship "

                    f"{relationship.source} -> {relationship.target}"

                )

                continue

            if (

                relationship.confidence

                < MIN_RELATIONSHIP_CONFIDENCE

            ):

                report.add_warning(

                    f"Low-confidence relationship "

                    f"{relationship.source} -> {relationship.target}"

                )

        return report

    # =========================================================================
    # Duplicate Relationship Validation
    # =========================================================================

    def validate_duplicate_relationships(
        self,
        relationships: List[OKFRelationship],
    ) -> ValidationReport:
        """
        Detect duplicate relationships.
        """

        report = ValidationReport()

        seen: Set[tuple] = set()

        for relationship in relationships:

            key = (

                self._normalize_name(

                    relationship.source,

                ),

                relationship.relation_type,

                self._normalize_name(

                    relationship.target,

                ),

            )

            if key in seen:

                report.add_warning(

                    f"Duplicate relationship: "

                    f"{relationship.source} "

                    f"-> "

                    f"{relationship.target}"

                )

            else:

                seen.add(key)

        return report

    # =========================================================================
    # Self-loop Validation
    # =========================================================================

    def validate_self_loops(
        self,
        relationships: List[OKFRelationship],
    ) -> ValidationReport:
        """
        Detect self-loop relationships.
        """

        report = ValidationReport()

        for relationship in relationships:

            if (

                self._normalize_name(

                    relationship.source,

                )

                ==

                self._normalize_name(

                    relationship.target,

                )

            ):

                report.add_warning(

                    f"Self-loop detected: "

                    f"{relationship.source}"

                )

        return report

    # =========================================================================
    # Relationship Metadata Validation
    # =========================================================================

    def validate_relationship_metadata(
        self,
        relationships: List[OKFRelationship],
    ) -> ValidationReport:
        """
        Validate relationship metadata.
        """

        report = ValidationReport()

        for relationship in relationships:

            if hasattr(

                relationship,

                "metadata",

            ):

                if relationship.metadata is None:

                    report.add_info(

                        f"No metadata for relationship "

                        f"{relationship.source} "

                        f"-> "

                        f"{relationship.target}"

                    )

        return report

    # =========================================================================
    # Reference Validation
    # =========================================================================

    def validate_references(
        self,
        references: List[Reference],
    ) -> ValidationReport:
        """
        Validate document references.
        """

        report = ValidationReport()

        logger.info(
            "Validating references..."
        )

        if not references:

            report.add_warning(
                "Document contains no references."
            )

            return report

        report.update_statistics(
            "references",
            len(references),
        )

        return report

    # =========================================================================
    # Reference Title Validation
    # =========================================================================

    def validate_reference_titles(
        self,
        references: List[Reference],
    ) -> ValidationReport:
        """
        Validate reference titles.
        """

        report = ValidationReport()

        for reference in references:

            if self._is_empty(reference.title):

                report.add_warning(
                    "Reference without title."
                )

        return report

    # =========================================================================
    # Duplicate Reference Validation
    # =========================================================================

    def validate_duplicate_references(
        self,
        references: List[Reference],
    ) -> ValidationReport:
        """
        Detect duplicate references.
        """

        report = ValidationReport()

        seen: Set[str] = set()

        for reference in references:

            key = self._normalize_name(

                reference.title or ""

            )

            if not key:

                continue

            if key in seen:

                report.add_warning(

                    f"Duplicate reference: {reference.title}"

                )

            else:

                seen.add(key)

        return report

    # =========================================================================
    # DOI Validation
    # =========================================================================

    def validate_reference_doi(
        self,
        references: List[Reference],
    ) -> ValidationReport:
        """
        Validate DOI information.
        """

        report = ValidationReport()

        for reference in references:

            if hasattr(reference, "doi"):

                if self._is_empty(reference.doi):

                    report.add_info(

                        f"DOI missing for "

                        f"'{reference.title}'."

                    )

        return report

    # =========================================================================
    # Author Validation
    # =========================================================================

    def validate_reference_authors(
        self,
        references: List[Reference],
    ) -> ValidationReport:
        """
        Validate author information.
        """

        report = ValidationReport()

        for reference in references:

            if hasattr(reference, "authors"):

                authors = reference.authors

                if not authors:

                    report.add_info(

                        f"No authors for "

                        f"'{reference.title}'."

                    )

        return report

    # =========================================================================
    # Publication Year Validation
    # =========================================================================

    def validate_reference_year(
        self,
        references: List[Reference],
    ) -> ValidationReport:
        """
        Validate publication year.
        """

        report = ValidationReport()

        for reference in references:

            if hasattr(reference, "year"):

                if reference.year is None:

                    report.add_info(

                        f"No publication year for "

                        f"'{reference.title}'."

                    )

        return report

    # =========================================================================
    # URL Validation
    # =========================================================================

    def validate_reference_urls(
        self,
        references: List[Reference],
    ) -> ValidationReport:
        """
        Validate URL information.
        """

        report = ValidationReport()

        for reference in references:

            if hasattr(reference, "url"):

                if self._is_empty(reference.url):

                    report.add_info(

                        f"No URL for "

                        f"'{reference.title}'."

                    )

        return report

    # =========================================================================
    # Image Validation
    # =========================================================================

    def validate_images(
        self,
        images: List[ImageReference],
    ) -> ValidationReport:
        """
        Validate extracted images.
        """

        report = ValidationReport()

        logger.info(
            "Validating images..."
        )

        if not images:

            report.add_info(
                "Document contains no images."
            )

            return report

        report.update_statistics(
            "images",
            len(images),
        )

        return report

    # =========================================================================
    # Image ID Validation
    # =========================================================================

    def validate_image_ids(
        self,
        images: List[ImageReference],
    ) -> ValidationReport:
        """
        Validate image identifiers.
        """

        report = ValidationReport()

        seen: Set[str] = set()

        for image in images:

            if self._is_empty(image.id):

                report.add_error(
                    "Image ID is missing."
                )

                continue

            normalized = self._normalize_name(
                image.id
            )

            if normalized in seen:

                report.add_warning(
                    f"Duplicate image ID: {image.id}"
                )

            else:

                seen.add(normalized)

        return report

    # =========================================================================
    # Caption Validation
    # =========================================================================

    def validate_image_captions(
        self,
        images: List[ImageReference],
    ) -> ValidationReport:
        """
        Validate image captions.
        """

        report = ValidationReport()

        for image in images:

            if self._is_empty(image.caption):

                report.add_info(
                    f"No caption for image '{image.id}'."
                )

        return report

    # =========================================================================
    # Image Path Validation
    # =========================================================================

    def validate_image_paths(
        self,
        images: List[ImageReference],
    ) -> ValidationReport:
        """
        Validate image file paths.
        """

        report = ValidationReport()

        for image in images:

            if hasattr(image, "path"):

                if self._is_empty(image.path):

                    report.add_warning(
                        f"Missing file path for image '{image.id}'."
                    )

        return report

    # =========================================================================
    # Image Format Validation
    # =========================================================================

    def validate_image_formats(
        self,
        images: List[ImageReference],
    ) -> ValidationReport:
        """
        Validate image formats.
        """

        report = ValidationReport()

        valid_formats = {

            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
            ".tif",
            ".tiff",
            ".webp",

        }

        for image in images:

            if hasattr(image, "path"):

                if image.path:

                    suffix = image.path.lower()

                    if not any(

                        suffix.endswith(ext)

                        for ext in valid_formats

                    ):

                        report.add_warning(

                            f"Unsupported image format: {image.path}"

                        )

        return report

    # =========================================================================
    # Image Section Validation
    # =========================================================================

    def validate_image_sections(
        self,
        images: List[ImageReference],
    ) -> ValidationReport:
        """
        Validate section association.
        """

        report = ValidationReport()

        for image in images:

            if hasattr(image, "section"):

                if self._is_empty(image.section):

                    report.add_info(

                        f"Image '{image.id}' "

                        f"is not associated with any section."

                    )

        return report

    # =========================================================================
    # Graph Validation
    # =========================================================================

    def validate_graph(
        self,
        document: OKFDocument,
    ) -> ValidationReport:
        """
        Validate graph-level consistency.
        """

        report = ValidationReport()

        logger.info(
            "Validating knowledge graph..."
        )

        report.merge(

            self.validate_graph_nodes(

                document,

            )

        )

        report.merge(

            self.validate_graph_edges(

                document,

            )

        )

        report.merge(

            self.validate_orphan_entities(

                document,

            )

        )

        report.merge(

            self.validate_duplicate_edges(

                document,

            )

        )

        report.merge(

            self.validate_domain_rules(

                document,

            )

        )

        report.update_statistics(

            "graph_validated",

            True,

        )

        return report

    # =========================================================================
    # Graph Node Validation
    # =========================================================================

    def validate_graph_nodes(
        self,
        document: OKFDocument,
    ) -> ValidationReport:
        """
        Validate graph nodes.
        """

        report = ValidationReport()

        entity_names = {

            self._normalize_name(

                entity.name

            )

            for entity in document.entities

        }

        if len(entity_names) != len(document.entities):

            report.add_warning(

                "Graph contains duplicate entity nodes."

            )

        return report

    # =========================================================================
    # Graph Edge Validation
    # =========================================================================

    def validate_graph_edges(
        self,
        document: OKFDocument,
    ) -> ValidationReport:
        """
        Ensure every edge connects existing entities.
        """

        report = ValidationReport()

        entity_names = {

            self._normalize_name(

                entity.name

            )

            for entity in document.entities

        }

        for relationship in document.relationships:

            source = self._normalize_name(

                relationship.source

            )

            target = self._normalize_name(

                relationship.target

            )

            if source not in entity_names:

                report.add_error(

                    f"Unknown source entity: "

                    f"{relationship.source}"

                )

            if target not in entity_names:

                report.add_error(

                    f"Unknown target entity: "

                    f"{relationship.target}"

                )

        return report

    # =========================================================================
    # Orphan Entity Detection
    # =========================================================================

    def validate_orphan_entities(
        self,
        document: OKFDocument,
    ) -> ValidationReport:
        """
        Detect entities without relationships.
        """

        report = ValidationReport()

        connected = set()

        for relationship in document.relationships:

            connected.add(

                self._normalize_name(

                    relationship.source

                )

            )

            connected.add(

                self._normalize_name(

                    relationship.target

                )

            )

        for entity in document.entities:

            name = self._normalize_name(

                entity.name

            )

            if name not in connected:

                report.add_warning(

                    f"Orphan entity: {entity.name}"

                )

        return report

    # =========================================================================
    # Duplicate Edge Detection
    # =========================================================================

    def validate_duplicate_edges(
        self,
        document: OKFDocument,
    ) -> ValidationReport:
        """
        Detect duplicate graph edges.
        """

        report = ValidationReport()

        seen = set()

        for relationship in document.relationships:

            edge = (

                self._normalize_name(

                    relationship.source,

                ),

                relationship.relation_type,

                self._normalize_name(

                    relationship.target,

                ),

            )

            if edge in seen:

                report.add_warning(

                    f"Duplicate edge: "

                    f"{relationship.source} "

                    f"-> "

                    f"{relationship.target}"

                )

            else:

                seen.add(edge)

        return report

    # =========================================================================
    # Domain Rule Validation
    # =========================================================================

    def validate_domain_rules(
        self,
        document: OKFDocument,
    ) -> ValidationReport:
        """
        Validate domain-specific graph rules.
        """

        report = ValidationReport()

        entity_lookup = {

            self._normalize_name(

                entity.name

            ): entity

            for entity in document.entities

        }

        for relationship in document.relationships:

            source = entity_lookup.get(

                self._normalize_name(

                    relationship.source

                )

            )

            target = entity_lookup.get(

                self._normalize_name(

                    relationship.target

                )

            )

            if source is None or target is None:

                continue

            #
            # Example Rule:
            # HAS_SYMPTOM → target must be SYMPTOM
            #

            if (

                relationship.relation_type

                == RelationType.HAS_SYMPTOM

            ):

                if target.entity_type != EntityType.SYMPTOM:

                    report.add_warning(

                        f"{relationship.target} "

                        f"is not a symptom."

                    )

        return report

    # =========================================================================
    # Complete Validation Pipeline
    # =========================================================================

    def validate(
        self,
        document: OKFDocument,
    ) -> ValidationReport:
        """
        Validate a complete OKF document.

        Parameters
        ----------
        document : OKFDocument

        Returns
        -------
        ValidationReport
        """

        logger.info("=" * 80)
        logger.info("Starting OKF Validation Pipeline")
        logger.info("=" * 80)

        report = ValidationReport()

        if document is None:

            report.add_error(
                "Document is None."
            )

            return report

        #
        # Metadata
        #

        if document.metadata is not None:

            report.merge(

                self.validate_metadata(

                    document.metadata

                )

            )

            report.merge(

                self.validate_crop(

                    document.metadata

                )

            )

            report.merge(

                self.validate_fingerprint(

                    document.metadata

                )

            )

            report.merge(

                self.validate_statistics(

                    document.metadata

                )

            )

        else:

            report.add_error(

                "Document metadata is missing."

        )

        #
        # Sections
        #

        report.merge(

            self.validate_sections(

                document.sections

            )

        )

        report.merge(

            self.validate_section_titles(

                document.sections

            )

        )

        report.merge(

            self.validate_section_content(

                document.sections

            )

        )

        report.merge(

            self.validate_section_order(

                document.sections

            )

        )

        #
        # Entities
        #

        report.merge(

            self.validate_entities(

                document.entities

            )

        )

        report.merge(

            self.validate_entity_names(

                document.entities

            )

        )

        report.merge(

            self.validate_entity_types(

                document.entities

            )

        )

        report.merge(

            self.validate_entity_confidence(

                document.entities

            )

        )

        report.merge(

            self.validate_entity_descriptions(

                document.entities

            )

        )

        report.merge(

            self.validate_entity_metadata(

                document.entities

            )

        )

        #
        # Relationships
        #

        report.merge(

            self.validate_relationships(

                document.relationships

            )

        )

        report.merge(

            self.validate_relationship_nodes(

                document.relationships

            )

        )

        report.merge(

            self.validate_relationship_types(

                document.relationships

            )

        )

        report.merge(

            self.validate_relationship_confidence(

                document.relationships

            )

        )

        report.merge(

            self.validate_duplicate_relationships(

                document.relationships

            )

        )

        report.merge(

            self.validate_self_loops(

                document.relationships

            )

        )

        report.merge(

            self.validate_relationship_metadata(

                document.relationships

            )

        )

        #
        # References
        #

        report.merge(

            self.validate_references(

                document.references

            )

        )

        report.merge(

            self.validate_reference_titles(

                document.references

            )

        )

        report.merge(

            self.validate_duplicate_references(

                document.references

            )

        )

        report.merge(

            self.validate_reference_doi(

                document.references

            )

        )

        report.merge(

            self.validate_reference_authors(

                document.references

            )

        )

        report.merge(

            self.validate_reference_year(

                document.references

            )

        )

        report.merge(

            self.validate_reference_urls(

                document.references

            )

        )

        #
        # Images
        #

        report.merge(

            self.validate_images(

                document.images

            )

        )

        report.merge(

            self.validate_image_ids(

                document.images

            )

        )

        report.merge(

            self.validate_image_captions(

                document.images

            )

        )

        report.merge(

            self.validate_image_paths(

                document.images

            )

        )

        report.merge(

            self.validate_image_formats(

                document.images

            )

        )

        report.merge(

            self.validate_image_sections(

                document.images

            )

        )

        #
        # Graph
        #

        report.merge(

            self.validate_graph(

                document

            )

        )

        #
        # Runtime statistics
        #

        self.documents_validated += 1

        self.total_errors += len(

            report.errors

        )

        self.total_warnings += len(

            report.warnings

        )

        logger.info(

            "Validation completed."

        )

        logger.info(

            "Valid: %s",

            report.valid,

        )

        logger.info(

            "Errors: %d",

            len(report.errors),

        )

        logger.info(

            "Warnings: %d",

            len(report.warnings),

        )

        return report

    # =========================================================================
    # Validation Summary
    # =========================================================================

    @staticmethod
    def validation_summary(
        report: ValidationReport,
    ) -> Dict[str, Any]:
        """
        Generate a validation summary.
        """

        return {

            "valid": report.valid,

            "errors": len(report.errors),

            "warnings": len(report.warnings),

            "info": len(report.info),

            "statistics": report.statistics,

        }

    # =========================================================================
    # Print Validation Summary
    # =========================================================================

    @staticmethod
    def print_summary(
        report: ValidationReport,
    ) -> None:
        """
        Print validation summary.
        """

        logger.info("=" * 60)

        logger.info("OKF Validation Summary")

        logger.info("=" * 60)

        logger.info(

            "Valid           : %s",

            report.valid,

        )

        logger.info(

            "Errors          : %d",

            len(report.errors),

        )

        logger.info(

            "Warnings        : %d",

            len(report.warnings),

        )

        logger.info(

            "Information     : %d",

            len(report.info),

        )

        logger.info("=" * 60)

        if report.errors:

            logger.info("Errors:")

            for error in report.errors:

                logger.info(

                    "  • %s",

                    error,

                )

        if report.warnings:

            logger.info("Warnings:")

            for warning in report.warnings:

                logger.info(

                    "  • %s",

                    warning,

                )

    # =========================================================================
    # Export Validation Summary
    # =========================================================================

    @staticmethod
    def export_summary(
        report: ValidationReport,
    ) -> Dict[str, Any]:
        """
        Export validation summary for API responses,
        dashboards, or evaluation scripts.
        """

        return {

            "valid": report.valid,

            "error_count": len(report.errors),

            "warning_count": len(report.warnings),

            "info_count": len(report.info),

            "errors": report.errors,

            "warnings": report.warnings,

            "info": report.info,

            "statistics": report.statistics,

        }

    # =========================================================================
    # Representation
    # =========================================================================

    def __repr__(
        self,
    ) -> str:
        """
        Official string representation.
        """

        return (

            f"{self.__class__.__name__}("

            f"strict_mode={self.strict_mode}, "

            f"documents_validated={self.documents_validated}, "

            f"errors={self.total_errors}, "

            f"warnings={self.total_warnings})"

        )

    def __str__(
        self,
    ) -> str:
        """
        Human-readable representation.
        """

        return (

            f"OKFValidator - "

            f"Validated: {self.documents_validated} document(s), "

            f"Errors: {self.total_errors}, "

            f"Warnings: {self.total_warnings}"

        )


# =============================================================================
# Public Exports
# =============================================================================

__all__ = [

    "ValidationReport",

    "OKFValidator",

]