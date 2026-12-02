"""
===============================================================================
Open Knowledge Framework (OKF) Generator

Converts extracted knowledge into structured OKF documents.

Pipeline

PDF
 │
 ▼
KnowledgeExtractor
 │
 ▼
ExtractionResult
 │
 ▼
MetadataBuilder
 │
 ▼
OKFDocument
 │
 ▼
JSON / Markdown / Neo4j

===============================================================================
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.ai.knowledge.extractor import (
    ExtractionResult,
    KnowledgeExtractor,
)

from backend.ai.knowledge.metadata_builder import (
    MetadataBuilder,
)

from backend.ai.knowledge.okf_schema import (
    OKFDocument,
    OKFMetadata,
)

# =============================================================================
# Logger
# =============================================================================

logger = logging.getLogger(__name__)

# =============================================================================
# Generator Configuration
# =============================================================================

DEFAULT_DOCUMENT_VERSION = "1.0"

DEFAULT_OUTPUT_FORMAT = "json"

SUPPORTED_OUTPUT_FORMATS = {

    "json",

    "markdown",

}

DEFAULT_HASH_ALGORITHM = "sha256"

DEFAULT_ENCODING = "utf-8"

# =============================================================================
# Helper Constants
# =============================================================================

GENERATOR_NAME = "OKFGenerator"

GENERATOR_VERSION = "1.0.0"

TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

# =============================================================================
# OKF Generator
# =============================================================================

class OKFGenerator:
    """
    Generates structured Open Knowledge Framework (OKF) documents.

    Responsibilities
    ----------------
    1. Coordinate knowledge extraction.
    2. Build document metadata.
    3. Assemble an OKFDocument.
    4. Export knowledge into supported formats.
    """

    def __init__(
        self,
        extractor: Optional[KnowledgeExtractor] = None,
        metadata_builder: Optional[MetadataBuilder] = None,
    ) -> None:
        """
        Initialize the OKF generator.

        Parameters
        ----------
        extractor:
            Knowledge extraction engine.

        metadata_builder:
            Metadata generation engine.
        """

        logger.info("Initializing OKF Generator...")

        #
        # Dependency Injection
        #

        self.extractor = extractor or KnowledgeExtractor()

        self.metadata_builder = (
            metadata_builder
            or MetadataBuilder()
        )

        #
        # Configuration
        #

        self.generator_name = GENERATOR_NAME

        self.generator_version = GENERATOR_VERSION

        self.document_version = DEFAULT_DOCUMENT_VERSION

        self.default_output_format = DEFAULT_OUTPUT_FORMAT

        self.encoding = DEFAULT_ENCODING

        self.hash_algorithm = DEFAULT_HASH_ALGORITHM

        #
        # Runtime State
        #

        self.documents_generated = 0

        self.last_generated_at: Optional[datetime] = None

        logger.info(
            "%s v%s initialized successfully.",
            self.generator_name,
            self.generator_version,
        )

    # =========================================================================
    # Document ID Generation
    # =========================================================================

    def generate_document_id(
        self,
        text: str,
        file_path: Optional[str] = None,
    ) -> str:
        """
        Generate a deterministic document identifier.

        Parameters
        ----------
        text:
            Extracted document text.

        file_path:
            Original file path (optional).

        Returns
        -------
        str
            Unique document identifier.
        """

        logger.debug("Generating document ID...")

        hasher = hashlib.new(self.hash_algorithm)

        #
        # Include filename if available
        #

        if file_path:

            hasher.update(

                Path(file_path).name.encode(self.encoding)

            )

        #
        # Include document content
        #

        hasher.update(

            text.encode(self.encoding)

        )

        document_hash = hasher.hexdigest()[:16]

        document_id = f"okf_{document_hash}"

        logger.debug(

            "Generated document ID: %s",

            document_id,

        )

        return document_id

    # =========================================================================
    # Timestamp
    # =========================================================================

    @staticmethod
    def generate_timestamp() -> str:
        """
        Generate the current UTC timestamp.
        """

        return datetime.utcnow().strftime(
            TIMESTAMP_FORMAT
        )

    # =========================================================================
    # Document Fingerprint
    # =========================================================================

    def generate_document_fingerprint(
        self,
        text: str,
    ) -> Dict[str, Any]:
        """
        Generate document fingerprint information.

        Returns
        -------
        Dict[str, Any]
        """

        logger.debug(

            "Generating document fingerprint..."

        )

        sha256 = hashlib.sha256(

            text.encode(self.encoding)

        ).hexdigest()

        md5 = hashlib.md5(

            text.encode(self.encoding)

        ).hexdigest()

        return {

            "sha256": sha256,

            "md5": md5,

            "characters": len(text),

            "words": len(text.split()),

            "lines": len(text.splitlines()),

        }

    # =========================================================================
    # Metadata Generation
    # =========================================================================

    def build_metadata(
        self,
        text: str,
        file_path: Optional[str],
        extraction_result: ExtractionResult,
    ) -> OKFMetadata:
        """
        Build document metadata.

        Parameters
        ----------
        text : str
            Original document text.

        file_path : Optional[str]
            Source document path.

        extraction_result : ExtractionResult
            Result returned by KnowledgeExtractor.

        Returns
        -------
        OKFMetadata
        """

        logger.info("Building OKF metadata...")

        metadata = self.metadata_builder.build_metadata(
            text=text,
            file_path=file_path,
        )

        #
        # Extraction statistics
        #

        metadata.statistics = {

            "sections": len(extraction_result.sections),

            "entities": len(extraction_result.entities),

            "relationships": len(extraction_result.relationships),

            "references": len(extraction_result.references),

            "images": len(extraction_result.images),

        }

        logger.info(
            "Metadata successfully created."
        )

        return metadata

    # =========================================================================
    # Metadata Enrichment
    # =========================================================================

    def enrich_metadata(
        self,
        metadata: OKFMetadata,
        document_id: str,
        fingerprint: Dict[str, Any],
    ) -> OKFMetadata:
        """
        Enrich metadata with generator information.
        """

        metadata.document_id = document_id

        metadata.version = self.document_version

        metadata.generator = {

            "name": self.generator_name,

            "version": self.generator_version,

        }

        metadata.fingerprint = fingerprint

        metadata.generated_at = self.generate_timestamp()

        return metadata

    # =========================================================================
    # Metadata Validation
    # =========================================================================

    @staticmethod
    def validate_metadata(
        metadata: OKFMetadata,
    ) -> bool:
        """
        Validate metadata before document generation.
        """

        if metadata is None:

            return False

        if not metadata.title:

            logger.warning(
                "Metadata title missing."
            )

        if metadata.document_id is None:

            logger.warning(
                "Document ID missing."
            )

        return True

    # =========================================================================
    # Knowledge Extraction
    # =========================================================================

    def extract_knowledge(
        self,
        text: str,
        file_path: Optional[str] = None,
    ) -> ExtractionResult:
        """
        Execute the knowledge extraction pipeline.

        Parameters
        ----------
        text : str
            Document text.

        file_path : Optional[str]
            Original document path.

        Returns
        -------
        ExtractionResult
        """

        logger.info("Starting knowledge extraction...")

        result = self.extractor.extract(

            text=text,

            file_path=file_path,

        )

        logger.info(

            "Knowledge extraction completed."

        )

        return result

    # =========================================================================
    # Extraction Result Validation
    # =========================================================================

    @staticmethod
    def validate_extraction_result(
        result: ExtractionResult,
    ) -> bool:
        """
        Validate extraction result before document generation.
        """

        if result is None:

            logger.error(

                "ExtractionResult is None."

            )

            return False

        if not result.sections:

            logger.warning(

                "No sections extracted."

            )

        if not result.entities:

            logger.warning(

                "No entities extracted."

            )

        return True

    # =========================================================================
    # Extraction Summary
    # =========================================================================

    @staticmethod
    def extraction_summary(
        result: ExtractionResult,
    ) -> Dict[str, Any]:
        """
        Generate extraction summary.
        """

        return {

            "sections": len(result.sections),

            "entities": len(result.entities),

            "relationships": len(result.relationships),

            "references": len(result.references),

            "images": len(result.images),

            "confidence": result.confidence,

            "errors": len(result.errors),

            "warnings": len(result.warnings),

        }

    # =========================================================================
    # OKF Document Builder
    # =========================================================================

    def build_document(
        self,
        document_id: str,
        metadata: OKFMetadata,
        extraction_result: ExtractionResult,
    ) -> OKFDocument:
        """
        Build an OKFDocument from extracted knowledge.

        Parameters
        ----------
        document_id : str

        metadata : OKFMetadata

        extraction_result : ExtractionResult

        Returns
        -------
        OKFDocument
        """

        logger.info(

            "Building OKF document..."

        )

        document = OKFDocument(

            document_id=document_id,

            metadata=metadata,

            sections=extraction_result.sections,

            entities=extraction_result.entities,

            relationships=extraction_result.relationships,

            references=extraction_result.references,

            images=extraction_result.images,

        )

        logger.info(

            "OKF document created successfully."

        )

        return document

    # =========================================================================
    # Document Statistics
    # =========================================================================

    @staticmethod
    def document_statistics(
        document: OKFDocument,
    ) -> Dict[str, Any]:
        """
        Generate statistics for an OKF document.
        """

        return {

            "sections": len(document.sections),

            "entities": len(document.entities),

            "relationships": len(document.relationships),

            "references": len(document.references),

            "images": len(document.images),

        }

    # =========================================================================
    # Document Verification
    # =========================================================================

    @staticmethod
    def verify_document(
        document: OKFDocument,
    ) -> bool:
        """
        Perform a basic integrity check on an OKFDocument.
        """

        if document is None:

            logger.error(

                "Document is None."

            )

            return False

        if document.metadata is None:

            logger.error(

                "Document metadata missing."

            )

            return False

        if not document.sections:

            logger.warning(

                "Document contains no sections."

            )

        if not document.entities:

            logger.warning(

                "Document contains no entities."

            )

        return True

    # =========================================================================
    # Export to Dictionary
    # =========================================================================

    @staticmethod
    def to_dict(
        document: OKFDocument,
    ) -> Dict[str, Any]:
        """
        Convert an OKF document to a Python dictionary.

        Parameters
        ----------
        document : OKFDocument

        Returns
        -------
        Dict[str, Any]
        """

        logger.info(
            "Converting OKF document to dictionary..."
        )

        return document.to_dict()

    # =========================================================================
    # Export to JSON
    # =========================================================================

    @staticmethod
    def to_json(
        document: OKFDocument,
        indent: int = 4,
    ) -> str:
        """
        Convert an OKF document into JSON.
        """

        logger.info(
            "Converting OKF document to JSON..."
        )

        return json.dumps(

            document.to_dict(),

            indent=indent,

            ensure_ascii=False,

        )

    # =========================================================================
    # Save JSON
    # =========================================================================

    def save_json(
        self,
        document: OKFDocument,
        output_path: Path,
        indent: int = 4,
    ) -> Path:
        """
        Save an OKF document as JSON.

        Parameters
        ----------
        document : OKFDocument

        output_path : Path

        Returns
        -------
        Path
        """

        logger.info(

            "Saving JSON document..."

        )

        output_path.parent.mkdir(

            parents=True,

            exist_ok=True,

        )

        json_data = self.to_json(

            document,

            indent=indent,

        )

        output_path.write_text(

            json_data,

            encoding=self.encoding,

        )

        logger.info(

            "JSON saved to %s",

            output_path,

        )

        return output_path

    # =========================================================================
    # JSON Summary
    # =========================================================================

    @staticmethod
    def json_summary(
        document: OKFDocument,
    ) -> Dict[str, Any]:
        """
        Generate export summary.
        """

        return {

            "document_id": document.document_id,

            "entities": len(document.entities),

            "relationships": len(document.relationships),

            "references": len(document.references),

            "images": len(document.images),

        }

    # =========================================================================
    # Export to Markdown
    # =========================================================================

    @staticmethod
    def to_markdown(
        document: OKFDocument,
    ) -> str:
        """
        Convert an OKF document into Markdown.
        """

        logger.info(
            "Converting OKF document to Markdown..."
        )

        lines: List[str] = []

        # ---------------------------------------------------------------------
        # Title
        # ---------------------------------------------------------------------

        lines.append(
            f"# {document.metadata.title}"
        )

        lines.append("")

        # ---------------------------------------------------------------------
        # Metadata
        # ---------------------------------------------------------------------

        lines.append("## Metadata")
        lines.append("")

        lines.append(
            f"- **Document ID:** {document.document_id}"
        )

        lines.append(
            f"- **Crop:** {document.metadata.crop}"
        )

        lines.append(
            f"- **Version:** {document.metadata.version}"
        )

        lines.append(
            f"- **Generated:** {document.metadata.generated_at}"
        )

        lines.append("")

        # ---------------------------------------------------------------------
        # Sections
        # ---------------------------------------------------------------------

        lines.append("## Sections")
        lines.append("")

        for section in document.sections:

            lines.append(
                f"### {section.title}"
            )

            lines.append(section.content)

            lines.append("")

        # ---------------------------------------------------------------------
        # Entities
        # ---------------------------------------------------------------------

        lines.append("## Entities")
        lines.append("")

        for entity in document.entities:

            lines.append(
                f"- **{entity.name}** ({entity.entity_type.value})"
            )

        lines.append("")

        # ---------------------------------------------------------------------
        # Relationships
        # ---------------------------------------------------------------------

        lines.append("## Relationships")
        lines.append("")

        for relation in document.relationships:

            lines.append(

                f"- {relation.source} "
                f"--{relation.relation_type.value}--> "
                f"{relation.target}"

            )

        lines.append("")

        # ---------------------------------------------------------------------
        # References
        # ---------------------------------------------------------------------

        lines.append("## References")
        lines.append("")

        for reference in document.references:

            lines.append(
                f"- {reference.title}"
            )

        lines.append("")

        # ---------------------------------------------------------------------
        # Images
        # ---------------------------------------------------------------------

        lines.append("## Images")
        lines.append("")

        for image in document.images:

            lines.append(
                f"- {image.caption}"
            )

        lines.append("")

        return "\n".join(lines)

    # =========================================================================
    # Save Markdown
    # =========================================================================

    def save_markdown(
        self,
        document: OKFDocument,
        output_path: Path,
    ) -> Path:
        """
        Save an OKF document as Markdown.
        """

        logger.info(
            "Saving Markdown document..."
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        markdown = self.to_markdown(
            document
        )

        output_path.write_text(
            markdown,
            encoding=self.encoding,
        )

        logger.info(
            "Markdown saved to %s",
            output_path,
        )

        return output_path

    # =========================================================================
    # Markdown Preview
    # =========================================================================

    @staticmethod
    def markdown_preview(
        document: OKFDocument,
        max_sections: int = 3,
    ) -> str:
        """
        Generate a short Markdown preview.
        """

        preview = [

            f"# {document.metadata.title}",

            "",

            "## Sections",

        ]

        for section in document.sections[:max_sections]:

            preview.append(
                f"- {section.title}"
            )

        return "\n".join(preview)

    # =========================================================================
    # Main Generation Pipeline
    # =========================================================================

    def generate(
        self,
        text: str,
        file_path: Optional[str] = None,
    ) -> OKFDocument:
        """
        Generate an OKF document from raw document text.

        Parameters
        ----------
        text : str
            Raw extracted document text.

        file_path : Optional[str]
            Original PDF path.

        Returns
        -------
        OKFDocument
        """

        logger.info("=" * 80)
        logger.info("Starting OKF Generation Pipeline")
        logger.info("=" * 80)

        #
        # Document ID
        #

        document_id = self.generate_document_id(
            text=text,
            file_path=file_path,
        )

        #
        # Fingerprint
        #

        fingerprint = self.generate_document_fingerprint(
            text=text,
        )

        #
        # Knowledge Extraction
        #

        extraction_result = self.extract_knowledge(
            text=text,
            file_path=file_path,
        )

        if not self.validate_extraction_result(
            extraction_result,
        ):

            raise RuntimeError(
                "Knowledge extraction failed."
            )

        #
        # Metadata
        #

        metadata = self.build_metadata(
            text=text,
            file_path=file_path,
            extraction_result=extraction_result,
        )

        metadata = self.enrich_metadata(
            metadata=metadata,
            document_id=document_id,
            fingerprint=fingerprint,
        )

        if not self.validate_metadata(
            metadata,
        ):

            raise RuntimeError(
                "Metadata validation failed."
            )

        #
        # Build document
        #

        document = self.build_document(
            document_id=document_id,
            metadata=metadata,
            extraction_result=extraction_result,
        )

        if not self.verify_document(
            document,
        ):

            raise RuntimeError(
                "Document verification failed."
            )

        #
        # Runtime statistics
        #

        self.documents_generated += 1

        self.last_generated_at = datetime.utcnow()

        logger.info(
            "OKF document generated successfully."
        )

        return document

    # =========================================================================
    # Export
    # =========================================================================

    def export(
        self,
        document: OKFDocument,
        output_path: Path,
        output_format: str = DEFAULT_OUTPUT_FORMAT,
    ) -> Path:
        """
        Export an OKF document.

        Supported formats

        • JSON

        • Markdown
        """

        output_format = output_format.lower()

        if output_format not in SUPPORTED_OUTPUT_FORMATS:

            raise ValueError(

                f"Unsupported format: {output_format}"

            )

        if output_format == "json":

            return self.save_json(

                document,

                output_path,

            )

        return self.save_markdown(

            document,

            output_path,

        )

    # =========================================================================
    # Runtime Statistics
    # =========================================================================

    def runtime_statistics(
        self,
    ) -> Dict[str, Any]:
        """
        Return runtime information.
        """

        return {

            "generator": self.generator_name,

            "version": self.generator_version,

            "documents_generated": self.documents_generated,

            "last_generated_at": (

                self.last_generated_at.strftime(

                    TIMESTAMP_FORMAT

                )

                if self.last_generated_at

                else None

            ),

        }

    # =========================================================================
    # Representation
    # =========================================================================

    def __repr__(
        self,
    ) -> str:

        return (

            f"{self.__class__.__name__}"

            f"(version='{self.generator_version}', "

            f"documents_generated={self.documents_generated})"

        )

__all__ = [

    "OKFGenerator",

]