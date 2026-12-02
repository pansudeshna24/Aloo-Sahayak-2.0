"""
===============================================================================
Metadata Builder
-------------------------------------------------------------------------------
Author  : Sudeshna Pan (Project)
Module  : backend.ai.knowledge.metadata_builder

Description
-----------
Automatically builds validated OKF metadata from extracted agricultural
documents. It infers title, crop, entity type, severity, keywords,
aliases, tags and references before creating an OKFMetadata object.

Used By
-------
    - extractor.py
    - okf_generator.py
    - validator.py
    - graph_builder.py

===============================================================================
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Set

from backend.ai.knowledge.okf_schema import (
    OKFMetadata,
    EntityType,
    CropType,
    SeverityLevel,
    SourceType,
    EvidenceLevel,
    Reference,
)

# =============================================================================
# Logger
# =============================================================================

logger = logging.getLogger(__name__)

# =============================================================================
# Constants
# =============================================================================

DEFAULT_LANGUAGE = "en"

DEFAULT_VERSION = "1.0.0"

MAX_KEYWORDS = 20

MAX_TAGS = 20

MAX_ALIASES = 20

MAX_SYNONYMS = 20

# =============================================================================
# Crop Keywords
# =============================================================================

CROP_KEYWORDS: Dict[CropType, Set[str]] = {

    CropType.POTATO: {
        "potato",
        "potatoes",
        "tuber",
        "tubers",
        "seed potato",
        "seed potatoes",
        "solanum tuberosum",
    },

}

# =============================================================================
# Entity Type Keywords
# =============================================================================

ENTITY_TYPE_KEYWORDS: Dict[EntityType, Set[str]] = {

    EntityType.DISEASE: {
        "disease",
        "blight",
        "rot",
        "scab",
        "wilt",
        "mosaic",
        "virus",
    },

    EntityType.PEST: {
        "pest",
        "insect",
        "beetle",
        "aphid",
        "mite",
        "thrips",
        "borer",
    },

    EntityType.PATHOGEN: {
        "fungus",
        "bacteria",
        "virus",
        "oomycete",
        "pathogen",
    },

    EntityType.FUNGICIDE: {
        "fungicide",
        "mancozeb",
        "metalaxyl",
        "chlorothalonil",
        "copper oxychloride",
    },

    EntityType.INSECTICIDE: {
        "imidacloprid",
        "chlorpyrifos",
        "thiamethoxam",
        "insecticide",
    },

    EntityType.FERTILIZER: {
        "fertilizer",
        "npk",
        "urea",
        "dap",
        "potash",
    },

    EntityType.WEATHER: {
        "humidity",
        "rainfall",
        "temperature",
        "weather",
    },

}

# =============================================================================
# Severity Rules
# =============================================================================

SEVERITY_RULES = {

    SeverityLevel.VERY_HIGH: {
        "devastating",
        "epidemic",
        "severe outbreak",
    },

    SeverityLevel.HIGH: {
        "high severity",
        "severe",
        "rapid spread",
    },

    SeverityLevel.MODERATE: {
        "moderate",
        "medium",
    },

    SeverityLevel.LOW: {
        "minor",
        "low",
        "slight",
    },

}

# =============================================================================
# Source Rules
# =============================================================================

SOURCE_RULES = {

    SourceType.ICAR: {
        "icar",
        "central potato research institute",
    },

    SourceType.GOVERNMENT: {
        "government",
        "ministry",
        "department",
    },

    SourceType.UNIVERSITY: {
        "university",
        "college",
    },

    SourceType.RESEARCH_PAPER: {
        "abstract",
        "introduction",
        "doi",
        "journal",
    },

}

# =============================================================================
# Metadata Builder
# =============================================================================


class MetadataBuilder:
    """
    Builds OKF metadata from extracted document text.
    """

    def __init__(
        self,
        language: str = DEFAULT_LANGUAGE,
        evidence_level: EvidenceLevel = EvidenceLevel.MEDIUM,
    ) -> None:

        self.language = language

        self.evidence_level = evidence_level

        logger.info(
            "MetadataBuilder initialized "
            "(language=%s, evidence=%s)",
            language,
            evidence_level,
        )

    # ==========================================================================
    # Title Inference
    # ==========================================================================

    def infer_title(
        self,
        text: str,
        file_path: Optional[str] = None,
    ) -> str:
        """
        Infer document title.

        Priority
        --------
        1. First non-empty line
        2. File name
        3. Untitled Document
        """

        lines = [

            line.strip()

            for line in text.splitlines()

            if line.strip()

        ]

        if lines:

            title = lines[0]

            title = re.sub(r"\s+", " ", title)

            if len(title) > 150:
                title = title[:150].strip()

            return title

        if file_path:

            return Path(file_path).stem.replace("_", " ")

        return "Untitled Document"

    # ==========================================================================
    # Crop Inference
    # ==========================================================================

    def infer_crop(
        self,
        text: str,
    ) -> CropType:
        """
        Infer crop type.

        This project is designed exclusively for potato disease
        and pest knowledge. Therefore, all processed documents
        are assumed to belong to Potato.
        """

        return CropType.POTATO

    # ==========================================================================
    # Entity Type Inference
    # ==========================================================================

    def infer_entity_type(
        self,
        text: str,
    ) -> EntityType:

        text = text.lower()

        best_type = EntityType.OTHER

        best_score = 0

        for entity_type, keywords in ENTITY_TYPE_KEYWORDS.items():

            score = sum(

                keyword in text

                for keyword in keywords

            )

            if score > best_score:

                best_score = score

                best_type = entity_type

        return best_type

    # ==========================================================================
    # Severity Inference
    # ==========================================================================

    def infer_severity(
        self,
        text: str,
    ) -> SeverityLevel:

        text = text.lower()

        best = SeverityLevel.UNKNOWN

        best_score = 0

        for severity, keywords in SEVERITY_RULES.items():

            score = sum(

                keyword in text

                for keyword in keywords

            )

            if score > best_score:

                best = severity

                best_score = score

        return best

    # ==========================================================================
    # Source Type
    # ==========================================================================

    def infer_source_type(
        self,
        text: str,
    ) -> SourceType:

        text = text.lower()

        best = SourceType.OTHER

        best_score = 0

        for source, keywords in SOURCE_RULES.items():

            score = sum(

                keyword in text

                for keyword in keywords

            )

            if score > best_score:

                best = source

                best_score = score

        return best

    # ==========================================================================
    # Language
    # ==========================================================================

    def infer_language(
        self,
        text: str,
    ) -> str:
        """
        Placeholder language detector.

        Future:
            langdetect
            fastText
            BGE-M3 multilingual detection
        """

        return self.language

    # ==========================================================================
    # Keyword Extraction
    # ==========================================================================

    def extract_keywords(
        self,
        text: str,
    ) -> List[str]:
        """
        Extract important keywords from the document.

        Returns
        -------
        List[str]
            Sorted unique keywords.
        """

        text = text.lower()

        keywords: Set[str] = set()

        dictionaries = [
            CROP_KEYWORDS,
            ENTITY_TYPE_KEYWORDS,
            SEVERITY_RULES,
            SOURCE_RULES,
        ]

        for dictionary in dictionaries:

            for values in dictionary.values():

                for keyword in values:

                    if keyword in text:

                        keywords.add(keyword)

        return sorted(keywords)[:MAX_KEYWORDS]

    # ==========================================================================
    # Tag Generation
    # ==========================================================================

    def extract_tags(
        self,
        metadata: OKFMetadata,
        keywords: List[str],
    ) -> List[str]:
        """
        Generate searchable tags from metadata.
        """

        tags: Set[str] = set()

        tags.add(metadata.crop.value)

        tags.add(metadata.entity_type.value)

        if metadata.severity != SeverityLevel.UNKNOWN:

            tags.add(metadata.severity.value)

        tags.update(keywords)

        return sorted(tags)[:MAX_TAGS]

    # ==========================================================================
    # Alias Extraction
    # ==========================================================================

    def extract_aliases(
        self,
        title: str,
    ) -> List[str]:
        """
        Generate aliases for the title.
        """

        aliases: Set[str] = set()

        aliases.add(title)

        aliases.add(title.lower())

        aliases.add(title.upper())

        aliases.add(title.title())

        cleaned = re.sub(r"[^a-zA-Z0-9 ]", "", title)

        aliases.add(cleaned)

        return sorted(aliases)[:MAX_ALIASES]

    # ==========================================================================
    # Synonym Extraction
    # ==========================================================================

    def extract_synonyms(
        self,
        text: str,
    ) -> List[str]:
        """
        Extract known domain synonyms.

        Placeholder implementation.

        Future:
            • Knowledge Graph lookup
            • WordNet
            • UMLS / Agriculture Ontology
        """

        synonyms: Set[str] = set()

        text = text.lower()

        synonym_dictionary = {

            "late blight": [
                "phytophthora infestans",
                "potato blight",
            ],

            "early blight": [
                "alternaria solani",
            ],

            "black scurf": [
                "rhizoctonia",
                "rhizoctonia solani",
            ],

            "brown rot": [
                "ralstonia solanacearum",
            ],

            "soft rot": [
                "pectobacterium",
            ],

        }

        for disease, values in synonym_dictionary.items():

            if disease in text:

                synonyms.update(values)

        return sorted(synonyms)[:MAX_SYNONYMS]

    # ==========================================================================
    # Reference Extraction
    # ==========================================================================

    def extract_references(
        self,
        text: str,
    ) -> List[Reference]:
        
        references: List[Reference] = []

        doi_pattern = r"10\.\d{4,9}/[-._;()/:A-Z0-9]+"

        url_pattern = r"https?://[^\s]+"

        dois = re.findall(
            doi_pattern,
            text,
            flags=re.IGNORECASE,
        )

        urls = re.findall(
            url_pattern,
            text,
        )

        for doi in dois:
            references.append(
                Reference(
                    title="",
                    authors=[],
                    year=None,
                    source="Research Paper",
                    doi=doi,
                    url=None,
                )
            )

        for url in urls:
            references.append(
                Reference(
                    title="",
                    authors=[],
                    year=None,
                    source="Website",
                    doi=None,
                    url=url,
                )
            )

        return references
    # ==========================================================================
    # Build Metadata
    # ==========================================================================

    def build_metadata(
        self,
        text: str,
        file_path: Optional[str] = None,
    ) -> OKFMetadata:
        """
        Build a complete OKFMetadata object from extracted text.

        Parameters
        ----------
        text : str
            Extracted document text.
        file_path : Optional[str]
            Source file path.

        Returns
        -------
        OKFMetadata
        """

        title = self.infer_title(text, file_path)

        crop = self.infer_crop(text)

        entity_type = self.infer_entity_type(text)

        severity = self.infer_severity(text)

        source_type = self.infer_source_type(text)

        language = self.infer_language(text)

        keywords = self.extract_keywords(text)

        aliases = self.extract_aliases(title)

        synonyms = self.extract_synonyms(text)

        references = self.extract_references(text)

        metadata = OKFMetadata(
            title=title,
            type=entity_type,
            crop=crop,
            severity=severity,
            source_type=source_type,
            evidence_level=self.evidence_level,
            language=language,
            version=DEFAULT_VERSION,
            keywords=keywords,
            aliases=aliases,
            synonyms=synonyms,
            references=references,
        )

        metadata.tags = self.extract_tags(
            metadata,
            keywords,
        )

        logger.info(
            "Metadata generated for '%s'",
            metadata.title,
        )

        return metadata

    # ==========================================================================
    # Update Existing Metadata
    # ==========================================================================

    def update_metadata(
        self,
        metadata: OKFMetadata,
        **updates,
    ) -> OKFMetadata:
        """
        Update selected metadata fields.

        Example
        -------
        update_metadata(
            metadata,
            severity=SeverityLevel.HIGH,
            category="Disease"
        )
        """

        for key, value in updates.items():

            if hasattr(metadata, key):

                setattr(metadata, key, value)

            else:

                logger.warning(
                    "Unknown metadata field '%s'",
                    key,
                )

        return metadata

    # ==========================================================================
    # Validation
    # ==========================================================================

    def validate_metadata(
        self,
        metadata: OKFMetadata,
    ) -> List[str]:
        """
        Validate metadata.

        Returns
        -------
        List[str]
            Validation errors.
        """

        errors: List[str] = []

        if not metadata.title.strip():
            errors.append("Title cannot be empty.")

        if metadata.entity_type == EntityType.OTHER:
            errors.append("Entity type could not be inferred.")

        if metadata.crop == CropType.OTHER:
            errors.append("Crop could not be inferred.")

        if not metadata.language:
            errors.append("Language is missing.")

        if metadata.version != DEFAULT_VERSION:
            logger.warning(
                "Metadata version differs from default."
            )

        return errors

    # ==========================================================================
    # Utility Methods
    # ==========================================================================

    @staticmethod
    def normalize_text(
        text: str,
    ) -> str:
        """
        Normalize text for keyword matching.
        """

        text = text.lower()

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    @staticmethod
    def unique_sorted(
        values: List[str],
    ) -> List[str]:
        """
        Return unique sorted values.
        """

        return sorted(set(values))

    @staticmethod
    def remove_empty(
        values: List[str],
    ) -> List[str]:
        """
        Remove empty strings.
        """

        return [

            value

            for value in values

            if value.strip()

        ]

    # ==========================================================================
    # Representation
    # ==========================================================================

    def __repr__(self) -> str:

        return (
            f"{self.__class__.__name__}"
            f"(language='{self.language}', "
            f"evidence_level='{self.evidence_level}')"
        )


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "MetadataBuilder",
]

