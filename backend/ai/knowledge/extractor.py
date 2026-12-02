"""
===============================================================================
Knowledge Extractor
-------------------------------------------------------------------------------
Author  : Sudeshna Pan (Project)
Module  : backend.ai.knowledge.extractor

Description
-----------
Extracts structured agricultural knowledge from raw document text and converts
it into intermediate objects that can later be transformed into an OKFDocument.

Responsibilities
----------------
• Section extraction
• Entity extraction
• Relationship extraction
• Reference extraction
• Image extraction
• Confidence estimation
• Validation helpers

Used By
-------
    - okf_generator.py
    - validator.py
    - linker.py
    - graph_builder.py

Future Improvements
-------------------
    • spaCy Named Entity Recognition
    • LLM-assisted extraction
    • Ontology lookup
    • Multilingual extraction
    • Confidence calibration
===============================================================================
"""

from __future__ import annotations

import logging
import re

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from typing import (
    Dict,
    List,
    Optional,
    Set,
    Tuple,
)

from backend.ai.knowledge.okf_schema import (
    OKFEntity,
    OKFRelationship,
    OKFSection,
    Reference,
    ImageReference,
    EntityType,
    RelationType,
)

# =============================================================================
# Logger
# =============================================================================

logger = logging.getLogger(__name__)

# =============================================================================
# Constants
# =============================================================================

DEFAULT_CONFIDENCE = 0.80

MIN_ENTITY_LENGTH = 2

MAX_ENTITY_LENGTH = 120

MAX_RELATIONSHIPS = 1000

MAX_SECTIONS = 100

MAX_REFERENCES = 500

MAX_IMAGES = 500

SUPPORTED_SECTION_HEADERS = {

    "abstract",

    "introduction",

    "symptoms",

    "cause",

    "causes",

    "pathogen",

    "disease cycle",

    "life cycle",

    "epidemiology",

    "management",

    "control",

    "prevention",

    "diagnosis",

    "identification",

    "chemical control",

    "biological control",

    "cultural control",

    "weather",

    "storage",

    "harvesting",

    "references",

    "bibliography",

    "acknowledgement",

}

# =============================================================================
# Regular Expression Patterns
# =============================================================================

DOI_PATTERN = re.compile(
    r"10\.\d{4,9}/[-._;()/:A-Z0-9]+",
    flags=re.IGNORECASE,
)

URL_PATTERN = re.compile(
    r"https?://[^\s]+",
    flags=re.IGNORECASE,
)

EMAIL_PATTERN = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
)

FIGURE_PATTERN = re.compile(
    r"(Figure|Fig\.?)\s+\d+",
    flags=re.IGNORECASE,
)

TABLE_PATTERN = re.compile(
    r"Table\s+\d+",
    flags=re.IGNORECASE,
)

IMAGE_PATTERN = re.compile(
    r".*\.(png|jpg|jpeg|bmp|tiff)$",
    flags=re.IGNORECASE,
)

YEAR_PATTERN = re.compile(
    r"\b(19|20)\d{2}\b",
)

# =============================================================================
# Extraction Result
# =============================================================================

@dataclass
class ExtractionResult:

    sections: List[OKFSection] = field(default_factory=list)

    entities: List[OKFEntity] = field(default_factory=list)

    relationships: List[OKFRelationship] = field(default_factory=list)

    references: List[Reference] = field(default_factory=list)

    images: List[ImageReference] = field(default_factory=list)

    confidence: float = DEFAULT_CONFIDENCE

    errors: List[str] = field(default_factory=list)

    warnings: List[str] = field(default_factory=list)

    metadata: Dict[str, Any] = field(default_factory=dict)

    def entity_count(self) -> int:
        """Return number of extracted entities."""
        return len(self.entities)

    def relationship_count(self) -> int:
        """Return number of extracted relationships."""
        return len(self.relationships)

    def section_count(self) -> int:
        """Return number of extracted sections."""
        return len(self.sections)

    def reference_count(self) -> int:
        """Return number of extracted references."""
        return len(self.references)

    def image_count(self) -> int:
        """Return number of extracted images."""
        return len(self.images)

    def is_empty(self) -> bool:
        """True if nothing meaningful was extracted."""

        return (
            not self.sections
            and not self.entities
            and not self.relationships
        )
# =============================================================================
# Knowledge Extractor
# =============================================================================

class KnowledgeExtractor:
    """
    Base knowledge extractor.

    This class provides the common utilities required for extracting
    structured knowledge from agricultural documents.

    Responsibilities
    ----------------
    • Normalize extracted text
    • Remove duplicates
    • Calculate confidence
    • Validate extracted objects
    • Provide common extraction API

    Concrete extraction logic is implemented in the following methods
    during subsequent development stages.
    """

    def __init__(
        self,
        language: str = "en",
        confidence_threshold: float = DEFAULT_CONFIDENCE,
    ) -> None:

        self.language = language

        self.confidence_threshold = confidence_threshold

        logger.info(
            "KnowledgeExtractor initialized "
            "(language=%s, confidence=%.2f)",
            language,
            confidence_threshold,
        )

    # =========================================================================
    # Text Utilities
    # =========================================================================

    @staticmethod
    def normalize_text(
        text: str,
    ) -> str:
        """
        Normalize extracted text.

        Operations
        ----------
        • Lowercase
        • Remove duplicate spaces
        • Strip leading/trailing whitespace
        """

        text = text.lower()

        text = re.sub(
            r"\s+",
            " ",
            text,
        )

        return text.strip()

    @staticmethod
    def clean_text(
        text: str,
    ) -> str:
        """
        Clean extracted text while preserving capitalization.
        """

        text = re.sub(
            r"\s+",
            " ",
            text,
        )

        return text.strip()

    @staticmethod
    def unique_strings(
        values: List[str],
    ) -> List[str]:
        """
        Remove duplicate strings while preserving order.
        """

        seen = set()

        output = []

        for value in values:

            if value not in seen:

                seen.add(value)

                output.append(value)

        return output

    # =========================================================================
    # Duplicate Removal
    # =========================================================================

    @staticmethod
    def deduplicate_entities(
        entities: List[OKFEntity],
    ) -> List[OKFEntity]:
        """
        Remove duplicate entities using entity name.
        """

        unique = {}

        for entity in entities:

            key = entity.name.lower().strip()

            if key not in unique:

                unique[key] = entity

        return list(unique.values())

    @staticmethod
    def deduplicate_relationships(
        relationships: List[OKFRelationship],
    ) -> List[OKFRelationship]:
        """
        Remove duplicate relationships.
        """

        unique = {}

        for relation in relationships:

            key = (
                relation.source,
                relation.target,
                relation.relation_type,
            )

            if key not in unique:

                unique[key] = relation

        return list(unique.values())

    # =========================================================================
    # Confidence
    # =========================================================================

    def calculate_confidence(
        self,
        entities: List[OKFEntity],
        relationships: List[OKFRelationship],
    ) -> float:
        """
        Estimate extraction confidence.

        Current implementation is heuristic-based.

        Future versions may use:
            • ML confidence
            • LLM confidence
            • Ensemble scoring
        """

        score = DEFAULT_CONFIDENCE

        if len(entities) > 30:

            score += 0.05

        if len(relationships) > 20:

            score += 0.05

        score = min(score, 1.0)

        return round(score, 3)

    # =========================================================================
    # Logging Helpers
    # =========================================================================

    @staticmethod
    def log_summary(
        result: ExtractionResult,
    ) -> None:
        """
        Log extraction statistics.
        """

        logger.info(
            (
                "Extraction Summary | "
                "Sections=%d | "
                "Entities=%d | "
                "Relationships=%d | "
                "References=%d | "
                "Images=%d | "
                "Confidence=%.2f"
            ),
            result.section_count(),
            result.entity_count(),
            result.relationship_count(),
            result.reference_count(),
            result.image_count(),
            result.confidence,
        )

    # =========================================================================
    # Validation
    # =========================================================================

    @staticmethod
    def validate_result(
        result: ExtractionResult,
    ) -> bool:
        """
        Basic validation of extracted content.
        """

        if result.confidence < 0:

            return False

        if result.confidence > 1:

            return False

        return True

    # =========================================================================
    # Complete Knowledge Extraction Pipeline
    # =========================================================================

    def extract(
        self,
        text: str,
        file_path: Optional[str] = None,
    ) -> ExtractionResult:
        """
        Complete extraction pipeline.

        Pipeline
        --------

        Raw Document
             │
             ▼
        Section Extraction
             │
             ▼
        Entity Extraction
             │
             ▼
        Relationship Extraction
             │
             ▼
        Reference Extraction
             │
             ▼
        Image Extraction
             │
             ▼
        Validation
             │
             ▼
        ExtractionResult
        """

        logger.info("=" * 80)
        logger.info("Starting Knowledge Extraction Pipeline")
        logger.info("=" * 80)

        result = ExtractionResult()

        try:

            # -------------------------------------------------------------
            # Sections
            # -------------------------------------------------------------

            sections = self.extract_sections(text)

            result.sections = sections

            logger.info(
                "Sections extracted: %d",
                len(sections),
            )

            # -------------------------------------------------------------
            # Entities
            # -------------------------------------------------------------

            entities = self.extract_entities(
                sections
            )

            result.entities = entities

            logger.info(
                "Entities extracted: %d",
                len(entities),
            )

            # -------------------------------------------------------------
            # Relationships
            # -------------------------------------------------------------

            relationships = self.extract_relationships(
                sections,
                entities,
            )

            result.relationships = relationships

            logger.info(
                "Relationships extracted: %d",
                len(relationships),
            )

            # -------------------------------------------------------------
            # References
            # -------------------------------------------------------------

            references = self.extract_references(
                text
            )

            result.references = references

            logger.info(
                "References extracted: %d",
                len(references),
            )

            # -------------------------------------------------------------
            # Images
            # -------------------------------------------------------------

            images = self.extract_all_images(
                text
            )

            result.images = images

            logger.info(
                "Images extracted: %d",
                len(images),
            )

            # -------------------------------------------------------------
            # Validation
            # -------------------------------------------------------------

            validation = self.validate_document(

                sections,

                entities,

                relationships,

                references,

                images,

            )

            # -------------------------------------------------------------
            # Store validation results separately
            # -------------------------------------------------------------

            result.errors.extend(

                validation.errors

            )

            result.warnings.extend(

                validation.warnings

            )

            # -------------------------------------------------------------
            # Metadata
            # -------------------------------------------------------------

            result.metadata = {

                "file_path": file_path or "",

                "valid": validation.valid,

                "section_count": len(sections),

                "entity_count": len(entities),

                "relationship_count": len(relationships),

                "reference_count": len(references),

                "image_count": len(images),

                "errors": len(validation.errors),

                "warnings": len(validation.warnings),

            }

            # -------------------------------------------------------------
            # Confidence
            # -------------------------------------------------------------

            result.confidence = min(

                self.calculate_confidence(

                    entities,

                    relationships,

                ),

                0.5 if not validation.valid else 1.0,

            )

            logger.info(

                "Extraction pipeline completed successfully."

            )

            return result

        except Exception as exc:

            logger.exception(

                "Knowledge extraction failed: %s",

                exc,

            )

            result.errors.append(

                str(exc)

            )

            result.confidence = 0.0

            return result

    
# =========================================================================
# Section Extraction Utilities
# =========================================================================

@staticmethod
def normalize_heading(
    heading: str,
) -> str:
    """
    Normalize a section heading.

    Example
    -------
    "Management :" -> "management"
    """

    heading = heading.strip()

    heading = heading.lower()

    heading = re.sub(
        r"[:\-]+$",
        "",
        heading,
    )

    heading = re.sub(
        r"\s+",
        " ",
        heading,
    )

    return heading.strip()

def is_section_header(
    self,
    line: str,
) -> bool:
    """
    Determine whether a line is a valid section heading.

    Examples
    --------
    Abstract

    Symptoms

    Disease Cycle

    Management

    References
    """

    line = self.clean_text(line)

    if not line:

        return False

    normalized = self.normalize_heading(line)

    if normalized in SUPPORTED_SECTION_HEADERS:

        return True

    #
    # Numbered headings
    #
    # 1 Introduction
    # 2.1 Symptoms
    #

    numbered = re.sub(
        r"^\d+(\.\d+)*\s*",
        "",
        normalized,
    )

    if numbered in SUPPORTED_SECTION_HEADERS:

        return True

    #
    # Ignore very long lines
    #

    if len(normalized.split()) > 6:

        return False

    return False

@staticmethod
def clean_section_content(
    text: str,
) -> str:
    """
    Clean section body.
    """

    text = text.replace("\r", "\n")

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    return text.strip()

@staticmethod
def heading_level(
    heading: str,
) -> int:
    """
    Estimate heading level.

    Examples
    --------
    1 Introduction -> 1

    2.3 Symptoms -> 2

    Abstract -> 1
    """

    match = re.match(
        r"^(\d+(?:\.\d+)*)",
        heading,
    )

    if match:

        return match.group(1).count(".") + 1

    return 1

# =========================================================================
# Section Splitting
# =========================================================================

def split_into_sections(
    self,
    text: str,
) -> List[Tuple[str, str]]:
    """
    Split a document into logical sections.

    Returns
    -------
    List[Tuple[str, str]]

    Each tuple contains:

        (section_heading, section_content)

    Example
    -------
    [
        ("Abstract", "..."),
        ("Symptoms", "..."),
        ("Management", "..."),
    ]
    """

    logger.info("Splitting document into sections...")

    if not text.strip():

        return []

    lines = text.splitlines()

    sections: List[Tuple[str, str]] = []

    current_heading = "Document"

    current_content: List[str] = []

    for raw_line in lines:

        line = raw_line.strip()

        #
        # Ignore empty lines
        #

        if not line:

            continue

        #
        # New heading found
        #

        if self.is_section_header(line):

            #
            # Save previous section
            #

            if current_content:

                content = self.clean_section_content(
                    "\n".join(current_content)
                )

                sections.append(
                    (
                        current_heading,
                        content,
                    )
                )

            #
            # Start new section
            #

            current_heading = line

            current_content = []

            continue

        #
        # Normal paragraph
        #

        current_content.append(line)

    #
    # Save final section
    #

    if current_content:

        content = self.clean_section_content(
            "\n".join(current_content)
        )

        sections.append(
            (
                current_heading,
                content,
            )
        )

    #
    # Safety check
    #

    if len(sections) > MAX_SECTIONS:

        logger.warning(
            "Section count exceeded limit (%d). "
            "Keeping first %d sections.",
            len(sections),
            MAX_SECTIONS,
        )

        sections = sections[:MAX_SECTIONS]

    logger.info(
        "%d sections identified.",
        len(sections),
    )

    return sections

# =========================================================================
# Section Cleaning
# =========================================================================

def merge_continuation_paragraphs(
    self,
    sections: List[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """
    Merge broken paragraphs inside each section.

    Many PDF parsers split every line into a new line.
    This function reconstructs readable paragraphs.
    """

    merged_sections: List[Tuple[str, str]] = []

    for heading, content in sections:

        lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip()
        ]

        if not lines:

            merged_sections.append((heading, ""))

            continue

        paragraph = []

        paragraphs = []

        for line in lines:

            #
            # Start new paragraph after sentence endings.
            #

            if paragraph:

                previous = paragraph[-1]

                if previous.endswith((".", "!", "?", ":")):

                    paragraphs.append(" ".join(paragraph))

                    paragraph = []

            paragraph.append(line)

        if paragraph:

            paragraphs.append(" ".join(paragraph))

        merged_sections.append(

            (
                heading,
                "\n\n".join(paragraphs),
            )

        )

    return merged_sections

# =========================================================================
# Remove Empty Sections
# =========================================================================

def remove_empty_sections(
    self,
    sections: List[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """
    Remove sections having no useful content.
    """

    cleaned = []

    for heading, content in sections:

        if not heading.strip():

            continue

        if not content.strip():

            continue

        cleaned.append((heading, content))

    return cleaned

# =========================================================================
# Normalize Section Names
# =========================================================================

def normalize_section_names(
    self,
    sections: List[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """
    Normalize section headings.

    Example
    -------

    2.1 Symptoms
        ↓

    Symptoms
    """

    normalized_sections = []

    for heading, content in sections:

        #
        # Remove numbering
        #

        heading = re.sub(

            r"^\d+(\.\d+)*\s*",

            "",

            heading,

        )

        #
        # Remove trailing colon
        #

        heading = heading.rstrip(":")

        heading = heading.strip()

        normalized_sections.append(

            (
                heading,
                content,
            )

        )

    return normalized_sections

# =========================================================================
# Pipeline
# =========================================================================

def prepare_sections(
    self,
    text: str,
) -> List[Tuple[str, str]]:
    """
    Complete section preparation pipeline.
    """

    sections = self.split_into_sections(text)

    sections = self.merge_continuation_paragraphs(sections)

    sections = self.remove_empty_sections(sections)

    sections = self.normalize_section_names(sections)

    logger.info(

        "Prepared %d clean document sections.",

        len(sections),

    )

    return sections

# =========================================================================
# OKF Section Extraction
# =========================================================================

def extract_sections(
    self,
    text: str,
) -> List[OKFSection]:
    """
    Extract document sections and convert them into OKFSection objects.

    Pipeline
    --------
    Raw Text
        ↓
    Split into sections
        ↓
    Clean & normalize
        ↓
    Create OKFSection objects
    """

    logger.info("Extracting document sections...")

    prepared_sections = self.prepare_sections(text)

    okf_sections: List[OKFSection] = []

    for index, (heading, content) in enumerate(prepared_sections, start=1):

        #
        # Skip invalid sections
        #

        if not heading.strip():

            continue

        if not content.strip():

            continue

        try:

            section = OKFSection(

                title=heading,

                content=content,

                order=index,

            )

            okf_sections.append(section)

        except Exception as exc:

            logger.warning(

                "Failed to create section '%s': %s",

                heading,

                exc,

            )

    logger.info(

        "%d OKF sections extracted.",

        len(okf_sections),

    )

    return okf_sections

# =========================================================================
# Section Statistics
# =========================================================================

@staticmethod
def section_statistics(
    sections: List[OKFSection],
) -> Dict[str, int]:
    """
    Compute statistics for extracted sections.
    """

    stats = {

        "total_sections": len(sections),

        "empty_sections": 0,

        "total_words": 0,

        "total_characters": 0,

    }

    for section in sections:

        content = section.content.strip()

        if not content:

            stats["empty_sections"] += 1

            continue

        stats["total_words"] += len(content.split())

        stats["total_characters"] += len(content)

    return stats

# =========================================================================
# Debug Helper
# =========================================================================

@staticmethod
def print_section_summary(
    sections: List[OKFSection],
) -> None:
    """
    Print a readable summary of extracted sections.
    """

    logger.info("========== Section Summary ==========")

    for section in sections:

        logger.info(

            "[%02d] %-25s (%d words)",

            section.order,

            section.title,

            len(section.content.split()),

        )

    logger.info("====================================")

    # =========================================================================
    # Entity Dictionaries
    # =========================================================================

    DISEASES: Dict[str, List[str]] = {

        "Late Blight": [
            "late blight",
            "phytophthora infestans",
            "potato blight",
        ],

        "Early Blight": [
            "early blight",
            "alternaria solani",
        ],

        "Black Scurf": [
            "black scurf",
            "rhizoctonia",
            "rhizoctonia solani",
        ],

        "Blackleg": [
            "blackleg",
            "pectobacterium atrosepticum",
        ],

        "Brown Rot": [
            "brown rot",
            "ralstonia solanacearum",
        ],

        "Common Scab": [
            "common scab",
            "streptomyces scabies",
        ],

        "Powdery Scab": [
            "powdery scab",
            "spongospora subterranea",
        ],

        "Pink Rot": [
            "pink rot",
            "phytophthora erythroseptica",
        ],

        "Dry Rot": [
            "dry rot",
            "fusarium",
            "fusarium spp",
        ],

        "Soft Rot": [
            "soft rot",
            "pectobacterium",
            "dickeya",
        ],

    }

    # =========================================================================
    # Potato Pests
    # =========================================================================

    PESTS: Dict[str, List[str]] = {

        "Potato Tuber Moth": [
            "potato tuber moth",
            "phthorimaea operculella",
        ],

        "Aphid": [
            "aphid",
            "aphids",
        ],

        "Cutworm": [
            "cutworm",
            "cutworms",
        ],

        "White Grub": [
            "white grub",
            "white grubs",
        ],

        "Leaf Miner": [
            "leaf miner",
            "leafminer",
        ],

    }

    # =========================================================================
    # Pathogens
    # =========================================================================

    PATHOGENS: Dict[str, List[str]] = {

        "Phytophthora infestans": [
            "phytophthora infestans",
        ],

        "Alternaria solani": [
            "alternaria solani",
        ],

        "Rhizoctonia solani": [
            "rhizoctonia solani",
        ],

        "Ralstonia solanacearum": [
            "ralstonia solanacearum",
        ],

        "Streptomyces scabies": [
            "streptomyces scabies",
        ],

        "Pectobacterium": [
            "pectobacterium",
        ],

        "Dickeya": [
            "dickeya",
        ],

    }

    # =========================================================================
    # Fungicides
    # =========================================================================

    FUNGICIDES = {

        "Mancozeb",

        "Metalaxyl",

        "Chlorothalonil",

        "Copper Oxychloride",

        "Cymoxanil",

        "Azoxystrobin",

    }

    # =========================================================================
    # Fertilizers
    # =========================================================================

    FERTILIZERS = {

        "Urea",

        "DAP",

        "NPK",

        "Potash",

        "Compost",

    }

    # =========================================================================
    # Weather Terms
    # =========================================================================

    WEATHER_TERMS = {

        "humidity",

        "temperature",

        "rainfall",

        "fog",

        "dew",

        "soil moisture",

    }

    # =========================================================================
    # Symptom Terms
    # =========================================================================

    SYMPTOMS = {

        "chlorosis",

        "necrosis",

        "wilting",

        "rotting",

        "lesions",

        "yellowing",

        "black spots",

        "brown spots",

        "vascular discoloration",

        "cracking",

        "stunting",

    }

    # =========================================================================
    # Entity Normalization
    # =========================================================================

    ENTITY_ALIASES = {

        "phytophthora infestans": "Late Blight",

        "alternaria solani": "Early Blight",

        "rhizoctonia": "Black Scurf",

        "rhizoctonia solani": "Black Scurf",

        "ralstonia solanacearum": "Brown Rot",

        "streptomyces scabies": "Common Scab",

    }

    # =========================================================================
    # Entity Utilities
    # =========================================================================

    @staticmethod
    def normalize_entity_name(
        entity: str,
    ) -> str:
        """
        Normalize extracted entity names.
        """

        key = entity.lower().strip()

        return KnowledgeExtractor.ENTITY_ALIASES.get(
            key,
            entity.strip(),
        )

    @staticmethod
    def contains_keyword(
        text: str,
        keywords: List[str],
    ) -> bool:
        """
        Check whether any keyword exists in text.
        """

        text = text.lower()

        return any(

            keyword.lower() in text

            for keyword in keywords

        )

    # =========================================================================
    # Disease Extraction
    # =========================================================================

    def extract_diseases(
        self,
        text: str,
    ) -> List[OKFEntity]:
        """
        Extract potato disease entities from text.

        Returns
        -------
        List[OKFEntity]
        """

        logger.info("Extracting disease entities...")

        entities: List[OKFEntity] = []

        text_lower = text.lower()

        for disease_name, keywords in self.DISEASES.items():

            matched_keyword = None

            #
            # Search every keyword
            #

            for keyword in keywords:

                pattern = rf"\b{re.escape(keyword.lower())}\b"

                if re.search(pattern, text_lower):

                    matched_keyword = keyword

                    break

            if matched_keyword is None:

                continue

            #
            # Confidence
            #

            confidence = 0.95

            #
            # Scientific name slightly increases confidence
            #

            if matched_keyword != disease_name.lower():

                confidence = 0.98

            #
            # Create entity
            #

            try:

                entity = OKFEntity(

                    name=disease_name,

                    entity_type=EntityType.DISEASE,

                    confidence=confidence,

                    aliases=keywords,

                    metadata={

                        "matched_keyword": matched_keyword,

                        "category": "disease",

                    }

                )

                entities.append(entity)

            except Exception as exc:

                logger.warning(

                    "Unable to create disease entity '%s': %s",

                    disease_name,

                    exc,

                )

        logger.info(

            "%d disease entities extracted.",

            len(entities),

        )

        return self.deduplicate_entities(entities)

    # =========================================================================
    # Pest Extraction
    # =========================================================================

    def extract_pests(
        self,
        text: str,
    ) -> List[OKFEntity]:
        """
        Extract potato pest entities from text.
        """

        logger.info("Extracting pest entities...")

        entities: List[OKFEntity] = []

        text_lower = text.lower()

        for pest_name, keywords in self.PESTS.items():

            matched_keyword = None

            for keyword in keywords:

                pattern = rf"\b{re.escape(keyword.lower())}\b"

                if re.search(pattern, text_lower):

                    matched_keyword = keyword

                    break

            if matched_keyword is None:

                continue

            confidence = 0.95

            if matched_keyword.lower() != pest_name.lower():

                confidence = 0.98

            try:

                entity = OKFEntity(

                    name=pest_name,

                    entity_type=EntityType.PEST,

                    confidence=confidence,

                    aliases=keywords,

                    metadata={

                        "matched_keyword": matched_keyword,

                        "category": "pest",

                    }

                )

                entities.append(entity)

            except Exception as exc:

                logger.warning(

                    "Unable to create pest entity '%s': %s",

                    pest_name,

                    exc,

                )

        logger.info(

            "%d pest entities extracted.",

            len(entities),

        )

        return self.deduplicate_entities(entities)

    # =========================================================================
    # Pathogen Extraction
    # =========================================================================

    def extract_pathogens(
        self,
        text: str,
    ) -> List[OKFEntity]:
        """
        Extract pathogen entities from text.

        Pathogens include fungi, bacteria, viruses,
        nematodes, etc.
        """

        logger.info("Extracting pathogen entities...")

        entities: List[OKFEntity] = []

        text_lower = text.lower()

        for pathogen_name, keywords in self.PATHOGENS.items():

            matched_keyword = None

            for keyword in keywords:

                pattern = rf"\b{re.escape(keyword.lower())}\b"

                if re.search(pattern, text_lower):

                    matched_keyword = keyword

                    break

            if matched_keyword is None:

                continue

            confidence = 0.98

            try:

                entity = OKFEntity(

                    name=pathogen_name,

                    entity_type=EntityType.PATHOGEN,

                    confidence=confidence,

                    aliases=keywords,

                    metadata={

                        "matched_keyword": matched_keyword,

                        "category": "pathogen",

                    }

                )

                entities.append(entity)

            except Exception as exc:

                logger.warning(

                    "Unable to create pathogen entity '%s': %s",

                    pathogen_name,

                    exc,

                )

        logger.info(

            "%d pathogen entities extracted.",

            len(entities),

        )

        return self.deduplicate_entities(entities)

    # =========================================================================
    # Fungicide Extraction
    # =========================================================================

    def extract_fungicides(
        self,
        text: str,
    ) -> List[OKFEntity]:
        """
        Extract fungicide entities from text.
        """

        logger.info("Extracting fungicide entities...")

        entities: List[OKFEntity] = []

        text_lower = text.lower()

        for fungicide in sorted(self.FUNGICIDES):

            pattern = rf"\b{re.escape(fungicide.lower())}\b"

            if not re.search(pattern, text_lower):

                continue

            try:

                entity = OKFEntity(

                    name=fungicide,

                    entity_type=EntityType.FUNGICIDE,

                    confidence=0.97,

                    aliases=[fungicide],

                    metadata={

                        "category": "fungicide",

                    }

                )

                entities.append(entity)

            except Exception as exc:

                logger.warning(

                    "Unable to create fungicide entity '%s': %s",

                    fungicide,

                    exc,

                )

        logger.info(

            "%d fungicide entities extracted.",

            len(entities),

        )

        return self.deduplicate_entities(entities)

    # =========================================================================
    # Fertilizer Extraction
    # =========================================================================

    def extract_fertilizers(
        self,
        text: str,
    ) -> List[OKFEntity]:
        """
        Extract fertilizer entities from text.
        """

        logger.info("Extracting fertilizer entities...")

        entities: List[OKFEntity] = []

        text_lower = text.lower()

        for fertilizer in sorted(self.FERTILIZERS):

            pattern = rf"\b{re.escape(fertilizer.lower())}\b"

            if not re.search(pattern, text_lower):

                continue

            try:

                entity = OKFEntity(

                    name=fertilizer,

                    entity_type=EntityType.FERTILIZER,

                    confidence=0.96,

                    aliases=[fertilizer],

                    metadata={

                        "category": "fertilizer",

                    }

                )

                entities.append(entity)

            except Exception as exc:

                logger.warning(

                    "Unable to create fertilizer entity '%s': %s",

                    fertilizer,

                    exc,

                )

        logger.info(

            "%d fertilizer entities extracted.",

            len(entities),

        )

        return self.deduplicate_entities(entities)

    # =========================================================================
    # Symptom Extraction
    # =========================================================================

    def extract_symptoms(
        self,
        text: str,
    ) -> List[OKFEntity]:
        """
        Extract symptom entities from text.
        """

        logger.info("Extracting symptom entities...")

        entities: List[OKFEntity] = []

        text_lower = text.lower()

        for symptom in sorted(self.SYMPTOMS):

            pattern = rf"\b{re.escape(symptom.lower())}\b"

            if not re.search(pattern, text_lower):

                continue

            try:

                entity = OKFEntity(

                    name=symptom.title(),

                    entity_type=EntityType.SYMPTOM,

                    confidence=0.94,

                    aliases=[symptom],

                    metadata={

                        "category": "symptom",

                    }

                )

                entities.append(entity)

            except Exception as exc:

                logger.warning(

                    "Unable to create symptom entity '%s': %s",

                    symptom,

                    exc,

                )

        logger.info(

            "%d symptom entities extracted.",

            len(entities),

        )

        return self.deduplicate_entities(entities)

    # =========================================================================
    # Weather Extraction
    # =========================================================================

    def extract_weather(
        self,
        text: str,
    ) -> List[OKFEntity]:
        """
        Extract weather and environmental condition entities.
        """

        logger.info("Extracting weather entities...")

        entities: List[OKFEntity] = []

        text_lower = text.lower()

        for weather in sorted(self.WEATHER_TERMS):

            pattern = rf"\b{re.escape(weather.lower())}\b"

            if not re.search(pattern, text_lower):

                continue

            try:

                entity = OKFEntity(

                    name=weather.title(),

                    entity_type=EntityType.WEATHER,

                    confidence=0.93,

                    aliases=[weather],

                    metadata={

                        "category": "weather",

                    }

                )

                entities.append(entity)

            except Exception as exc:

                logger.warning(

                    "Unable to create weather entity '%s': %s",

                    weather,

                    exc,

                )

        logger.info(

            "%d weather entities extracted.",

            len(entities),

        )

        return self.deduplicate_entities(entities)

    # =========================================================================
    # Master Entity Extraction
    # =========================================================================

    def extract_entities(
        self,
        sections: List[OKFSection],
    ) -> List[OKFEntity]:
        """
        Extract all supported entity types from document sections.

        Parameters
        ----------
        sections : List[OKFSection]

        Returns
        -------
        List[OKFEntity]
        """

        logger.info("Starting entity extraction...")

        all_entities: List[OKFEntity] = []

        extractors = [

            self.extract_diseases,

            self.extract_pests,

            self.extract_pathogens,

            self.extract_fungicides,

            self.extract_fertilizers,

            self.extract_symptoms,

            self.extract_weather,

        ]

        #
        # Process section-by-section
        #

        for section in sections:

            logger.debug(
                "Processing section: %s",
                section.title,
            )

            for extractor in extractors:

                try:

                    entities = extractor(section.content)

                    #
                    # Record source section
                    #

                    for entity in entities:

                        if entity.metadata is None:

                            entity.metadata = {}

                        entity.metadata["section"] = section.title

                        entity.metadata["section_order"] = section.order

                    all_entities.extend(entities)

                except Exception as exc:

                    logger.exception(

                        "Entity extractor %s failed: %s",

                        extractor.__name__,

                        exc,

                    )

        #
        # Remove duplicates
        #

        all_entities = self.deduplicate_entities(all_entities)

        #
        # Sort for reproducibility
        #

        all_entities.sort(

            key=lambda entity: (

                entity.entity_type.value,

                entity.name.lower(),

            )

        )

        logger.info(

            "Extracted %d unique entities.",

            len(all_entities),

        )

        return all_entities

    # =========================================================================
    # Entity Statistics
    # =========================================================================

    @staticmethod
    def entity_statistics(
        entities: List[OKFEntity],
    ) -> Dict[str, int]:
        """
        Compute entity statistics.
        """

        stats: Dict[str, int] = {}

        for entity in entities:

            key = entity.entity_type.value

            stats[key] = stats.get(key, 0) + 1

        stats["total"] = len(entities)

        return stats

    # =========================================================================
    # Relationship Rules
    # =========================================================================

    RELATIONSHIP_PATTERNS = {

        RelationType.CAUSED_BY: [

            r"caused by",

            r"causal organism",

            r"pathogen",

            r"infected by",

        ],

        RelationType.TREATED_BY: [

            r"treated with",

            r"controlled by",

            r"managed using",

            r"spray",

            r"apply",

            r"application of",

        ],

        RelationType.HAS_SYMPTOM: [

            r"symptom",

            r"symptoms include",

            r"characterized by",

            r"shows",

            r"appears as",

            r"develops",

        ],

        RelationType.FAVORED_BY: [

            r"favored by",

            r"promoted by",

            r"under high",

            r"encouraged by",

            r"associated with",

        ],

    }

    # =========================================================================
    # Relationship Confidence
    # =========================================================================

    RELATIONSHIP_CONFIDENCE = {

        RelationType.CAUSED_BY: 0.98,

        RelationType.TREATED_BY: 0.96,

        RelationType.HAS_SYMPTOM: 0.95,

        RelationType.FAVORED_BY: 0.93,

    }

    # =========================================================================
    # Relationship Helper
    # =========================================================================

    def create_relationship(
        self,
        source: OKFEntity,
        target: OKFEntity,
        relation_type: RelationType,
        evidence: str,
    ) -> Optional[OKFRelationship]:
        """
        Create a validated relationship object.
        """

        try:

            relationship = OKFRelationship(

                source=source.name,

                target=target.name,

                relation_type=relation_type,

                confidence=self.RELATIONSHIP_CONFIDENCE.get(
                    relation_type,
                    0.90,
                ),

                evidence=evidence,

            )

            return relationship

        except Exception as exc:

            logger.warning(

                "Unable to create relationship (%s -> %s): %s",

                source.name,

                target.name,

                exc,

            )

            return None

    # =========================================================================
    # Section Entity Mapping
    # =========================================================================

    @staticmethod
    def group_entities_by_section(
        entities: List[OKFEntity],
    ) -> Dict[str, List[OKFEntity]]:
        """
        Group extracted entities by their source section.
        """

        grouped: Dict[str, List[OKFEntity]] = {}

        for entity in entities:

            metadata = entity.metadata or {}

            section = metadata.get(
                "section",
                "Document",
            )

            grouped.setdefault(section, []).append(entity)

        return grouped

    # =========================================================================
    # Pattern Matching
    # =========================================================================

    @staticmethod
    def contains_relationship_pattern(
        text: str,
        patterns: List[str],
    ) -> bool:
        """
        Determine whether relationship evidence exists.
        """

        text = text.lower()

        for pattern in patterns:

            if re.search(pattern, text):

                return True

        return False

    # =========================================================================
    # Disease Relationships
    # =========================================================================

    def extract_disease_relationships(
        self,
        section: OKFSection,
        entities: List[OKFEntity],
    ) -> List[OKFRelationship]:
        """
        Extract relationships involving diseases.

        Supported relationships
        -----------------------
        Disease ----CAUSED_BY----> Pathogen

        Disease ----HAS_SYMPTOM--> Symptom
        """

        relationships: List[OKFRelationship] = []

        diseases = [
            entity
            for entity in entities
            if entity.entity_type == EntityType.DISEASE
        ]

        pathogens = [
            entity
            for entity in entities
            if entity.entity_type == EntityType.PATHOGEN
        ]

        symptoms = [
            entity
            for entity in entities
            if entity.entity_type == EntityType.SYMPTOM
        ]

        text = section.content.lower()

        #
        # Disease -> Pathogen
        #

        if self.contains_relationship_pattern(
            text,
            self.RELATIONSHIP_PATTERNS[
                RelationType.CAUSED_BY
            ],
        ):

            for disease in diseases:

                for pathogen in pathogens:

                    relationship = self.create_relationship(

                        source=disease,

                        target=pathogen,

                        relation_type=RelationType.CAUSED_BY,

                        evidence=section.title,

                    )

                    if relationship:

                        relationships.append(
                            relationship
                        )

        #
        # Disease -> Symptom
        #

        if self.contains_relationship_pattern(
            text,
            self.RELATIONSHIP_PATTERNS[
                RelationType.HAS_SYMPTOM
            ],
        ):

            for disease in diseases:

                for symptom in symptoms:

                    relationship = self.create_relationship(

                        source=disease,

                        target=symptom,

                        relation_type=RelationType.HAS_SYMPTOM,

                        evidence=section.title,

                    )

                    if relationship:

                        relationships.append(
                            relationship
                        )

        return self.deduplicate_relationships(
            relationships
        )

    # =========================================================================
    # Sentence Utilities
    # =========================================================================

    @staticmethod
    def split_into_sentences(
        text: str,
    ) -> List[str]:
        """
        Split text into sentences.

        Handles common scientific writing while preserving
        abbreviations as much as possible.
        """

        if not text.strip():

            return []

        sentences = re.split(

            r'(?<=[.!?])\s+',

            text.strip(),

        )

        return [

            sentence.strip()

            for sentence in sentences

            if sentence.strip()

        ]

    @staticmethod
    def entity_in_sentence(
        entity: OKFEntity,
        sentence: str,
    ) -> bool:
        """
        Determine whether an entity appears in a sentence.
        """

        sentence = sentence.lower()

        #
        # Check canonical name
        #

        if re.search(

            rf"\b{re.escape(entity.name.lower())}\b",

            sentence,

        ):

            return True

        #
        # Check aliases
        #

        aliases = getattr(entity, "aliases", [])

        for alias in aliases:

            if re.search(

                rf"\b{re.escape(alias.lower())}\b",

                sentence,

            ):

                return True

        return False

    # =========================================================================
    # Disease -> Treatment Relationships
    # =========================================================================

    def extract_treatment_relationships(
        self,
        section: OKFSection,
        entities: List[OKFEntity],
    ) -> List[OKFRelationship]:
        """
        Extract disease-treatment relationships.

        Disease
            │
            ├──TREATED_BY──► Fungicide
            │
            └──MANAGED_BY──► Fertilizer
        """

        relationships: List[OKFRelationship] = []

        diseases = [

            entity

            for entity in entities

            if entity.entity_type == EntityType.DISEASE

        ]

        fungicides = [

            entity

            for entity in entities

            if entity.entity_type == EntityType.FUNGICIDE

        ]

        fertilizers = [

            entity

            for entity in entities

            if entity.entity_type == EntityType.FERTILIZER

        ]

        sentences = self.split_into_sentences(
            section.content
        )

        for sentence in sentences:

            if not self.contains_relationship_pattern(

                sentence,

                self.RELATIONSHIP_PATTERNS[
                    RelationType.TREATED_BY
                ],

            ):

                continue

            #
            # Disease -> Fungicide
            #

            for disease in diseases:

                if not self.entity_in_sentence(
                    disease,
                    sentence,
                ):

                    continue

                for fungicide in fungicides:

                    if not self.entity_in_sentence(

                        fungicide,

                        sentence,

                    ):

                        continue

                    relationship = self.create_relationship(

                        disease,

                        fungicide,

                        RelationType.TREATED_BY,

                        sentence,

                    )

                    if relationship:

                        relationships.append(
                            relationship
                        )

            #
            # Disease -> Fertilizer
            #

            for disease in diseases:

                if not self.entity_in_sentence(
                    disease,
                    sentence,
                ):

                    continue

                for fertilizer in fertilizers:

                    if not self.entity_in_sentence(

                        fertilizer,

                        sentence,

                    ):

                        continue

                    relationship = self.create_relationship(

                        disease,

                        fertilizer,

                        RelationType.MANAGED_BY,

                        sentence,

                    )

                    if relationship:

                        relationships.append(
                            relationship
                        )

        return self.deduplicate_relationships(
            relationships
        )

    # =========================================================================
    # Disease -> Weather Relationships
    # =========================================================================

    def extract_weather_relationships(
        self,
        section: OKFSection,
        entities: List[OKFEntity],
    ) -> List[OKFRelationship]:
        """
        Extract disease-weather relationships.

        Disease
            │
            └──FAVORED_BY──► Weather Condition
        """

        relationships: List[OKFRelationship] = []

        diseases = [

            entity

            for entity in entities

            if entity.entity_type == EntityType.DISEASE

        ]

        weather_entities = [

            entity

            for entity in entities

            if entity.entity_type == EntityType.WEATHER

        ]

        sentences = self.split_into_sentences(
            section.content
        )

        patterns = self.RELATIONSHIP_PATTERNS[
            RelationType.FAVORED_BY
        ]

        for sentence in sentences:

            if not self.contains_relationship_pattern(
                sentence,
                patterns,
            ):

                continue

            for disease in diseases:

                if not self.entity_in_sentence(
                    disease,
                    sentence,
                ):

                    continue

                for weather in weather_entities:

                    if not self.entity_in_sentence(
                        weather,
                        sentence,
                    ):

                        continue

                    relationship = self.create_relationship(

                        source=disease,

                        target=weather,

                        relation_type=RelationType.FAVORED_BY,

                        evidence=sentence,

                    )

                    if relationship:

                        relationships.append(
                            relationship
                        )

        return self.deduplicate_relationships(
            relationships
        )

    # =========================================================================
    # Master Relationship Extraction
    # =========================================================================

    def extract_relationships(
        self,
        sections: List[OKFSection],
        entities: List[OKFEntity],
    ) -> List[OKFRelationship]:
        """
        Extract all relationships from the document.

        Parameters
        ----------
        sections : List[OKFSection]

        entities : List[OKFEntity]

        Returns
        -------
        List[OKFRelationship]
        """

        logger.info("Starting relationship extraction...")

        all_relationships: List[OKFRelationship] = []

        #
        # Group entities by section
        #

        entities_by_section = self.group_entities_by_section(
            entities
        )

        for section in sections:

            section_entities = entities_by_section.get(
                section.title,
                [],
            )

            if len(section_entities) < 2:

                continue

            logger.debug(

                "Processing relationships in section '%s'",

                section.title,

            )

            #
            # Disease ↔ Pathogen / Symptom
            #

            all_relationships.extend(

                self.extract_disease_relationships(

                    section,

                    section_entities,

                )

            )

            #
            # Disease ↔ Treatment
            #

            all_relationships.extend(

                self.extract_treatment_relationships(

                    section,

                    section_entities,

                )

            )

            #
            # Disease ↔ Weather
            #

            all_relationships.extend(

                self.extract_weather_relationships(

                    section,

                    section_entities,

                )

            )

        #
        # Remove duplicate relationships
        #

        all_relationships = self.deduplicate_relationships(

            all_relationships

        )

        #
        # Sort for reproducibility
        #

        all_relationships.sort(

            key=lambda relation: (

                relation.source.lower(),

                relation.target.lower(),

                relation.relation_type.value,

            )

        )

        logger.info(

            "Extracted %d relationships.",

            len(all_relationships),

        )

        return all_relationships

    # =========================================================================
    # Relationship Statistics
    # =========================================================================

    @staticmethod
    def relationship_statistics(
        relationships: List[OKFRelationship],
    ) -> Dict[str, int]:
        """
        Generate relationship statistics.
        """

        stats: Dict[str, int] = {}

        for relationship in relationships:

            key = relationship.relation_type.value

            stats[key] = stats.get(key, 0) + 1

        stats["total"] = len(relationships)

        return stats
# =========================================================================
# Reference Extraction Utilities
# =========================================================================

def extract_reference_strings(
    self,
    text: str,
) -> List[str]:
    """
    Extract raw reference strings from document text.

    This method extracts

    • DOI
    • URLs
    • Email
    • Citation lines

    Returns
    -------
    List[str]
    """

    logger.info("Extracting raw references...")

    references = []

    #
    # DOI
    #

    references.extend(

        DOI_PATTERN.findall(text)

    )

    #
    # URLs
    #

    references.extend(

        URL_PATTERN.findall(text)

    )

    #
    # Email
    #

    references.extend(

        EMAIL_PATTERN.findall(text)

    )

    #
    # Remove duplicates
    #

    references = self.unique_strings(references)

    logger.info(

        "%d raw references extracted.",

        len(references),

    )

    return references

# =========================================================================
# Citation Extraction
# =========================================================================

def extract_citation_lines(
    self,
    text: str,
) -> List[str]:
    """
    Extract bibliography lines.

    Supports

    Smith et al. (2022)

    FAO, 2021

    ICAR, 2020

    etc.
    """

    citations = []

    lines = text.splitlines()

    citation_pattern = re.compile(

        r".*(19|20)\d{2}.*"

    )

    for line in lines:

        line = line.strip()

        if not line:

            continue

        if citation_pattern.match(line):

            citations.append(line)

    return self.unique_strings(citations)

# =========================================================================
# Reference Parser
# =========================================================================

def parse_reference(
    self,
    reference_text: str,
) -> Optional[Reference]:
    """
    Convert raw text into a Reference object.
    """

    try:

        doi_match = DOI_PATTERN.search(reference_text)

        url_match = URL_PATTERN.search(reference_text)

        year_match = YEAR_PATTERN.search(reference_text)

        reference = Reference(

            title=reference_text[:200],

            authors=[],

            year=int(year_match.group())
            if year_match
            else None,

            doi=doi_match.group()
            if doi_match
            else None,

            url=url_match.group()
            if url_match
            else None,

        )

        return reference

    except Exception as exc:

        logger.warning(

            "Reference parsing failed: %s",

            exc,

        )

        return None

    # =========================================================================
    # Reference Metadata Enrichment
    # =========================================================================

    def enrich_reference(
        self,
        reference: Reference,
        source_text: str,
    ) -> Reference:
        """
        Enrich a Reference object with metadata.

        This method infers:

        • Source Type
        • Evidence Level
        • Publisher
        • Journal
        • Organization
        """

        text = source_text.lower()

        # -------------------------------------------------------------
        # Source Type
        # -------------------------------------------------------------

        if "journal" in text:

            reference.source_type = SourceType.JOURNAL

        elif "conference" in text:

            reference.source_type = SourceType.CONFERENCE

        elif "book" in text:

            reference.source_type = SourceType.BOOK

        elif "government" in text:

            reference.source_type = SourceType.GOVERNMENT

        elif "guideline" in text:

            reference.source_type = SourceType.GUIDELINE

        else:

            reference.source_type = SourceType.OTHER

        # -------------------------------------------------------------
        # Evidence Level
        # -------------------------------------------------------------

        if "systematic review" in text:

            reference.evidence_level = EvidenceLevel.HIGH

        elif "review" in text:

            reference.evidence_level = EvidenceLevel.HIGH

        elif "trial" in text:

            reference.evidence_level = EvidenceLevel.MEDIUM

        else:

            reference.evidence_level = EvidenceLevel.NORMAL

        # -------------------------------------------------------------
        # Organization / Publisher
        # -------------------------------------------------------------

        organizations = [

            "ICAR",

            "CIP",

            "FAO",

            "USDA",

            "CGIAR",

            "IARI",

            "MANIT",

        ]

        for organization in organizations:

            if organization.lower() in text:

                reference.publisher = organization

                break

        # -------------------------------------------------------------
        # Journal Detection
        # -------------------------------------------------------------

        journal_patterns = [

            "plant disease",

            "crop protection",

            "phytopathology",

            "nature",

            "science",

            "ieee",

            "springer",

            "elsevier",

        ]

        for journal in journal_patterns:

            if journal in text:

                reference.journal = journal.title()

                break

        return reference

    # =========================================================================
    # Batch Reference Enrichment
    # =========================================================================

    def enrich_references(
        self,
        references: List[Reference],
        source_text: str,
    ) -> List[Reference]:
        """
        Enrich all references extracted from a document.
        """

        enriched = []

        for reference in references:

            try:

                enriched.append(

                    self.enrich_reference(

                        reference,

                        source_text,

                    )

                )

            except Exception as exc:

                logger.warning(

                    "Reference enrichment failed: %s",

                    exc,

                )

        return enriched

    # =========================================================================
    # Master Reference Extraction
    # =========================================================================

    def extract_references(
        self,
        text: str,
    ) -> List[Reference]:
        """
        Extract all references from a document.

        Pipeline
        --------
        Raw Document
              │
              ▼
        DOI Extraction
              │
              ▼
        URL Extraction
              │
              ▼
        Citation Extraction
              │
              ▼
        Reference Parsing
              │
              ▼
        Metadata Enrichment
              │
              ▼
        Reference Objects
        """

        logger.info("Starting reference extraction...")

        references: List[Reference] = []

        #
        # Raw references
        #

        raw_references = self.extract_reference_strings(text)

        #
        # Bibliography lines
        #

        raw_references.extend(

            self.extract_citation_lines(text)

        )

        #
        # Remove duplicates
        #

        raw_references = self.unique_strings(raw_references)

        #
        # Parse references
        #

        for raw_reference in raw_references:

            reference = self.parse_reference(raw_reference)

            if reference is None:

                continue

            references.append(reference)

        #
        # Metadata enrichment
        #

        references = self.enrich_references(

            references,

            text,

        )

        logger.info(

            "Extracted %d references.",

            len(references),

        )

        return references

    # =========================================================================
    # Reference Statistics
    # =========================================================================

    @staticmethod
    def reference_statistics(
        references: List[Reference],
    ) -> Dict[str, int]:
        """
        Generate statistics for extracted references.
        """

        stats = {

            "total": len(references),

            "doi": 0,

            "url": 0,

            "journal": 0,

            "government": 0,

        }

        for reference in references:

            if reference.doi:

                stats["doi"] += 1

            if reference.url:

                stats["url"] += 1

            if getattr(reference, "journal", None):

                stats["journal"] += 1

            if getattr(reference, "publisher", None):

                publisher = reference.publisher.lower()

                if publisher in {

                    "icar",

                    "cip",

                    "fao",

                    "cgiar",

                    "usda",

                }:

                    stats["government"] += 1

        return stats

    # =========================================================================
    # Image Extraction
    # =========================================================================

    def extract_images(
        self,
        text: str,
    ) -> List[ImageReference]:
        """
        Extract image references from document text.

        Detects

        • Figure 1
        • Fig. 2
        • image.png
        • disease.jpg

        Returns
        -------
        List[ImageReference]
        """

        logger.info("Extracting image references...")

        images: List[ImageReference] = []

        figure_matches = FIGURE_PATTERN.finditer(text)

        for match in figure_matches:

            try:

                image = ImageReference(

                    id=f"figure_{len(images)+1}",

                    caption=match.group(),

                    file_name=None,

                    page=None,

                    metadata={

                        "type": "figure",

                    }

                )

                images.append(image)

            except Exception as exc:

                logger.warning(

                    "Image extraction failed: %s",

                    exc,

                )

        return images

    # =========================================================================
    # Image File Extraction
    # =========================================================================

    def extract_image_files(
        self,
        text: str,
    ) -> List[ImageReference]:
        """
        Detect image filenames.

        Example

        lesion.png

        potato.jpg
        """

        images = []

        matches = IMAGE_PATTERN.finditer(text)

        for match in matches:

            filename = match.group()

            try:

                image = ImageReference(

                    id=f"image_{len(images)+1}",

                    caption=filename,

                    file_name=filename,

                    page=None,

                    metadata={

                        "type": "image_file",

                    }

                )

                images.append(image)

            except Exception:

                continue

        return images

    # =========================================================================
    # Master Image Extraction
    # =========================================================================

    def extract_all_images(
        self,
        text: str,
    ) -> List[ImageReference]:
        """
        Master image extraction.
        """

        logger.info(

            "Starting image extraction..."

        )

        images = []

        images.extend(

            self.extract_images(text)

        )

        images.extend(

            self.extract_image_files(text)

        )

        #
        # Remove duplicates
        #

        unique = {}

        for image in images:

            unique[image.id] = image

        images = list(unique.values())

        logger.info(

            "%d image references extracted.",

            len(images),

        )

        return images

    # =========================================================================
    # Image Statistics
    # =========================================================================

    @staticmethod
    def image_statistics(
        images: List[ImageReference],
    ) -> Dict[str, int]:

        return {

            "total": len(images),

            "figures": sum(

                img.metadata.get("type") == "figure"

                for img in images

            ),

            "image_files": sum(

                img.metadata.get("type") == "image_file"

                for img in images

            ),

        }

# ============================================================================
# Validation Result
# ============================================================================

@dataclass
class ValidationResult:
    """
    Result of knowledge validation.
    """

    valid: bool = True

    errors: List[str] = field(default_factory=list)

    warnings: List[str] = field(default_factory=list)

    statistics: Dict[str, int] = field(default_factory=dict)

    def add_error(self, message: str):

        self.valid = False

        self.errors.append(message)

    def add_warning(self, message: str):

        self.warnings.append(message)

# ============================================================================
# Entity Validation
# ============================================================================

def validate_entities(
    self,
    entities: List[OKFEntity],
) -> ValidationResult:

    result = ValidationResult()

    names = set()

    for entity in entities:

        #
        # Empty name
        #

        if not entity.name.strip():

            result.add_error(

                "Entity has empty name."

            )

        #
        # Duplicate
        #

        key = (

            entity.entity_type,

            entity.name.lower(),

        )

        if key in names:

            result.add_warning(

                f"Duplicate entity: {entity.name}"

            )

        else:

            names.add(key)

        #
        # Confidence
        #

        if not (0 <= entity.confidence <= 1):

            result.add_error(

                f"Invalid confidence: {entity.name}"

            )

    result.statistics["entities"] = len(entities)

    return result

# ============================================================================
# Relationship Validation
# ============================================================================

def validate_relationships(
    self,
    relationships: List[OKFRelationship],
    entities: List[OKFEntity],
) -> ValidationResult:

    result = ValidationResult()

    entity_names = {

        entity.name

        for entity in entities

    }

    for relation in relationships:

        if relation.source not in entity_names:

            result.add_error(

                f"Unknown source {relation.source}"

            )

        if relation.target not in entity_names:

            result.add_error(

                f"Unknown target {relation.target}"

            )

    result.statistics["relationships"] = len(

        relationships

    )

    return result

# ============================================================================
# Reference Validation
# ============================================================================

def validate_references(
    self,
    references: List[Reference],
) -> ValidationResult:

    result = ValidationResult()

    for reference in references:

        if not reference.title:

            result.add_warning(

                "Reference without title."

            )

    result.statistics["references"] = len(

        references

    )

    return result

# ============================================================================
# Master Validation
# ============================================================================

def validate_document(
    self,
    sections: List[OKFSection],
    entities: List[OKFEntity],
    relationships: List[OKFRelationship],
    references: List[Reference],
    images: List[ImageReference],
) -> ValidationResult:

    logger.info(

        "Running document validation..."

    )

    final = ValidationResult()

    validators = [

        self.validate_entities(

            entities

        ),

        self.validate_relationships(

            relationships,

            entities,

        ),

        self.validate_references(

            references

        ),

        self.validate_images(

            images

        ),

    ]

    for validator in validators:

        final.errors.extend(

            validator.errors

        )

        final.warnings.extend(

            validator.warnings

        )

        final.statistics.update(

            validator.statistics

        )

        if not validator.valid:

            final.valid = False

    logger.info(

        "Validation complete."

    )

    return final

    # =========================================================================
    # Pipeline Summary
    # =========================================================================

    def print_summary(
        self,
        result: ExtractionResult,
    ) -> None:
        """
        Print extraction summary.
        """

        logger.info("=" * 60)

        logger.info("Knowledge Extraction Summary")

        logger.info("=" * 60)

        logger.info(
            "Sections        : %d",
            len(result.sections),
        )

        logger.info(
            "Entities        : %d",
            len(result.entities),
        )

        logger.info(
            "Relationships   : %d",
            len(result.relationships),
        )

        logger.info(
            "References      : %d",
            len(result.references),
        )

        logger.info(
            "Images          : %d",
            len(result.images),
        )

        logger.info(
            "Confidence      : %.2f",
            result.confidence,
        )

        logger.info(
            "Errors          : %d",
            len(result.errors),
        )

        logger.info(
            "Warnings        : %d",
            len(result.warnings),
        )

        logger.info("=" * 60)
# =========================================================================
    # Representation
    # =========================================================================

    def __repr__(
        self,
    ) -> str:

        return (
            f"{self.__class__.__name__}"
            f"(language='{self.language}', "
            f"confidence_threshold={self.confidence_threshold})"
        )


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "KnowledgeExtractor",
    "ExtractionResult",
]