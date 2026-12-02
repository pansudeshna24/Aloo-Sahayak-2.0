"""
===============================================================================
OKF Schema
-------------------------------------------------------------------------------
Author  : Sudeshna Pan (Project)
Module  : backend.ai.knowledge.okf_schema

Description
-----------
Defines the canonical Open Knowledge Format (OKF) schema used throughout the
Potato Disease Helper RAG Chatbot.

This module is the foundation of the Knowledge Layer.

Responsibilities
----------------
✔ Define metadata models
✔ Define entity models
✔ Define relationship models
✔ Validate OKF documents
✔ Provide serialization helpers
✔ Support YAML front matter
✔ Used by:
    - metadata_builder.py
    - extractor.py
    - okf_generator.py
    - validator.py
    - linker.py
    - graph_builder.py
    - knowledge_loader.py

===============================================================================
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field

# =============================================================================
# Entity Types
# =============================================================================

class EntityType(str, Enum):
    """Supported agricultural entity types."""

    DISEASE = "Disease"

    PEST = "Pest"

    PATHOGEN = "Pathogen"

    SYMPTOM = "Symptom"

    TREATMENT = "Treatment"

    FUNGICIDE = "Fungicide"

    INSECTICIDE = "Insecticide"

    BIOCONTROL = "Biocontrol"

    FERTILIZER = "Fertilizer"

    NUTRIENT = "Nutrient"

    WEATHER = "Weather"

    CULTIVATION = "Cultivation"

    IRRIGATION = "Irrigation"

    STORAGE = "Storage"

    SOIL = "Soil"

    VARIETY = "Variety"

    IMAGE = "Image"

    REFERENCE = "Reference"

    GLOSSARY = "Glossary"

    OTHER = "Other"

# =============================================================================
# Relationship Types
# =============================================================================

class RelationType(str, Enum):
    """Supported relationship types."""

    HAS_SYMPTOM = "HAS_SYMPTOM"

    CAUSED_BY = "CAUSED_BY"

    AFFECTS = "AFFECTS"

    OCCURS_IN = "OCCURS_IN"

    FAVORED_BY = "FAVORED_BY"

    CONTROLLED_BY = "CONTROLLED_BY"

    TREATED_BY = "TREATED_BY"

    PREVENTED_BY = "PREVENTED_BY"

    RELATED_TO = "RELATED_TO"

    SIMILAR_TO = "SIMILAR_TO"

    PART_OF = "PART_OF"

    HAS_REFERENCE = "HAS_REFERENCE"

    HAS_IMAGE = "HAS_IMAGE"

    HAS_STAGE = "HAS_STAGE"

    HAS_SEVERITY = "HAS_SEVERITY"

    HAS_HOST = "HAS_HOST"

    HAS_VECTOR = "HAS_VECTOR"

    HAS_LOCATION = "HAS_LOCATION"

    REQUIRES = "REQUIRES"

# =============================================================================
# Severity
# =============================================================================

class SeverityLevel(str, Enum):

    LOW = "Low"

    MODERATE = "Moderate"

    HIGH = "High"

    VERY_HIGH = "Very High"

    UNKNOWN = "Unknown"

# =============================================================================
# Evidence Quality
# =============================================================================

class EvidenceLevel(str, Enum):

    LOW = "Low"

    MEDIUM = "Medium"

    HIGH = "High"

    VERIFIED = "Verified"

# =============================================================================
# Source Type
# =============================================================================

class SourceType(str, Enum):

    RESEARCH_PAPER = "Research Paper"

    ICAR = "ICAR"

    GOVERNMENT = "Government"

    UNIVERSITY = "University"

    BOOK = "Book"

    MANUAL = "Manual"

    WEBSITE = "Website"

    EXPERT = "Expert"

    OTHER = "Other"

# =============================================================================
# Crop Type
# =============================================================================

class CropType(str, Enum):

    POTATO = "Potato"

    TOMATO = "Tomato"

    BRINJAL = "Brinjal"

    OTHER = "Other"

# =============================================================================
# OKF Version
# =============================================================================

OKF_VERSION = "1.0.0"

# =============================================================================
# Base Model
# =============================================================================

class OKFBaseModel(BaseModel):
    """
    Base model for every OKF object.
    """

    model_config = ConfigDict(

        use_enum_values=True,

        validate_assignment=True,

        populate_by_name=True,

        extra="forbid",

        frozen=False
    )

# =============================================================================
# Author
# =============================================================================

class Author(OKFBaseModel):

    name: str

    organization: Optional[str] = None

    email: Optional[str] = None

# =============================================================================
# Reference
# =============================================================================

class Reference(OKFBaseModel):

    title: str

    authors: List[str] = Field(default_factory=list)

    year: Optional[int] = None

    source: Optional[str] = None

    doi: Optional[str] = None

    url: Optional[str] = None

# =============================================================================
# Image Reference
# =============================================================================

class ImageReference(OKFBaseModel):

    image_id: str

    image_path: str

    disease_label: Optional[str] = None

    clip_score: Optional[float] = None

    description: Optional[str] = None

# =============================================================================
# Relationship Model
# =============================================================================

class OKFRelationship(OKFBaseModel):
    """
    Represents a relationship between two knowledge entities.

    Example:
        Late Blight
            ──HAS_SYMPTOM──► Leaf Spot
    """

    relation: RelationType

    target: str

    description: Optional[str] = None

    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0
    )

# =============================================================================
# Section Model
# =============================================================================

class OKFSection(OKFBaseModel):
    """
    Represents a logical section inside an OKF document.
    """

    title: str

    content: str

    order: int = 0

# =============================================================================
# Metadata Model
# =============================================================================

class OKFMetadata(OKFBaseModel):
    """
    YAML Front Matter metadata.
    """

    title: str

    entity_type: EntityType = Field(alias="type")

    crop: CropType = CropType.POTATO

    category: Optional[str] = None

    subtype: Optional[str] = None

    severity: SeverityLevel = SeverityLevel.UNKNOWN

    pathogen: Optional[str] = None

    source_type: SourceType = SourceType.RESEARCH_PAPER

    evidence_level: EvidenceLevel = EvidenceLevel.MEDIUM

    version: str = OKF_VERSION

    language: str = "en"

    author: Optional[str] = None

    organization: Optional[str] = None

    created_at: datetime = Field(default_factory=datetime.utcnow)

    updated_at: datetime = Field(default_factory=datetime.utcnow)

    tags: List[str] = Field(default_factory=list)

    aliases: List[str] = Field(default_factory=list)

    synonyms: List[str] = Field(default_factory=list)

    keywords: List[str] = Field(default_factory=list)

    references: List[Reference] = Field(default_factory=list)

# =============================================================================
# Entity Model
# =============================================================================

class OKFEntity(OKFBaseModel):
    """
    Individual agricultural entity.
    """

    name: str

    entity_type: EntityType

    description: Optional[str] = None

    aliases: List[str] = Field(default_factory=list)

    synonyms: List[str] = Field(default_factory=list)

    relationships: List[OKFRelationship] = Field(default_factory=list)

# =============================================================================
# Main OKF Document
# =============================================================================

class OKFDocument(OKFBaseModel):
    """
    Canonical OKF document.

    This is the master object used across the entire
    knowledge layer.
    """

    metadata: OKFMetadata

    summary: Optional[str] = None

    sections: List[OKFSection] = Field(default_factory=list)

    entities: List[OKFEntity] = Field(default_factory=list)

    relationships: List[OKFRelationship] = Field(default_factory=list)

    references: List[Reference] = Field(default_factory=list)

    images: List[ImageReference] = Field(default_factory=list)

    # =========================================================================
    # Convenience Properties
    # =========================================================================

    @property
    def title(self) -> str:
        return self.metadata.title

    @property
    def entity_type(self) -> EntityType:
        return self.metadata.entity_type

    @property
    def tags(self) -> List[str]:
        return self.metadata.tags

    @property
    def keywords(self) -> List[str]:
        return self.metadata.keywords

    @property
    def aliases(self) -> List[str]:
        return self.metadata.aliases

    @property
    def crop(self) -> CropType:
        return self.metadata.crop

    # =========================================================================
    # Mutators
    # =========================================================================

    def add_section(
        self,
        title: str,
        content: str,
    ) -> None:
        """
        Append a new section.
        """

        self.sections.append(
            OKFSection(
                title=title,
                content=content,
                order=len(self.sections)
            )
        )

    def add_relationship(
        self,
        relation: RelationType,
        target: str,
        confidence: float = 1.0,
        description: Optional[str] = None,
    ) -> None:

        self.relationships.append(
            OKFRelationship(
                relation=relation,
                target=target,
                confidence=confidence,
                description=description,
            )
        )

    def add_entity(
        self,
        entity: OKFEntity,
    ) -> None:

        self.entities.append(entity)

    def add_reference(
        self,
        reference: Reference,
    ) -> None:

        self.references.append(reference)

    def add_image(
        self,
        image: ImageReference,
    ) -> None:
        """
        Add an image reference to the document.
        """
        self.images.append(image)

    def get_entity(
        self,
        name: str,
    ) -> Optional[OKFEntity]:
        """
        Retrieve an entity by name (case-insensitive).
        """
        name = name.strip().lower()

        for entity in self.entities:
            if entity.name.lower() == name:
                return entity

        return None

    def find_entities(
        self,
        entity_type: Optional[EntityType] = None,
        keyword: Optional[str] = None,
    ) -> List[OKFEntity]:
        """
        Search entities by type and/or keyword.
        """

        results: List[OKFEntity] = []

        keyword = keyword.lower() if keyword else None

        for entity in self.entities:

            if entity_type is not None:
                if entity.entity_type != entity_type:
                    continue

            if keyword is not None:

                searchable = " ".join(
                    [
                        entity.name,
                        entity.description or "",
                        " ".join(entity.aliases),
                        " ".join(entity.synonyms),
                    ]
                ).lower()

                if keyword not in searchable:
                    continue

            results.append(entity)

        return results

    def has_relationship(
        self,
        relation: RelationType,
        target: str,
    ) -> bool:
        """
        Check whether the document contains
        a specific relationship.
        """

        target = target.lower()

        return any(
            r.relation == relation
            and r.target.lower() == target
            for r in self.relationships
        )

    def update_timestamp(self) -> None:
        """
        Refresh updated timestamp.
        """
        self.metadata.updated_at = datetime.utcnow()

    @property
    def entity_count(self) -> int:
        return len(self.entities)

    @property
    def relationship_count(self) -> int:
        return len(self.relationships)

    @property
    def section_count(self) -> int:
        return len(self.sections)

    @property
    def image_count(self) -> int:
        return len(self.images)

    @property
    def reference_count(self) -> int:
        return len(self.references)

    # =========================================================================
    # Serialization
    # =========================================================================

    def metadata_to_dict(self) -> Dict:
        """
        Serialize metadata into a dictionary suitable for YAML front matter.
        """

        return self.metadata.model_dump(
            by_alias=True,
            exclude_none=True,
            mode="json",
        )

    def to_dict(self) -> Dict:
        """
        Serialize the complete OKF document into a Python dictionary.
        """

        return self.model_dump(
            by_alias=True,
            exclude_none=True,
            mode="json",
        )

    def to_json(
        self,
        indent: int = 4,
    ) -> str:
        """
        Serialize the document into JSON.

        Args:
            indent: Number of spaces for pretty printing.

        Returns:
            JSON string.
        """

        return self.model_dump_json(
            by_alias=True,
            exclude_none=True,
            indent=indent,
        )

    @classmethod
    def from_dict(
        cls,
        data: Dict,
    ) -> "OKFDocument":
        """
        Construct an OKFDocument from a dictionary.

        Parameters
        ----------
        data : dict
            Serialized document.

        Returns
        -------
        OKFDocument
        """

        return cls.model_validate(data)

    @classmethod
    def from_json(
        cls,
        json_string: str,
    ) -> "OKFDocument":
        """
        Construct an OKFDocument from a JSON string.

        Parameters
        ----------
        json_string : str

        Returns
        -------
        OKFDocument
        """

        return cls.model_validate_json(json_string)

    # =========================================================================
    # YAML / Markdown Export
    # =========================================================================

    def to_yaml_frontmatter(self) -> str:
        """
        Convert metadata into YAML front matter.
        """

        metadata = self.metadata_to_dict()

        return yaml.safe_dump(
            metadata,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )

    def to_markdown(self) -> str:
        """
        Convert the OKF document into Markdown format with YAML front matter.
        """

        lines = []

        # ----------------------------------------------------------
        # YAML Front Matter
        # ----------------------------------------------------------

        lines.append("---")
        lines.append(self.to_yaml_frontmatter().rstrip())
        lines.append("---")
        lines.append("")

        # ----------------------------------------------------------
        # Summary
        # ----------------------------------------------------------

        if self.summary:
            lines.append("# Summary")
            lines.append("")
            lines.append(self.summary)
            lines.append("")

        # ----------------------------------------------------------
        # Sections
        # ----------------------------------------------------------

        for section in sorted(
            self.sections,
            key=lambda s: s.order
        ):

            lines.append(f"## {section.title}")
            lines.append("")
            lines.append(section.content.strip())
            lines.append("")

        # ----------------------------------------------------------
        # Entities
        # ----------------------------------------------------------

        if self.entities:

            lines.append("## Entities")
            lines.append("")

            for entity in self.entities:

                lines.append(f"### {entity.name}")
                lines.append("")
                lines.append(
                    f"- Type: {entity.entity_type}"
                )

                if entity.description:
                    lines.append(
                        f"- Description: {entity.description}"
                    )

                if entity.aliases:
                    lines.append(
                        "- Aliases: "
                        + ", ".join(entity.aliases)
                    )

                if entity.synonyms:
                    lines.append(
                        "- Synonyms: "
                        + ", ".join(entity.synonyms)
                    )

                lines.append("")

        # ----------------------------------------------------------
        # Relationships
        # ----------------------------------------------------------

        if self.relationships:

            lines.append("## Relationships")
            lines.append("")

            for rel in self.relationships:

                lines.append(
                    f"- {rel.relation} → {rel.target}"
                )

        # ----------------------------------------------------------
        # References
        # ----------------------------------------------------------

        if self.references:

            lines.append("")
            lines.append("## References")
            lines.append("")

            for ref in self.references:

                citation = ref.title

                if ref.year:
                    citation += f" ({ref.year})"

                if ref.source:
                    citation += f" - {ref.source}"

                lines.append(f"- {citation}")

        return "\n".join(lines)

    @classmethod
    def from_markdown(
        cls,
        markdown_text: str,
    ) -> "OKFDocument":
        """
        Construct an OKFDocument by parsing Markdown produced by
        to_markdown().

        NOTE: this was referenced by load() but was missing from the
        file entirely — added here as the reverse of to_markdown().
        It reconstructs metadata (from the YAML front matter) and
        sections. Entities/relationships/references are written by
        to_markdown() in a human-readable, not fully round-trippable
        form (e.g. "- HAS_SYMPTOM -> Leaf Spot"), so full round-trip
        reconstruction of those isn't attempted here — if you need
        entities/relationships to survive a save/load cycle, prefer
        to_dict()/from_dict() or to_json()/from_json(), which are
        fully round-trippable.
        """

        frontmatter_match = re.match(
            r"^---\s*\n(.*?)\n---\s*\n?(.*)$",
            markdown_text,
            re.DOTALL,
        )

        if not frontmatter_match:
            raise ValueError(
                "Markdown document is missing YAML front matter."
            )

        frontmatter_text, body = frontmatter_match.groups()

        metadata_dict = yaml.safe_load(frontmatter_text) or {}
        metadata = OKFMetadata.model_validate(metadata_dict)

        document = cls(metadata=metadata)

        # ----------------------------------------------------------
        # Summary
        # ----------------------------------------------------------

        summary_match = re.search(
            r"^# Summary\s*\n\n(.*?)(?=\n## |\Z)",
            body,
            re.DOTALL | re.MULTILINE,
        )

        if summary_match:
            document.summary = summary_match.group(1).strip() or None

        # ----------------------------------------------------------
        # Sections (skip reserved headers written by to_markdown)
        # ----------------------------------------------------------

        reserved_headers = {"entities", "relationships", "references"}

        for match in re.finditer(
            r"^## (.+?)\s*\n\n(.*?)(?=\n## |\Z)",
            body,
            re.DOTALL | re.MULTILINE,
        ):
            section_title, section_content = match.groups()

            if section_title.strip().lower() in reserved_headers:
                continue

            document.sections.append(
                OKFSection(
                    title=section_title.strip(),
                    content=section_content.strip(),
                    order=len(document.sections),
                )
            )

        return document

    # =========================================================================
    # File Operations
    # =========================================================================

    def save(
        self,
        file_path: str | Path,
        encoding: str = "utf-8",
    ) -> None:
        """
        Save the OKF document as Markdown.
        """

        path = Path(file_path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            self.to_markdown(),
            encoding=encoding,
        )

    @classmethod
    def load(
        cls,
        file_path: str | Path,
        encoding: str = "utf-8",
    ) -> "OKFDocument":
        """
        Load an OKF document from a Markdown file.
        """

        path = Path(file_path)

        return cls.from_markdown(
            path.read_text(
                encoding=encoding
            )
        )

    # =========================================================================
    # Validation Helpers
    # =========================================================================

    def validate_document(self) -> List[str]:
        """
        Validate the document and return a list of validation errors.
        """

        errors: List[str] = []

        if not self.metadata.title.strip():
            errors.append("Metadata title cannot be empty.")

        if not self.sections:
            errors.append("Document contains no sections.")

        entity_names = set()

        for entity in self.entities:

            name = entity.name.strip().lower()

            if not name:
                errors.append("Entity name cannot be empty.")
                continue

            if name in entity_names:
                errors.append(
                    f"Duplicate entity detected: '{entity.name}'"
                )

            entity_names.add(name)

        valid_targets = {
            entity.name.lower()
            for entity in self.entities
        }

        for rel in self.relationships:

            if rel.target.lower() not in valid_targets:

                errors.append(
                    f"Relationship target '{rel.target}' "
                    "does not exist."
                )

        return errors

    @property
    def is_valid(self) -> bool:
        """
        True if validation passes.
        """

        return len(self.validate_document()) == 0

    # =========================================================================
    # Statistics
    # =========================================================================

    def statistics(self) -> Dict[str, int]:
        """
        Return document statistics.
        """

        return {

            "sections": len(self.sections),

            "entities": len(self.entities),

            "relationships": len(self.relationships),

            "references": len(self.references),

            "images": len(self.images),
        }

    # =========================================================================
    # Search Helpers
    # =========================================================================

    def search_sections(
        self,
        keyword: str,
    ) -> List[OKFSection]:
        """
        Search all sections for a keyword.
        """

        keyword = keyword.lower()

        matches = []

        for section in self.sections:

            text = (
                section.title
                + " "
                + section.content
            ).lower()

            if keyword in text:
                matches.append(section)

        return matches

    def search_relationships(
        self,
        relation: Optional[RelationType] = None,
    ) -> List[OKFRelationship]:
        """
        Return relationships matching a type.
        """

        if relation is None:
            return self.relationships

        return [

            r

            for r in self.relationships

            if r.relation == relation

        ]

    def search_references(
        self,
        keyword: str,
    ) -> List[Reference]:
        """
        Search references.
        """

        keyword = keyword.lower()

        results = []

        for ref in self.references:

            searchable = " ".join(
                [
                    ref.title,
                    ref.source or "",
                    " ".join(ref.authors),
                ]
            ).lower()

            if keyword in searchable:
                results.append(ref)

        return results

    # =========================================================================
    # Export Helpers
    # =========================================================================

    def export_entities(self) -> List[Dict]:
        """
        Export entity list.
        """

        return [

            entity.model_dump(
                exclude_none=True
            )

            for entity in self.entities

        ]

    def export_relationships(self) -> List[Dict]:
        """
        Export relationships.
        """

        return [

            rel.model_dump(
                exclude_none=True
            )

            for rel in self.relationships

        ]

    def export_metadata(self) -> Dict:
        """
        Export metadata only.
        """

        return self.metadata.model_dump(
            by_alias=True,
            exclude_none=True,
        )

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def clone(self) -> "OKFDocument":
        """
        Return a deep copy of the current document.
        """

        return self.model_copy(deep=True)

    def clear(self) -> None:
        """
        Remove all content while preserving metadata.
        """

        self.summary = None

        self.sections.clear()

        self.entities.clear()

        self.relationships.clear()

        self.references.clear()

        self.images.clear()

        self.update_timestamp()

    def merge(
        self,
        other: "OKFDocument",
    ) -> None:
        """
        Merge another OKFDocument into this document.
        """

        if other.summary:

            if self.summary is None:

                self.summary = other.summary

        # ------------------------------------------------------

        existing_sections = {

            s.title.lower()

            for s in self.sections

        }

        for section in other.sections:

            if section.title.lower() not in existing_sections:

                self.sections.append(section)

        # ------------------------------------------------------

        existing_entities = {

            e.name.lower()

            for e in self.entities

        }

        for entity in other.entities:

            if entity.name.lower() not in existing_entities:

                self.entities.append(entity)

        # ------------------------------------------------------

        existing_relations = {

            (

                r.relation,

                r.target.lower(),

            )

            for r in self.relationships

        }

        for relation in other.relationships:

            key = (

                relation.relation,

                relation.target.lower(),

            )

            if key not in existing_relations:

                self.relationships.append(relation)

        # ------------------------------------------------------

        existing_refs = {

            ref.title.lower()

            for ref in self.references

        }

        for ref in other.references:

            if ref.title.lower() not in existing_refs:

                self.references.append(ref)

        # ------------------------------------------------------

        existing_images = {

            img.image_id

            for img in self.images

        }

        for image in other.images:

            if image.image_id not in existing_images:

                self.images.append(image)

        self.update_timestamp()

    # =========================================================================
    # Magic Methods
    # =========================================================================

    def __len__(self) -> int:
        """
        Total number of knowledge objects.
        """

        return (

            len(self.sections)

            + len(self.entities)

            + len(self.relationships)

            + len(self.references)

            + len(self.images)

        )

    def __contains__(
        self,
        item: str,
    ) -> bool:
        """
        Membership test using entity names.
        """

        return self.get_entity(item) is not None

    def __str__(self) -> str:
        """
        Human-readable summary.
        """

        return (

            f"OKFDocument("

            f"title='{self.title}', "

            f"type='{self.entity_type}', "

            f"sections={len(self.sections)}, "

            f"entities={len(self.entities)}, "

            f"relationships={len(self.relationships)}"

            f")"

        )

    def __repr__(self) -> str:

        return self.__str__()

    def __eq__(
        self,
        other: object,
    ) -> bool:

        if not isinstance(other, OKFDocument):

            return False

        return (

            self.metadata.title.lower()

            == other.metadata.title.lower()

            and

            self.entity_type

            == other.entity_type

        )

    def __hash__(self) -> int:

        return hash(

            (

                self.metadata.title.lower(),

                self.entity_type,

            )

        )

    # =========================================================================
    # Convenience Constructors
    # =========================================================================

    @classmethod
    def create(
        cls,
        title: str,
        entity_type: EntityType,
        crop: CropType = CropType.POTATO,
        summary: Optional[str] = None,
    ) -> "OKFDocument":
        """
        Quickly create a new OKF document.
        """

        metadata = OKFMetadata(

            title=title,

            type=entity_type,

            crop=crop,

        )

        return cls(

            metadata=metadata,

            summary=summary,

        )


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [

    "OKF_VERSION",

    "EntityType",

    "RelationType",

    "SeverityLevel",

    "EvidenceLevel",

    "SourceType",

    "CropType",

    "Author",

    "Reference",

    "ImageReference",

    "OKFRelationship",

    "OKFSection",

    "OKFMetadata",

    "OKFEntity",

    "OKFDocument",

]