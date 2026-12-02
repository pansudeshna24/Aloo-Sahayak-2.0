"""
===============================================================================
Open Knowledge Framework (OKF) Knowledge Linker

Links validated OKF entities, relationships, references, and images into a
graph-ready structure for downstream Neo4j ingestion.

Pipeline

OKFDocument
      │
      ▼
Entity Normalization
      │
      ▼
Entity Deduplication
      │
      ▼
Relationship Linking
      │
      ▼
Reference Linking
      │
      ▼
Image Linking
      │
      ▼
Cross-Link Inference
      │
      ▼
Graph Preparation

===============================================================================
"""

from __future__ import annotations

import copy
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.ai.knowledge.okf_schema import (
    EntityType,
    ImageReference,
    OKFDocument,
    OKFEntity,
    OKFRelationship,
    Reference,
    RelationType,
)

# =============================================================================
# Logger
# =============================================================================

logger = logging.getLogger(__name__)

# =============================================================================
# Linker Configuration
# =============================================================================

DEFAULT_CONFIDENCE = 1.0

NORMALIZE_ENTITY_NAMES = True

REMOVE_DUPLICATE_ENTITIES = True

REMOVE_DUPLICATE_RELATIONSHIPS = True

INFER_MISSING_RELATIONSHIPS = True

LINK_REFERENCES = True

LINK_IMAGES = True

ENABLE_GRAPH_PREPARATION = True

# =============================================================================
# Graph Configuration
# =============================================================================

GRAPH_NODE_LABEL = "Entity"

GRAPH_EDGE_LABEL = "RELATION"

MAX_INFERENCE_ITERATIONS = 3

# =============================================================================
# Link Result
# =============================================================================

@dataclass
class LinkResult:
    """
    Stores the result of the knowledge linking process.
    """

    document: Optional[OKFDocument] = None

    linked_entities: int = 0

    linked_relationships: int = 0

    linked_references: int = 0

    linked_images: int = 0

    inferred_relationships: int = 0

    confidence: float = DEFAULT_CONFIDENCE

    warnings: List[str] = field(default_factory=list)

    errors: List[str] = field(default_factory=list)

    metadata: Dict[str, Any] = field(default_factory=dict)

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

        self.warnings.append(message)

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
        Return linking summary.
        """

        return {

            "linked_entities": self.linked_entities,

            "linked_relationships": self.linked_relationships,

            "linked_references": self.linked_references,

            "linked_images": self.linked_images,

            "inferred_relationships": self.inferred_relationships,

            "warnings": len(self.warnings),

            "errors": len(self.errors),

            "confidence": self.confidence,

        }

    # -------------------------------------------------------------------------
    # String Representation
    # -------------------------------------------------------------------------

    def __str__(
        self,
    ) -> str:

        return (

            f"LinkResult("

            f"entities={self.linked_entities}, "

            f"relationships={self.linked_relationships}, "

            f"references={self.linked_references}, "

            f"images={self.linked_images}, "

            f"inferred={self.inferred_relationships}, "

            f"errors={len(self.errors)}, "

            f"warnings={len(self.warnings)})"

        )

# =============================================================================
# Knowledge Linker
# =============================================================================

class KnowledgeLinker:
    """
    Links validated OKF documents into a graph-ready structure.

    Responsibilities
    ----------------
    1. Normalize entity names.
    2. Remove duplicate entities.
    3. Link relationships.
    4. Link references.
    5. Link images.
    6. Infer additional graph links.
    7. Prepare document for graph storage.
    """

    def __init__(
        self,
        normalize_names: bool = NORMALIZE_ENTITY_NAMES,
        remove_duplicates: bool = REMOVE_DUPLICATE_ENTITIES,
        infer_relationships: bool = INFER_MISSING_RELATIONSHIPS,
    ) -> None:
        """
        Initialize the knowledge linker.
        """

        logger.info(
            "Initializing Knowledge Linker..."
        )

        self.normalize_names = normalize_names

        self.remove_duplicates = remove_duplicates

        self.infer_relationships = infer_relationships

        #
        # Runtime statistics
        #

        self.documents_linked = 0

        self.entities_processed = 0

        self.relationships_processed = 0

        self.references_processed = 0

        self.images_processed = 0

        logger.info(
            "Knowledge Linker initialized successfully."
        )

    # =========================================================================
    # Internal Helpers
    # =========================================================================

    @staticmethod
    def _normalize_name(
        name: str,
    ) -> str:
        """
        Normalize entity names.
        """

        return " ".join(

            name.lower().split()

        )

    @staticmethod
    def _safe_name(
        value: Optional[str],
    ) -> str:
        """
        Return a safe string representation.
        """

        if value is None:

            return ""

        return value.strip()

    @staticmethod
    def _relationship_key(
        relationship: OKFRelationship,
    ) -> Tuple[str, RelationType, str]:
        """
        Generate a unique relationship key.
        """

        return (

            " ".join(

                relationship.source.lower().split()

            ),

            relationship.relation_type,

            " ".join(

                relationship.target.lower().split()

            ),

        )

   
    # =========================================================================
    # Entity Normalization
    # =========================================================================

    def normalize_entities(
        self,
        document: OKFDocument,
    ) -> LinkResult:
        """
        Normalize entity names within an OKF document.
        """

        logger.info(
            "Normalizing entity names..."
        )

        result = LinkResult()

        linked_document = copy.deepcopy(
            document
        )

        if not self.normalize_names:

            result.document = linked_document

            return result

        for entity in linked_document.entities:

            entity.name = self.normalize_entity_name(

                entity.name

            )

        result.document = linked_document

        result.linked_entities = len(

            linked_document.entities

        )

        logger.info(

            "Normalized %d entities.",

            result.linked_entities,

        )

        return result

    # =========================================================================
    # Normalize Single Entity
    # =========================================================================

    def normalize_entity_name(
        self,
        name: str,
    ) -> str:
        """
        Normalize a single entity name.
        """

        if not name:

            return ""

        #
        # Remove extra spaces
        #

        name = " ".join(

            name.split()

        )

        #
        # Replace underscores
        #

        name = name.replace(

            "_",

            " ",

        )

        #
        # Replace hyphens
        #

        name = name.replace(

            "-",

            " ",

        )

        #
        # Normalize whitespace again
        #

        name = " ".join(

            name.split()

        )

        #
        # Title Case
        #

        return name.title()

    # =========================================================================
    # Normalize Relationship Endpoints
    # =========================================================================

    def normalize_relationships(
        self,
        document: OKFDocument,
    ) -> None:
        """
        Normalize relationship source and target names.
        """

        for relationship in document.relationships:

            relationship.source = self.normalize_entity_name(

                relationship.source

            )

            relationship.target = self.normalize_entity_name(

                relationship.target

            )

    # =========================================================================
    # Normalize Reference Links
    # =========================================================================

    def normalize_reference_links(
        self,
        document: OKFDocument,
    ) -> None:
        """
        Normalize entity names stored in references.
        """

        for reference in document.references:

            if hasattr(

                reference,

                "linked_entities",

            ):

                reference.linked_entities = [

                    self.normalize_entity_name(

                        entity

                    )

                    for entity in reference.linked_entities

                ]


    # =========================================================================
    # Normalize Image Links
    # =========================================================================

    def normalize_image_links(
        self,
        document: OKFDocument,
    ) -> None:
        """
        Normalize entity names stored in image annotations.
        """

        for image in document.images:

            if hasattr(

                image,

                "linked_entities",

            ):

                image.linked_entities = [

                    self.normalize_entity_name(

                        entity

                    )

                    for entity in image.linked_entities

                ]

    # =========================================================================
    # Entity Deduplication
    # =========================================================================

    def deduplicate_entities(
        self,
        document: OKFDocument,
    ) -> LinkResult:
        """
        Remove duplicate entities while preserving relationships.
        """

        logger.info(
            "Removing duplicate entities..."
        )

        result = LinkResult()

        linked_document = copy.deepcopy(
            document
        )

        if not self.remove_duplicates:

            result.document = linked_document

            result.linked_entities = len(
                linked_document.entities
            )

            return result

        entity_map: Dict[str, OKFEntity] = {}

        duplicate_map: Dict[str, str] = {}

        unique_entities: List[OKFEntity] = []

        for entity in linked_document.entities:

            normalized = self._normalize_name(
                entity.name
            )

            if normalized not in entity_map:

                entity_map[normalized] = entity

                unique_entities.append(entity)

            else:

                self.merge_entity_metadata(

                    entity_map[normalized],

                    entity,

                )

                duplicate_map[
                    entity.name
                ] = entity_map[
                    normalized
                ].name

        linked_document.entities = unique_entities

        self._update_relationship_names(
            linked_document,
            duplicate_map,
        )

        self._update_reference_links(
            linked_document,
            duplicate_map,
        )

        self._update_image_links(
            linked_document,
            duplicate_map,
        )

        result.document = linked_document

        result.linked_entities = len(
            unique_entities
        )

        result.update_metadata(

            "duplicates_removed",

            len(duplicate_map),

        )

        logger.info(

            "Removed %d duplicate entities.",

            len(duplicate_map),

        )

        return result

    
    # =========================================================================
    # Update Relationship Names
    # =========================================================================

    def _update_relationship_names(
        self,
        document: OKFDocument,
        duplicate_map: Dict[str, str],
    ) -> None:
        """
        Replace duplicate entity names inside relationships.
        """

        if not duplicate_map:

            return

        for relationship in document.relationships:

            if relationship.source in duplicate_map:

                relationship.source = duplicate_map[
                    relationship.source
                ]

            if relationship.target in duplicate_map:

                relationship.target = duplicate_map[
                    relationship.target
                ]

    # =========================================================================
    # Update Reference Links
    # =========================================================================

    def _update_reference_links(
        self,
        document: OKFDocument,
        duplicate_map: Dict[str, str],
    ) -> None:
        """
        Update linked entity names inside references.
        """

        if not duplicate_map:

            return

        for reference in document.references:

            if hasattr(
                reference,
                "linked_entities",
            ):

                reference.linked_entities = [

                    duplicate_map.get(
                        entity,
                        entity,
                    )

                    for entity in reference.linked_entities

                ]

    # =========================================================================
    # Update Image Links
    # =========================================================================

    def _update_image_links(
        self,
        document: OKFDocument,
        duplicate_map: Dict[str, str],
    ) -> None:
        """
        Update linked entity names inside image annotations.
        """

        if not duplicate_map:

            return

        for image in document.images:

            if hasattr(
                image,
                "linked_entities",
            ):

                image.linked_entities = [

                    duplicate_map.get(
                        entity,
                        entity,
                    )

                    for entity in image.linked_entities

                ]

    # =========================================================================
    # Merge Entity Metadata
    # =========================================================================

    def merge_entity_metadata(
        self,
        primary: OKFEntity,
        duplicate: OKFEntity,
    ) -> None:
        """
        Merge useful metadata from a duplicate entity into
        the primary entity.
        """

        if hasattr(primary, "aliases") and hasattr(duplicate, "aliases"):

            primary.aliases.extend(

                alias

                for alias in duplicate.aliases

                if alias not in primary.aliases

            )

        if hasattr(primary, "metadata") and hasattr(duplicate, "metadata"):

            if primary.metadata is None:

                primary.metadata = {}

            if duplicate.metadata:

                primary.metadata.update(

                    duplicate.metadata

                )

        primary.confidence = max(

            primary.confidence,

            duplicate.confidence,

        )

    # =========================================================================
    # Relationship Linking
    # =========================================================================

    def link_relationships(
        self,
        document: OKFDocument,
    ) -> LinkResult:
        """
        Link relationships to normalized entities and
        remove duplicate relationships.
        """

        logger.info(
            "Linking relationships..."
        )

        result = LinkResult()

        linked_document = copy.deepcopy(
            document
        )

        unique_relationships: List[OKFRelationship] = []

        seen: Set[Tuple[str, RelationType, str]] = set()

        for relationship in linked_document.relationships:

            relationship.source = self.normalize_entity_name(
                relationship.source
            )

            relationship.target = self.normalize_entity_name(
                relationship.target
            )

            key = self._relationship_key(
                relationship
            )

            if (

                REMOVE_DUPLICATE_RELATIONSHIPS

                and

                key in seen

            ):

                continue

            seen.add(
                key
            )

            unique_relationships.append(
                relationship
            )

        linked_document.relationships = unique_relationships

        result.document = linked_document

        result.linked_relationships = len(
            unique_relationships
        )

        logger.info(

            "Linked %d relationships.",

            result.linked_relationships,

        )

        return result

    # =========================================================================
    # Entity Lookup
    # =========================================================================

    def build_entity_lookup(
        self,
        document: OKFDocument,
    ) -> Dict[str, OKFEntity]:
        """
        Build a lookup table for entities.
        """

        lookup: Dict[str, OKFEntity] = {}

        for entity in document.entities:

            lookup[

                self._normalize_name(

                    entity.name

                )

            ] = entity

        return lookup

    # =========================================================================
    # Validate Relationship Endpoints
    # =========================================================================

    def validate_relationship_links(
        self,
        document: OKFDocument,
    ) -> List[str]:
        """
        Ensure every relationship connects
        existing entities.
        """

        warnings: List[str] = []

        lookup = self.build_entity_lookup(
            document
        )

        for relationship in document.relationships:

            source = self._normalize_name(
                relationship.source
            )

            target = self._normalize_name(
                relationship.target
            )

            if source not in lookup:

                warnings.append(

                    f"Unknown source entity: "

                    f"{relationship.source}"

                )

            if target not in lookup:

                warnings.append(

                    f"Unknown target entity: "

                    f"{relationship.target}"

                )

        return warnings

    # =========================================================================
    # Remove Invalid Relationships
    # =========================================================================

    def remove_invalid_relationships(
        self,
        document: OKFDocument,
    ) -> int:
        """
        Remove relationships whose source or
        target entities do not exist.
        """

        lookup = self.build_entity_lookup(
            document
        )

        valid_relationships: List[OKFRelationship] = []

        removed = 0

        for relationship in document.relationships:

            source = self._normalize_name(
                relationship.source
            )

            target = self._normalize_name(
                relationship.target
            )

            if (

                source in lookup

                and

                target in lookup

            ):

                valid_relationships.append(
                    relationship
                )

            else:

                removed += 1

        document.relationships = valid_relationships

        return removed

    # =========================================================================
    # Relationship Adjacency
    # =========================================================================

    def build_adjacency(
        self,
        document: OKFDocument,
    ) -> Dict[str, List[OKFRelationship]]:
        """
        Build an adjacency list for graph traversal.
        """

        adjacency: Dict[
            str,
            List[OKFRelationship],
        ] = defaultdict(list)

        for relationship in document.relationships:

            adjacency[

                self._normalize_name(

                    relationship.source

                )

            ].append(

                relationship

            )

        return adjacency

    # =========================================================================
    # Reference Linking
    # =========================================================================

    def link_references(
        self,
        document: OKFDocument,
    ) -> LinkResult:
        """
        Link references with entities mentioned in them.
        """

        logger.info(
            "Linking references..."
        )

        result = LinkResult()

        linked_document = copy.deepcopy(
            document
        )

        if not LINK_REFERENCES:

            result.document = linked_document

            result.linked_references = len(
                linked_document.references
            )

            return result

        entity_lookup = self.build_entity_lookup(
            linked_document
        )

        linked = 0

        for reference in linked_document.references:

            linked += self.link_reference_entities(

                reference,

                entity_lookup,

            )

        result.document = linked_document

        result.linked_references = linked

        logger.info(

            "Linked %d reference entities.",

            linked,

        )

        return result

    # =========================================================================
    # Link Single Reference
    # =========================================================================

    def link_reference_entities(
        self,
        reference: Reference,
        entity_lookup: Dict[str, OKFEntity],
    ) -> int:
        """
        Link entities appearing inside one reference.
        """

        if not hasattr(

            reference,

            "linked_entities",

        ):

            return 0

        linked = 0

        updated_entities = []

        for entity_name in reference.linked_entities:

            normalized = self._normalize_name(

                entity_name

            )

            if normalized in entity_lookup:

                updated_entities.append(

                    entity_lookup[
                        normalized
                    ].name

                )

                linked += 1

            else:

                updated_entities.append(

                    entity_name

                )

        reference.linked_entities = updated_entities

        return linked

    # =========================================================================
    # Reference Index
    # =========================================================================

    def build_reference_index(
        self,
        document: OKFDocument,
    ) -> Dict[str, List[Reference]]:
        """
        Build an entity → references index.
        """

        index: Dict[
            str,
            List[Reference],
        ] = defaultdict(list)

        for reference in document.references:

            if not hasattr(

                reference,

                "linked_entities",

            ):

                continue

            for entity in reference.linked_entities:

                index[

                    self._normalize_name(

                        entity

                    )

                ].append(

                    reference

                )

        return index

    # =========================================================================
    # Reference Statistics
    # =========================================================================

    def count_reference_links(
        self,
        document: OKFDocument,
    ) -> int:
        """
        Count all entity-reference links.
        """

        count = 0

        for reference in document.references:

            if hasattr(

                reference,

                "linked_entities",

            ):

                count += len(

                    reference.linked_entities

                )

        return count

    # =========================================================================
    # Remove Broken Reference Links
    # =========================================================================

    def remove_invalid_reference_links(
        self,
        document: OKFDocument,
    ) -> int:
        """
        Remove reference links pointing to unknown entities.
        """

        lookup = self.build_entity_lookup(
            document
        )

        removed = 0

        for reference in document.references:

            if not hasattr(

                reference,

                "linked_entities",

            ):

                continue

            valid = []

            for entity in reference.linked_entities:

                normalized = self._normalize_name(

                    entity

                )

                if normalized in lookup:

                    valid.append(entity)

                else:

                    removed += 1

            reference.linked_entities = valid

        return removed

    # =========================================================================
    # Image Linking
    # =========================================================================

    def link_images(
        self,
        document: OKFDocument,
    ) -> LinkResult:
        """
        Link extracted images with graph entities.
        """

        logger.info(
            "Linking images..."
        )

        result = LinkResult()

        linked_document = copy.deepcopy(
            document
        )

        if not LINK_IMAGES:

            result.document = linked_document

            result.linked_images = len(
                linked_document.images
            )

            return result

        entity_lookup = self.build_entity_lookup(
            linked_document
        )

        linked = 0

        for image in linked_document.images:

            linked += self.link_image_entities(

                image,

                entity_lookup,

            )

        result.document = linked_document

        result.linked_images = linked

        logger.info(

            "Linked %d image entities.",

            linked,

        )

        return result

    # =========================================================================
    # Link Single Image
    # =========================================================================

    def link_image_entities(
        self,
        image: ImageReference,
        entity_lookup: Dict[str, OKFEntity],
    ) -> int:
        """
        Link entities associated with one image.
        """

        if not hasattr(

            image,

            "linked_entities",

        ):

            return 0

        linked = 0

        updated_entities = []

        for entity_name in image.linked_entities:

            normalized = self._normalize_name(

                entity_name

            )

            if normalized in entity_lookup:

                updated_entities.append(

                    entity_lookup[
                        normalized
                    ].name

                )

                linked += 1

            else:

                updated_entities.append(

                    entity_name

                )

        image.linked_entities = updated_entities

        return linked

    # =========================================================================
    # Image Index
    # =========================================================================

    def build_image_index(
        self,
        document: OKFDocument,
    ) -> Dict[str, List[ImageReference]]:
        """
        Build an entity → images index.
        """

        index: Dict[
            str,
            List[ImageReference],
        ] = defaultdict(list)

        for image in document.images:

            if not hasattr(

                image,

                "linked_entities",

            ):

                continue

            for entity in image.linked_entities:

                index[

                    self._normalize_name(

                        entity

                    )

                ].append(

                    image

                )

        return index

    # =========================================================================
    # Image Link Statistics
    # =========================================================================

    def count_image_links(
        self,
        document: OKFDocument,
    ) -> int:
        """
        Count total image-to-entity links.
        """

        count = 0

        for image in document.images:

            if hasattr(

                image,

                "linked_entities",

            ):

                count += len(

                    image.linked_entities

                )

        return count

    # =========================================================================
    # Remove Broken Image Links
    # =========================================================================

    def remove_invalid_image_links(
        self,
        document: OKFDocument,
    ) -> int:
        """
        Remove image links pointing to unknown entities.
        """

        lookup = self.build_entity_lookup(
            document
        )

        removed = 0

        for image in document.images:

            if not hasattr(

                image,

                "linked_entities",

            ):

                continue

            valid = []

            for entity in image.linked_entities:

                normalized = self._normalize_name(

                    entity

                )

                if normalized in lookup:

                    valid.append(
                        entity
                    )

                else:

                    removed += 1

            image.linked_entities = valid

        return removed

    # =========================================================================
    # Cross-Link Inference
    # =========================================================================

    def infer_cross_links(
        self,
        document: OKFDocument,
    ) -> LinkResult:
        """
        Infer additional relationships between entities.
        """

        logger.info(
            "Inferring cross-links..."
        )

        result = LinkResult()

        linked_document = copy.deepcopy(
            document
        )

        if not self.infer_relationships:

            result.document = linked_document

            return result

        inferred = self._infer_relationships(
            linked_document
        )

        linked_document.relationships.extend(
            inferred
        )

        result.document = linked_document

        result.inferred_relationships = len(
            inferred
        )

        logger.info(

            "Inferred %d relationships.",

            len(inferred),

        )

        return result

    # =========================================================================
    # Relationship Inference Engine
    # =========================================================================

    def _infer_relationships(
        self,
        document: OKFDocument,
    ) -> List[OKFRelationship]:
        """
        Infer additional graph relationships.
        """

        inferred: List[OKFRelationship] = []

        existing = {

            self._relationship_key(
                relationship
            )

            for relationship in document.relationships

        }

        entity_lookup = self.build_entity_lookup(
            document
        )

        adjacency = self.build_adjacency(
            document
        )

        for entity in document.entities:

            inferred.extend(

                self._infer_for_entity(

                    entity,

                    adjacency,

                    entity_lookup,

                    existing,

                )

            )

        return self.deduplicate_inferred_relationships(
            inferred
        )

    # =========================================================================
    # Infer Relationships for One Entity
    # =========================================================================

    def _infer_for_entity(
        self,
        entity: OKFEntity,
        adjacency: Dict[
            str,
            List[OKFRelationship],
        ],
        entity_lookup: Dict[
            str,
            OKFEntity,
        ],
        existing: Set[
            Tuple[
                str,
                RelationType,
                str,
            ]
        ],
    ) -> List[OKFRelationship]:
        """
        Infer relationships for one entity.
        """

        inferred = []

        key = self._normalize_name(
            entity.name
        )

        if key not in adjacency:

            return inferred

        for relationship in adjacency[key]:

            inferred.extend(

                self._infer_from_relationship(

                    relationship,

                    entity_lookup,

                    existing,

                )

            )

        return inferred

    # =========================================================================
    # Infer From Relationship
    # =========================================================================

    def _infer_from_relationship(
        self,
        relationship: OKFRelationship,
        entity_lookup: Dict[
            str,
            OKFEntity,
        ],
        existing: Set[
            Tuple[
                str,
                RelationType,
                str,
            ]
        ],
    ) -> List[OKFRelationship]:
        """
        Infer new relationships from an existing one.
        """

        inferred = []

        #
        # Example rule:
        #
        # Disease --HAS_SYMPTOM--> Symptom
        #
        # (future rules added here)
        #

        if (

            relationship.relation_type

            != RelationType.HAS_SYMPTOM

        ):

            return inferred

        return inferred

    # =========================================================================
    # Remove Duplicate Inferred Relationships
    # =========================================================================

    def deduplicate_inferred_relationships(
        self,
        relationships: List[
            OKFRelationship
        ],
    ) -> List[OKFRelationship]:
        """
        Remove duplicate inferred relationships.
        """

        unique = []

        seen = set()

        for relationship in relationships:

            key = self._relationship_key(
                relationship
            )

            if key in seen:

                continue

            seen.add(
                key
            )

            unique.append(
                relationship
            )

        return unique

    # =========================================================================
    # Graph Preparation
    # =========================================================================

    def prepare_graph(
        self,
        document: OKFDocument,
    ) -> LinkResult:
        """
        Prepare a linked document for graph storage.
        """

        logger.info(
            "Preparing graph..."
        )

        result = LinkResult()

        linked_document = copy.deepcopy(
            document
        )

        if not ENABLE_GRAPH_PREPARATION:

            result.document = linked_document

            return result

        self.prepare_entity_ids(
            linked_document
        )

        self.prepare_relationship_ids(
            linked_document
        )

        self.prepare_graph_metadata(
            linked_document
        )

        result.document = linked_document

        result.linked_entities = len(
            linked_document.entities
        )

        result.linked_relationships = len(
            linked_document.relationships
        )

        logger.info(
            "Graph preparation complete."
        )

        return result

    # =========================================================================
    # Entity IDs
    # =========================================================================

    def prepare_entity_ids(
        self,
        document: OKFDocument,
    ) -> None:
        """
        Ensure every entity has a graph identifier.
        """

        for entity in document.entities:

            if not hasattr(
                entity,
                "graph_id",
            ):

                continue

            if entity.graph_id:

                continue

            entity.graph_id = (

                self._normalize_name(
                    entity.name
                )

                .replace(
                    " ",
                    "_",
                )

            )

    # =========================================================================
    # Relationship IDs
    # =========================================================================

    def prepare_relationship_ids(
        self,
        document: OKFDocument,
    ) -> None:
        """
        Ensure every relationship has a graph identifier.
        """

        for relationship in document.relationships:

            if not hasattr(
                relationship,
                "graph_id",
            ):

                continue

            if relationship.graph_id:

                continue

            relationship.graph_id = (

                f"{self._normalize_name(relationship.source)}"

                "_"

                f"{relationship.relation_type.name}"

                "_"

                f"{self._normalize_name(relationship.target)}"

            ).replace(
                " ",
                "_",
            )

    # =========================================================================
    # Graph Metadata
    # =========================================================================

    def prepare_graph_metadata(
        self,
        document: OKFDocument,
    ) -> None:
        """
        Populate graph-level metadata.
        """

        if document.metadata is None:

            return

        statistics = {

            "entities": len(
                document.entities
            ),

            "relationships": len(
                document.relationships
            ),

            "references": len(
                document.references
            ),

            "images": len(
                document.images
            ),

        }

        if hasattr(
            document.metadata,
            "statistics",
        ):

            document.metadata.statistics.update(
                statistics
            )

    # =========================================================================
    # Entity Index
    # =========================================================================

    def build_entity_index(
        self,
        document: OKFDocument,
    ) -> Dict[str, OKFEntity]:
        """
        Build a graph entity index.
        """

        index: Dict[
            str,
            OKFEntity,
        ] = {}

        for entity in document.entities:

            index[
                self._normalize_name(
                    entity.name
                )
            ] = entity

        return index

    # =========================================================================
    # Relationship Index
    # =========================================================================

    def build_relationship_index(
        self,
        document: OKFDocument,
    ) -> Dict[
        Tuple[
            str,
            RelationType,
            str,
        ],
        OKFRelationship,
    ]:
        """
        Build a relationship lookup index.
        """

        index = {}

        for relationship in document.relationships:

            index[
                self._relationship_key(
                    relationship
                )
            ] = relationship

        return index

    # =========================================================================
    # Main Linking Pipeline
    # =========================================================================

    def link(
        self,
        document: OKFDocument,
    ) -> LinkResult:
        """
        Execute the complete knowledge linking pipeline.

        Parameters
        ----------
        document : OKFDocument

        Returns
        -------
        LinkResult
        """

        logger.info("=" * 80)
        logger.info("Starting Knowledge Linking Pipeline")
        logger.info("=" * 80)

        result = LinkResult()

        try:

            if document is None:

                result.add_error(
                    "Input document is None."
                )

                return result

            #
            # Work on a copy
            #

            linked_document = copy.deepcopy(
                document
            )

            #
            # -------------------------------------------------------------
            # Entity Normalization
            # -------------------------------------------------------------
            #

            normalization = self.normalize_entities(
                linked_document
            )

            linked_document = normalization.document

            result.linked_entities = (
                normalization.linked_entities
            )

            result.warnings.extend(
                normalization.warnings
            )

            result.errors.extend(
                normalization.errors
            )

            #
            # Normalize relationship endpoints
            #

            self.normalize_relationships(
                linked_document
            )

            self.normalize_reference_links(
                linked_document
            )

            self.normalize_image_links(
                linked_document
            )

            #
            # -------------------------------------------------------------
            # Entity Deduplication
            # -------------------------------------------------------------
            #

            deduplication = self.deduplicate_entities(
                linked_document
            )

            linked_document = deduplication.document

            result.linked_entities = (
                deduplication.linked_entities
            )

            result.warnings.extend(
                deduplication.warnings
            )

            result.errors.extend(
                deduplication.errors
            )

            #
            # -------------------------------------------------------------
            # Relationship Linking
            # -------------------------------------------------------------
            #

            relationship_result = self.link_relationships(
                linked_document
            )

            linked_document = relationship_result.document

            result.linked_relationships = (
                relationship_result.linked_relationships
            )

            result.warnings.extend(
                relationship_result.warnings
            )

            result.errors.extend(
                relationship_result.errors
            )

            #
            # Remove invalid relationships
            #

            removed = self.remove_invalid_relationships(
                linked_document
            )

            if removed:

                result.add_warning(

                    f"Removed {removed} invalid relationships."

                )

            #
            # -------------------------------------------------------------
            # Reference Linking
            # -------------------------------------------------------------
            #

            reference_result = self.link_references(
                linked_document
            )

            linked_document = reference_result.document

            result.linked_references = (
                reference_result.linked_references
            )

            result.warnings.extend(
                reference_result.warnings
            )

            result.errors.extend(
                reference_result.errors
            )

            #
            # -------------------------------------------------------------
            # Image Linking
            # -------------------------------------------------------------
            #

            image_result = self.link_images(
                linked_document
            )

            linked_document = image_result.document

            result.linked_images = (
                image_result.linked_images
            )

            result.warnings.extend(
                image_result.warnings
            )

            result.errors.extend(
                image_result.errors
            )

            #
            # -------------------------------------------------------------
            # Cross-Link Inference
            # -------------------------------------------------------------
            #

            inference_result = self.infer_cross_links(
                linked_document
            )

            linked_document = inference_result.document

            result.inferred_relationships = (
                inference_result.inferred_relationships
            )

            result.warnings.extend(
                inference_result.warnings
            )

            result.errors.extend(
                inference_result.errors
            )

            #
            # -------------------------------------------------------------
            # Graph Preparation
            # -------------------------------------------------------------
            #

            graph_result = self.prepare_graph(
                linked_document
            )

            linked_document = graph_result.document

            #
            # Runtime statistics
            #

            self.documents_linked += 1

            self.entities_processed += len(
                linked_document.entities
            )

            self.relationships_processed += len(
                linked_document.relationships
            )

            self.references_processed += len(
                linked_document.references
            )

            self.images_processed += len(
                linked_document.images
            )

            #
            # Metadata
            #

            result.update_metadata(

                "entities",

                len(linked_document.entities),

            )

            result.update_metadata(

                "relationships",

                len(linked_document.relationships),

            )

            result.update_metadata(

                "references",

                len(linked_document.references),

            )

            result.update_metadata(

                "images",

                len(linked_document.images),

            )

            #
            # Confidence
            #

            result.confidence = DEFAULT_CONFIDENCE

            result.document = linked_document

            logger.info(
                "Knowledge linking completed successfully."
            )

            return result

        except Exception as exc:

            logger.exception(
                "Knowledge linking failed: %s",
                exc,
            )

            result.add_error(
                str(exc)
            )

            result.confidence = 0.0

            return result

    # =========================================================================
    # Runtime Statistics
    # =========================================================================

    def runtime_statistics(
        self,
    ) -> Dict[str, Any]:
        """
        Return linker runtime statistics.
        """

        return {

            "documents_linked": self.documents_linked,

            "entities_processed": self.entities_processed,

            "relationships_processed": self.relationships_processed,

            "references_processed": self.references_processed,

            "images_processed": self.images_processed,

            "normalize_names": self.normalize_names,

            "remove_duplicates": self.remove_duplicates,

            "infer_relationships": self.infer_relationships,

        }

    # =========================================================================
    # Reset Runtime Statistics
    # =========================================================================

    def reset_statistics(
        self,
    ) -> None:
        """
        Reset runtime statistics.
        """

        self.documents_linked = 0

        self.entities_processed = 0

        self.relationships_processed = 0

        self.references_processed = 0

        self.images_processed = 0

        logger.info(
            "Knowledge linker statistics reset."
        )

    # =========================================================================
    # Linking Summary
    # =========================================================================

    @staticmethod
    def linking_summary(
        result: LinkResult,
    ) -> Dict[str, Any]:
        """
        Generate a summary of the linking result.
        """

        return {

            "entities": result.linked_entities,

            "relationships": result.linked_relationships,

            "references": result.linked_references,

            "images": result.linked_images,

            "inferred_relationships": result.inferred_relationships,

            "warnings": len(result.warnings),

            "errors": len(result.errors),

            "confidence": result.confidence,

        }

    # =========================================================================
    # Print Summary
    # =========================================================================

    @staticmethod
    def print_summary(
        result: LinkResult,
    ) -> None:
        """
        Print a summary of the linking process.
        """

        logger.info("=" * 60)

        logger.info("Knowledge Linking Summary")

        logger.info("=" * 60)

        logger.info(

            "Entities               : %d",

            result.linked_entities,

        )

        logger.info(

            "Relationships          : %d",

            result.linked_relationships,

        )

        logger.info(

            "References             : %d",

            result.linked_references,

        )

        logger.info(

            "Images                 : %d",

            result.linked_images,

        )

        logger.info(

            "Inferred Relationships : %d",

            result.inferred_relationships,

        )

        logger.info(

            "Confidence             : %.2f",

            result.confidence,

        )

        logger.info(

            "Warnings               : %d",

            len(result.warnings),

        )

        logger.info(

            "Errors                 : %d",

            len(result.errors),

        )

        logger.info("=" * 60)

    # =========================================================================
    # Export Summary
    # =========================================================================

    @staticmethod
    def export_summary(
        result: LinkResult,
    ) -> Dict[str, Any]:
        """
        Export the linking summary.
        """

        return {

            "linked_entities": result.linked_entities,

            "linked_relationships": result.linked_relationships,

            "linked_references": result.linked_references,

            "linked_images": result.linked_images,

            "inferred_relationships": result.inferred_relationships,

            "confidence": result.confidence,

            "warnings": result.warnings,

            "errors": result.errors,

            "metadata": result.metadata,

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

            f"documents_linked={self.documents_linked}, "

            f"entities_processed={self.entities_processed}, "

            f"relationships_processed={self.relationships_processed}, "

            f"references_processed={self.references_processed}, "

            f"images_processed={self.images_processed})"

        )

    def __str__(
        self,
    ) -> str:
        """
        Human-readable representation.
        """

        return (

            f"KnowledgeLinker - "

            f"Documents: {self.documents_linked}, "

            f"Entities: {self.entities_processed}, "

            f"Relationships: {self.relationships_processed}, "

            f"References: {self.references_processed}, "

            f"Images: {self.images_processed}"

        )


# =============================================================================
# Public Exports
# =============================================================================

__all__ = [

    "KnowledgeLinker",

    "LinkResult",

]
