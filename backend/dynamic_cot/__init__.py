"""Dynamic Chain-of-Thought decision tree for potato leaf-based diseases.

Pipeline (matches the flowchart):
  1 wilting -> 2 growth -> 3 route -> 4 help popups (attached to 1-3)
  -> 5 optional image -> 6 plant parts -> 7 dynamic questions -> 8 final result
"""
from .knowledge_base import KnowledgeBase
from .engine import DynamicCOTEngine

__all__ = ["KnowledgeBase", "DynamicCOTEngine"]
