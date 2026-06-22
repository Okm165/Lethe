"""Lethe search package — embedding-driven web research engine.

External interface:
    ResearchEngine — zero-LLM coordinator (discovery, streaming, convergence).
    BoundedCrawlProvider — CloakBrowser content fetch orchestrator.
    SearXNGProvider — metasearch URL discovery.
"""

from __future__ import annotations

from lethe.search.engine import ResearchEngine
from lethe.search.fetch import BoundedCrawlProvider
from lethe.search.provider import SearXNGProvider

__all__ = [
    "BoundedCrawlProvider",
    "ResearchEngine",
    "SearXNGProvider",
]
