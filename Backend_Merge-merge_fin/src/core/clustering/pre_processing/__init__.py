"""pre_processing package public API.

This module re-exports the commonly used functions from the submodules
so callers can do::

    from pre_processing import get_embedding, get_vector_quy_mo

or::

    from pre_processing import build_tree, attach_embeddings

The goal is to provide a small, stable surface for downstream code/tests.
"""

from .build_names import (
    build_tree,
    attach_embeddings,
    parse_embedding_line,
    parse_line,
    main as build_names_main,
)

from .company_matching import (
    choose_sector_column,
    match_with_letter_prefix_adj,
    match_numeric_with_adjacency,
    main as match_companies,
)

from .get_base_data import (
    get_embedding,
    get_vector_quy_mo,
    get_ma_nganh,
)

__all__ = [
    # build_names
    "build_tree",
    "attach_embeddings",
    "parse_embedding_line",
    "parse_line",
    "build_names_main",
    # company_matching
    "choose_sector_column",
    "match_with_letter_prefix_adj",
    "match_numeric_with_adjacency",
    "match_companies",
    # get_base_data
    "get_embedding",
    "get_vector_quy_mo",
    "get_ma_nganh",
]
