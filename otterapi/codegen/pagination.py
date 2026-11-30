"""Pagination utilities for OtterAPI code generation.

This module provides utilities for:
- Generating the _pagination.py utility file for runtime pagination
- Determining pagination configuration for endpoints
- Building paginated endpoint functions
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from upath import UPath

from otterapi.config import PaginationStyle

if TYPE_CHECKING:
    from otterapi.config import PaginationConfig

__all__ = [
    'PaginationMethodConfig',
    'generate_pagination_module',
    'get_pagination_config_for_endpoint',
    'endpoint_is_paginated',
]


# =============================================================================
# Pagination Module Generation
# =============================================================================


def generate_pagination_module(output_dir: Path | UPath) -> Path | UPath:
    """Write ``_pagination.py`` into *output_dir* and return the written path."""
    from otterapi.codegen._features import PaginationFeature

    return PaginationFeature().write(output_dir)


# =============================================================================
# Pagination Configuration
# =============================================================================


@dataclass
class PaginationMethodConfig:
    """Configuration for pagination method generation.

    Attributes:
        style: The pagination style to use.
        offset_param: Name of offset parameter (for offset style).
        limit_param: Name of limit parameter.
        cursor_param: Name of cursor parameter (for cursor style).
        page_param: Name of page parameter (for page style).
        per_page_param: Name of per_page parameter (for page style).
        data_path: JSON path to items array in response.
        total_path: JSON path to total count in response.
        next_cursor_path: JSON path to next cursor in response.
        total_pages_path: JSON path to total pages in response.
        default_page_size: Default page size.
        max_page_size: Maximum page size.
    """

    style: PaginationStyle = PaginationStyle.OFFSET
    offset_param: str = 'offset'
    limit_param: str = 'limit'
    cursor_param: str = 'cursor'
    page_param: str = 'page'
    per_page_param: str = 'per_page'
    data_path: str | None = None
    total_path: str | None = None
    next_cursor_path: str | None = None
    total_pages_path: str | None = None
    default_page_size: int = 100
    max_page_size: int | None = None
    send_page_size: bool = True
    cursor_location: str = 'query'
    limit_location: str = 'query'
    next_cursor_from: str = 'response'
    next_cursor_item_path: str = 'cursor'

    def __post_init__(self) -> None:
        if not isinstance(self.style, PaginationStyle):
            self.style = PaginationStyle(self.style)


def endpoint_is_paginated(
    endpoint_name: str,
    pagination_config: 'PaginationConfig',
    endpoint_parameters: list | None = None,
) -> bool:
    """Check if an endpoint is configured for pagination.

    Args:
        endpoint_name: The name of the endpoint function.
        pagination_config: The global pagination configuration.
        endpoint_parameters: Optional list of endpoint parameters for auto-detection.

    Returns:
        True if the endpoint should have pagination methods generated.
    """
    if not pagination_config.enabled:
        return False

    should_generate, _ = pagination_config.should_generate_for_endpoint(
        endpoint_name, endpoint_parameters
    )
    return should_generate


def get_pagination_config_for_endpoint(
    endpoint_name: str,
    pagination_config: 'PaginationConfig',
    endpoint_parameters: list | None = None,
) -> PaginationMethodConfig | None:
    """Get the pagination method configuration for an endpoint.

    Args:
        endpoint_name: The name of the endpoint function.
        pagination_config: The global pagination configuration.
        endpoint_parameters: Optional list of endpoint parameters for auto-detection.

    Returns:
        PaginationMethodConfig if pagination is configured, None otherwise.
    """
    if not pagination_config.enabled:
        return None

    should_generate, resolved = pagination_config.should_generate_for_endpoint(
        endpoint_name, endpoint_parameters
    )

    if not should_generate or resolved is None:
        return None

    return PaginationMethodConfig(**resolved.model_dump())
