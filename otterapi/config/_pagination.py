"""Pagination configuration models for OtterAPI."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

_JSON_PATH_DESCRIPTION = 'JSON path to extract data from response.'
_PER_ENDPOINT_OVERRIDES_DESCRIPTION = 'Per-endpoint configuration overrides.'


class PaginationStyle(StrEnum):
    """Style of pagination used by an API endpoint."""

    OFFSET = 'offset'  # Offset/limit based pagination
    CURSOR = 'cursor'  # Cursor-based pagination
    PAGE = 'page'  # Page number based pagination


def _pagination_style(value: Any) -> Any:
    """``PaginationStyle`` for a style name, with a readable error for others."""
    if not isinstance(value, str):
        return value
    try:
        return PaginationStyle(value.lower())
    except ValueError:
        choices = ', '.join(style.value for style in PaginationStyle)
        raise ValueError(
            f'unsupported pagination style {value!r}; expected one of {choices}'
        ) from None


class EndpointPaginationConfig(BaseModel):
    """Per-endpoint pagination configuration.

    Allows configuring pagination behavior for specific endpoints.
    """

    enabled: bool | None = Field(
        default=None,
        description='Override whether to generate pagination methods.',
    )

    style: PaginationStyle | Literal['offset', 'cursor', 'page'] | None = Field(
        default=None,
        description='Pagination style for this endpoint.',
    )

    # Parameter mappings
    offset_param: str | None = Field(
        default=None,
        description='Name of offset parameter.',
    )

    limit_param: str | None = Field(
        default=None,
        description='Name of limit parameter.',
    )

    cursor_param: str | None = Field(
        default=None,
        description='Name of cursor parameter.',
    )

    page_param: str | None = Field(
        default=None,
        description='Name of page parameter.',
    )

    per_page_param: str | None = Field(
        default=None,
        description='Name of per_page parameter.',
    )

    # Response mappings
    data_path: str | None = Field(
        default=None,
        description='JSON path to items array in response.',
    )

    total_path: str | None = Field(
        default=None,
        description='JSON path to total count in response.',
    )

    next_cursor_path: str | None = Field(
        default=None,
        description='JSON path to next cursor in response.',
    )

    total_pages_path: str | None = Field(
        default=None,
        description='JSON path to total pages in response.',
    )

    # Limits
    default_page_size: int | None = Field(
        default=None,
        description='Default page size for this endpoint.',
    )

    max_page_size: int | None = Field(
        default=None,
        description='Maximum page size for this endpoint.',
    )

    send_page_size: bool | None = Field(
        default=None,
        description=(
            'Whether to send the page-size query parameter (limit / per_page). '
            'Set false for cursor APIs that have no page-size parameter so the '
            'generated client stops sending an unwanted limit param. Only honored '
            'for cursor style; offset/page styles always send it.'
        ),
    )

    cursor_location: Literal['query', 'body'] | None = Field(
        default=None,
        description=(
            'Where to send the position parameter (offset, cursor or page): the '
            "query string ('query', the default) or a field of the JSON request "
            "body ('body'), for POST endpoints that page through their body."
        ),
    )

    limit_location: Literal['query', 'body'] | None = Field(
        default=None,
        description=(
            'Where to send the page-size parameter. Defaults to cursor_location.'
        ),
    )

    next_cursor_from: Literal['response', 'last_item'] | None = Field(
        default=None,
        description=(
            "Where the next cursor comes from (cursor style): 'response' reads "
            "next_cursor_path from the page (the default); 'last_item' reads "
            'next_cursor_item_path from the last item on the page, for APIs '
            "that expect the last row's cursor back as the next 'after'."
        ),
    )

    next_cursor_item_path: str | None = Field(
        default=None,
        description=(
            'With next_cursor_from: last_item, the path of the cursor on an item '
            "(default 'cursor')."
        ),
    )

    model_config = {'extra': 'forbid'}

    @field_validator('style', mode='before')
    @classmethod
    def normalize_style(cls, v: Any) -> PaginationStyle | None:
        """Convert string style to enum."""
        if v is None:
            return None
        return _pagination_style(v)


class PaginationConfig(BaseModel):
    """Global pagination configuration.

    When enabled, generates pagination methods for configured endpoints.
    """

    enabled: bool = Field(
        default=False,
        description='Enable pagination method generation.',
    )

    auto_detect: bool = Field(
        default=True,
        description=(
            'Automatically detect and enable pagination for endpoints '
            'that have pagination parameters (offset/limit, cursor, page/per_page). '
            'When enabled, endpoints with matching parameters will automatically '
            'get pagination methods generated without explicit configuration.'
        ),
    )

    default_style: PaginationStyle | Literal['offset', 'cursor', 'page'] = Field(
        default=PaginationStyle.OFFSET,
        description='Default pagination style when not explicitly configured.',
    )

    default_page_size: int = Field(
        default=100,
        description='Default page size for iteration.',
    )

    default_data_path: str | None = Field(
        default=None,
        description='Default JSON path to items array.',
    )

    default_total_path: str | None = Field(
        default=None,
        description=(
            'Default JSON path to total count in response. Ignored for '
            'endpoints whose response has no such field.'
        ),
    )

    # Default parameter names
    default_offset_param: str = Field(
        default='offset',
        description='Default name of offset parameter.',
    )

    default_limit_param: str = Field(
        default='limit',
        description='Default name of limit parameter.',
    )

    default_cursor_param: str = Field(
        default='cursor',
        description='Default name of cursor parameter.',
    )

    default_page_param: str = Field(
        default='page',
        description='Default name of page parameter.',
    )

    default_per_page_param: str = Field(
        default='per_page',
        description='Default name of per_page parameter.',
    )

    default_send_page_size: bool = Field(
        default=True,
        description=(
            'Default for whether to send the page-size query parameter '
            '(limit / per_page). Only honored for cursor style.'
        ),
    )

    page_variants: bool = Field(
        default=True,
        description=(
            'Also generate <name>_page (one page object: items, total, next '
            'cursor/offset/page and the response envelope) and <name>_pages '
            '(an iterator of page objects) for every paginated endpoint.'
        ),
    )

    # Per-endpoint configuration
    endpoints: dict[str, EndpointPaginationConfig] = Field(
        default_factory=dict,
        description='Per-endpoint pagination configuration.',
    )

    model_config = {'extra': 'forbid'}

    @field_validator('default_style', mode='before')
    @classmethod
    def normalize_default_style(cls, v: Any) -> PaginationStyle:
        """Convert string style to enum."""
        return _pagination_style(v)

    def _auto_detect_pagination(
        self, endpoint_parameters: list | None
    ) -> tuple[bool, ResolvedPaginationConfig | None]:
        """Detect pagination style from endpoint parameters and resolve via defaults."""
        if not self.auto_detect or endpoint_parameters is None:
            return False, None

        detected_style = self._detect_pagination_style(endpoint_parameters)
        if detected_style is None:
            return False, None

        resolved = ResolvedPaginationConfig(
            style=detected_style,
            offset_param=self.default_offset_param,
            limit_param=self.default_limit_param,
            cursor_param=self.default_cursor_param,
            page_param=self.default_page_param,
            per_page_param=self.default_per_page_param,
            data_path=self.default_data_path,
            total_path=self.default_total_path,
            next_cursor_path=None,
            total_pages_path=None,
            default_page_size=self.default_page_size,
            max_page_size=None,
            send_page_size=self.default_send_page_size,
        )
        return True, resolved

    def _resolve_explicit_pagination(
        self, endpoint_config: EndpointPaginationConfig
    ) -> tuple[bool, ResolvedPaginationConfig | None]:
        """Resolve an endpoint-specific pagination config, falling back to defaults."""
        if endpoint_config.enabled is False:
            return False, None

        style = endpoint_config.style or self.default_style
        if isinstance(style, str):
            style = PaginationStyle(style.lower())

        resolved = ResolvedPaginationConfig(
            style=style,
            offset_param=endpoint_config.offset_param or self.default_offset_param,
            limit_param=endpoint_config.limit_param or self.default_limit_param,
            cursor_param=endpoint_config.cursor_param or self.default_cursor_param,
            page_param=endpoint_config.page_param or self.default_page_param,
            per_page_param=endpoint_config.per_page_param
            or self.default_per_page_param,
            data_path=endpoint_config.data_path or self.default_data_path,
            total_path=endpoint_config.total_path or self.default_total_path,
            next_cursor_path=endpoint_config.next_cursor_path,
            total_pages_path=endpoint_config.total_pages_path,
            default_page_size=endpoint_config.default_page_size
            or self.default_page_size,
            max_page_size=endpoint_config.max_page_size,
            send_page_size=(
                endpoint_config.send_page_size
                if endpoint_config.send_page_size is not None
                else self.default_send_page_size
            ),
            cursor_location=endpoint_config.cursor_location or 'query',
            limit_location=(
                endpoint_config.limit_location
                or endpoint_config.cursor_location
                or 'query'
            ),
            next_cursor_from=endpoint_config.next_cursor_from or 'response',
            next_cursor_item_path=endpoint_config.next_cursor_item_path or 'cursor',
        )
        return True, resolved

    def should_generate_for_endpoint(
        self,
        endpoint_name: str,
        endpoint_parameters: list | None = None,
    ) -> tuple[bool, ResolvedPaginationConfig | None]:
        """Determine if pagination methods should be generated for an endpoint.

        Args:
            endpoint_name: The name of the endpoint function.
            endpoint_parameters: Optional list of endpoint parameters for auto-detection.

        Returns:
            A tuple of (should_generate, resolved_config) indicating
            whether to generate and the resolved configuration.
        """
        if not self.enabled:
            return False, None

        endpoint_config = self.endpoints.get(endpoint_name)
        if endpoint_config is None:
            return self._auto_detect_pagination(endpoint_parameters)

        return self._resolve_explicit_pagination(endpoint_config)

    def _detect_pagination_style(self, parameters: list) -> PaginationStyle | None:
        """Detect pagination style based on endpoint parameters.

        Args:
            parameters: List of endpoint parameter objects.

        Returns:
            Detected PaginationStyle or None if no pagination detected.
        """
        param_names = {p.name for p in parameters if hasattr(p, 'name')}

        # Check for offset-based pagination (offset + limit)
        if (
            self.default_offset_param in param_names
            and self.default_limit_param in param_names
        ):
            return PaginationStyle.OFFSET

        # Check for cursor-based pagination (cursor + limit)
        if (
            self.default_cursor_param in param_names
            and self.default_limit_param in param_names
        ):
            return PaginationStyle.CURSOR

        # Check for page-based pagination (page + per_page)
        if (
            self.default_page_param in param_names
            and self.default_per_page_param in param_names
        ):
            return PaginationStyle.PAGE

        return None


class ResolvedPaginationConfig(BaseModel):
    """Resolved pagination configuration with all defaults applied.

    This is the configuration used during code generation after
    merging endpoint-specific config with global defaults.
    """

    style: PaginationStyle
    offset_param: str
    limit_param: str
    cursor_param: str
    page_param: str
    per_page_param: str
    data_path: str | None
    total_path: str | None
    next_cursor_path: str | None
    total_pages_path: str | None
    default_page_size: int
    max_page_size: int | None
    send_page_size: bool = True
    cursor_location: Literal['query', 'body'] = 'query'
    limit_location: Literal['query', 'body'] = 'query'
    next_cursor_from: Literal['response', 'last_item'] = 'response'
    next_cursor_item_path: str = 'cursor'

    model_config = {'extra': 'forbid'}
