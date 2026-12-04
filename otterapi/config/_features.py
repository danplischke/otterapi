"""Feature configuration models (DataFrame, export, unwrap, request body, auth)."""

from __future__ import annotations

import fnmatch
from typing import Literal, cast

from pydantic import BaseModel, Field

_JSON_PATH_DESCRIPTION = 'JSON path to extract data from response.'
_PER_ENDPOINT_OVERRIDES_DESCRIPTION = 'Per-endpoint configuration overrides.'


class EndpointDataFrameConfig(BaseModel):
    """Per-endpoint DataFrame configuration.

    Allows overriding the default DataFrame settings for specific endpoints.
    """

    enabled: bool | None = Field(
        default=None,
        description='Override whether to generate DataFrame methods.',
    )

    path: str | None = Field(
        default=None,
        description=_JSON_PATH_DESCRIPTION,
    )

    pandas: bool | None = Field(
        default=None,
        description='Override whether to generate _df method (pandas).',
    )

    polars: bool | None = Field(
        default=None,
        description='Override whether to generate _pl method (polars).',
    )

    model_config = {'extra': 'forbid'}


class DataFrameConfig(BaseModel):
    """Configuration for DataFrame conversion methods.

    When enabled, generates additional endpoint methods that return
    pandas DataFrames (_df suffix) and/or polars DataFrames (_pl suffix).
    """

    enabled: bool = Field(
        default=False,
        description='Enable DataFrame method generation.',
    )

    pandas: bool = Field(
        default=True,
        description='Generate _df methods (pandas DataFrames).',
    )

    polars: bool = Field(
        default=False,
        description='Generate _pl methods (polars DataFrames).',
    )

    default_path: str | None = Field(
        default=None,
        description='Default JSON path for extracting list data.',
    )

    include_all: bool = Field(
        default=True,
        description='Generate DataFrame methods for all list-returning endpoints.',
    )

    endpoints: dict[str, EndpointDataFrameConfig] = Field(
        default_factory=dict,
        description=_PER_ENDPOINT_OVERRIDES_DESCRIPTION,
    )

    model_config = {'extra': 'forbid'}

    def _resolve_endpoint_dataframe_config(
        self,
        endpoint_config: EndpointDataFrameConfig,
        returns_list: bool,
    ) -> tuple[bool, bool, str | None]:
        """Resolve generation flags/path for an endpoint with explicit DataFrame config."""
        if endpoint_config.enabled is False:
            return False, False, None

        gen_pandas = (
            endpoint_config.pandas
            if endpoint_config.pandas is not None
            else self.pandas
        )
        gen_polars = (
            endpoint_config.polars
            if endpoint_config.polars is not None
            else self.polars
        )
        path = (
            endpoint_config.path
            if endpoint_config.path is not None
            else self.default_path
        )

        # If endpoint is explicitly enabled, generate regardless of return type
        if endpoint_config.enabled is True:
            return gen_pandas, gen_polars, path

        # Otherwise, respect include_all and returns_list
        if self.include_all and returns_list:
            return gen_pandas, gen_polars, path

        return False, False, None

    def should_generate_for_endpoint(
        self,
        endpoint_name: str,
        returns_list: bool = True,
    ) -> tuple[bool, bool, str | None]:
        """Determine if DataFrame methods should be generated for an endpoint.

        Args:
            endpoint_name: The name of the endpoint function.
            returns_list: Whether the endpoint returns a list type.

        Returns:
            A tuple of (generate_pandas, generate_polars, path) indicating
            which methods to generate and what path to use.
        """
        if not self.enabled:
            return False, False, None

        endpoint_config = self.endpoints.get(endpoint_name)
        if endpoint_config is not None:
            return self._resolve_endpoint_dataframe_config(
                endpoint_config, returns_list
            )

        if not self.include_all or not returns_list:
            return False, False, None

        return self.pandas, self.polars, self.default_path

    def has_explicit_path(self, endpoint_name: str) -> bool:
        """Whether ``endpoint_name`` sets its own ``path``."""
        endpoint_config = self.endpoints.get(endpoint_name)
        return endpoint_config is not None and endpoint_config.path is not None


ExportFormat = Literal['csv', 'tsv', 'jsonl', 'parquet']


class EndpointExportConfig(BaseModel):
    """Per-endpoint file export configuration.

    Allows overriding the default export settings for specific endpoints.
    """

    enabled: bool | None = Field(
        default=None,
        description='Override whether to generate export helpers for this endpoint.',
    )

    path: str | None = Field(
        default=None,
        description=_JSON_PATH_DESCRIPTION,
    )

    formats: list[ExportFormat] | None = Field(
        default=None,
        description='Override which formats this endpoint should support.',
    )

    model_config = {'extra': 'forbid'}


class ExportConfig(BaseModel):
    """Configuration for tabular file export helpers.

    When enabled, a runtime ``_export.py`` utility module is generated in the
    output directory with streaming writers (CSV, TSV, JSONL, Parquet) that
    take an iterable of Pydantic models (or dicts) and write them to disk or
    cloud storage via ``UPath``. Parquet support requires ``pyarrow`` which
    is exposed via the ``otterapi[parquet]`` optional extra.
    """

    enabled: bool = Field(
        default=False,
        description='Enable export helper generation.',
    )

    formats: list[ExportFormat] = Field(
        default_factory=lambda: cast('list[ExportFormat]', ['csv', 'jsonl']),
        description='Default formats supported by generated helpers.',
    )

    default_path: str | None = Field(
        default=None,
        description='Default JSON path for extracting list data from responses.',
    )

    include_all: bool = Field(
        default=True,
        description='Generate export helpers for all list-returning endpoints.',
    )

    batch_size: int = Field(
        default=1000,
        ge=1,
        description='Default batch size used when streaming pages to disk.',
    )

    endpoints: dict[str, EndpointExportConfig] = Field(
        default_factory=dict,
        description=_PER_ENDPOINT_OVERRIDES_DESCRIPTION,
    )

    model_config = {'extra': 'forbid'}

    def should_generate_for_endpoint(
        self,
        endpoint_name: str,
        returns_list: bool = True,
    ) -> tuple[bool, list[ExportFormat], str | None]:
        """Determine if export helpers should be generated for an endpoint.

        Args:
            endpoint_name: The name of the endpoint function.
            returns_list: Whether the endpoint returns a list type.

        Returns:
            Tuple of (should_generate, formats, path). When should_generate is
            False, formats is empty and path is None.
        """
        if not self.enabled:
            return False, [], None

        endpoint_config = self.endpoints.get(endpoint_name)

        if endpoint_config is not None:
            if endpoint_config.enabled is False:
                return False, [], None

            formats = (
                endpoint_config.formats
                if endpoint_config.formats is not None
                else list(self.formats)
            )
            path = (
                endpoint_config.path
                if endpoint_config.path is not None
                else self.default_path
            )

            if endpoint_config.enabled is True:
                return True, formats, path

            if self.include_all and returns_list:
                return True, formats, path

            return False, [], None

        if not self.include_all or not returns_list:
            return False, [], None

        return True, list(self.formats), self.default_path


class EndpointResponseUnwrapConfig(BaseModel):
    """Per-endpoint response unwrap configuration.

    Allows overriding the default response unwrap settings for specific endpoints.
    """

    enabled: bool | None = Field(
        default=None,
        description='Override whether to unwrap response for this endpoint.',
    )

    data_path: str | None = Field(
        default=None,
        description=_JSON_PATH_DESCRIPTION,
    )

    model_config = {'extra': 'forbid'}


class EndpointRequestBodyConfig(BaseModel):
    """Per-path request body overrides.

    Every field defaults to ``None``, meaning "inherit the document setting".
    """

    exclude_unset: bool | None = Field(
        default=None,
        description='Override whether unset fields are dropped from the body.',
    )

    flatten: bool | None = Field(
        default=None,
        description='Override whether the body is spread into parameters.',
    )

    model_config = {'extra': 'forbid'}


class ResolvedRequestBodyConfig(BaseModel):
    """A document's request-body settings after per-path overrides are applied."""

    exclude_unset: bool
    flatten: bool

    model_config = {'extra': 'forbid'}


class RequestBodyConfig(BaseModel):
    """Configuration for how request bodies are serialized."""

    exclude_unset: bool = Field(
        default=True,
        description=(
            'Send only fields the caller set, rather than an explicit null for '
            'every untouched optional field (which some APIs read as "clear '
            'this field"). Turn it off when an endpoint needs those nulls, e.g. '
            'a PUT that replaces a whole resource.'
        ),
    )

    flatten: bool = Field(
        default=False,
        description=(
            "Spread the body model's fields into individual keyword parameters "
            'instead of a single body= argument.'
        ),
    )

    paths: dict[str, EndpointRequestBodyConfig] = Field(
        default_factory=dict,
        description=(
            'Per-path overrides keyed by a glob over the URL path; the longest '
            'matching pattern wins, so a specific path beats the wildcard that '
            'also covers it.'
        ),
    )

    def for_path(self, path: str) -> ResolvedRequestBodyConfig:
        """Resolve the settings that apply to *path*.

        Patterns are matched with :mod:`fnmatch`, the same syntax as
        ``include_paths``/``exclude_paths``.  When several match, the longest
        pattern wins -- which makes an exact path beat the ``/pet/**`` that
        also covers it, without needing a separate precedence rule.

        Args:
            path: The URL path from the spec, e.g. ``/store/order``.

        Returns:
            The effective settings for that path.
        """
        override = EndpointRequestBodyConfig()
        matching = [
            pattern
            for pattern in self.paths
            if pattern == path or fnmatch.fnmatch(path, pattern)
        ]
        if matching:
            override = self.paths[max(matching, key=len)]

        return ResolvedRequestBodyConfig(
            exclude_unset=(
                self.exclude_unset
                if override.exclude_unset is None
                else override.exclude_unset
            ),
            flatten=self.flatten if override.flatten is None else override.flatten,
        )

    model_config = {'extra': 'forbid'}


class AuthConfig(BaseModel):
    """Configuration for generating authentication from ``securitySchemes``.

    Each supported scheme in the document becomes a keyword-only constructor
    parameter on the generated client, applied automatically to every request.
    """

    enabled: bool = Field(
        default=True,
        description=(
            'Generate client credential parameters from securitySchemes. Turn '
            'this off to wire auth by hand in the user-owned client.py.'
        ),
    )

    env_prefix: str | None = Field(
        default=None,
        description=(
            'Prefix for the environment variables that supply credentials when '
            'the constructor argument is omitted (MYAPI gives MYAPI_API_KEY for '
            'a scheme named apiKey). Defaults to the generated package name, '
            'upper-cased (output ./petstore_client gives PETSTORE_CLIENT), so '
            'clients generated side by side never share a variable. An empty '
            'string drops the prefix.'
        ),
    )

    env_vars: dict[str, str] = Field(
        default_factory=dict,
        description=(
            'Exact environment variable name per security scheme, keyed by the '
            'scheme name in components.securitySchemes, for credentials the '
            'prefix rule would never derive (an existing STRIPE_SECRET_KEY). '
            'Overrides env_prefix for the schemes it names.'
        ),
    )

    model_config = {'extra': 'forbid'}


class ResponseUnwrapConfig(BaseModel):
    """Configuration for response unwrapping.

    When enabled, generates endpoint functions that extract and return
    just the data portion of envelope-style responses, making non-paginated
    endpoints consistent with paginated ones.
    """

    enabled: bool = Field(
        default=False,
        description='Enable response unwrapping.',
    )

    data_path: str = Field(
        default='data',
        description='Default JSON path to extract data from responses.',
    )

    endpoints: dict[str, EndpointResponseUnwrapConfig] = Field(
        default_factory=dict,
        description=_PER_ENDPOINT_OVERRIDES_DESCRIPTION,
    )

    model_config = {'extra': 'forbid'}

    def get_unwrap_config_for_endpoint(
        self,
        endpoint_name: str,
    ) -> tuple[bool, str | None]:
        """Determine if response should be unwrapped for an endpoint.

        Args:
            endpoint_name: The name of the endpoint function.

        Returns:
            A tuple of (should_unwrap, data_path).
        """
        if not self.enabled:
            return False, None

        # Check for endpoint-specific override
        endpoint_config = self.endpoints.get(endpoint_name)

        if endpoint_config is not None:
            if endpoint_config.enabled is False:
                return False, None

            path = endpoint_config.data_path or self.data_path
            return True, path

        # Use defaults
        return True, self.data_path

    def has_explicit_path(self, endpoint_name: str) -> bool:
        """Whether ``endpoint_name`` sets its own ``data_path``."""
        endpoint_config = self.endpoints.get(endpoint_name)
        return endpoint_config is not None and endpoint_config.data_path is not None
