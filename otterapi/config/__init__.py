"""Configuration management for OtterAPI.

This package provides configuration loading and validation for OtterAPI,
supporting multiple configuration formats (YAML, JSON, TOML) and
environment variable overrides.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings

from otterapi.config._features import (
    AuthConfig,
    DataFrameConfig,
    EndpointDataFrameConfig,
    EndpointExportConfig,
    EndpointRequestBodyConfig,
    EndpointResponseUnwrapConfig,
    ExportConfig,
    ExportFormat,
    RequestBodyConfig,
    ResolvedRequestBodyConfig,
    ResponseUnwrapConfig,
)
from otterapi.config._loader import (
    DEFAULT_ENDPOINTS_FILENAME,
    DEFAULT_FILENAMES,
    DEFAULT_MODELS_FILENAME,
    ConfigValidationError,
    MissingConfigSectionError,
    _expand_env_vars as _expand_env_vars,
    _expand_env_vars_recursive as _expand_env_vars_recursive,
    create_default_config,
    get_config,
    load_config_file,
    load_json,
    load_toml,
    load_yaml,
)
from otterapi.config._pagination import (
    EndpointPaginationConfig,
    PaginationConfig,
    PaginationStyle,
    ResolvedPaginationConfig,
)
from otterapi.config._splitting import (
    ModuleDefinition,
    ModuleMapValue,
    ModuleSplitConfig,
    NamingConfig,
    NamingRule,
    SplitStrategy,
    VersioningConfig,
    _normalize_module_map as _normalize_module_map,
)

__all__ = [
    'AuthConfig',
    'CodegenConfig',
    'ConfigValidationError',
    'DEFAULT_ENDPOINTS_FILENAME',
    'DEFAULT_FILENAMES',
    'DEFAULT_MODELS_FILENAME',
    'DataFrameConfig',
    'DocumentConfig',
    'EndpointDataFrameConfig',
    'EndpointExportConfig',
    'EndpointPaginationConfig',
    'EndpointRequestBodyConfig',
    'EndpointResponseUnwrapConfig',
    'ExportConfig',
    'ExportFormat',
    'MissingConfigSectionError',
    'ModuleDefinition',
    'ModuleMapValue',
    'ModuleSplitConfig',
    'NamingConfig',
    'NamingRule',
    'PaginationConfig',
    'PaginationStyle',
    'RequestBodyConfig',
    'ResolvedPaginationConfig',
    'ResolvedRequestBodyConfig',
    'ResponseUnwrapConfig',
    'SplitStrategy',
    'VersioningConfig',
    'create_default_config',
    'get_config',
    'load_config_file',
    'load_json',
    'load_toml',
    'load_yaml',
]


class DocumentConfig(BaseModel):
    """Configuration for a single OpenAPI document to be processed."""

    source: str = Field(..., description='Path or URL to the OpenAPI document.')

    base_url: str | None = Field(
        None,
        description='Optional base URL to override servers defined in the OpenAPI document.',
    )

    output: str = Field(..., description='Output directory for the generated code.')

    include_paths: list[str] | None = Field(
        default=None,
        description=(
            'List of path patterns to include. Only endpoints matching these patterns '
            'will be generated. Supports glob patterns (e.g., "/api/v1/users/*"). '
            'If None, all paths are included.'
        ),
    )

    exclude_paths: list[str] | None = Field(
        default=None,
        description=(
            'List of path patterns to exclude. Endpoints matching these patterns '
            'will be skipped. Supports glob patterns (e.g., "/internal/*"). '
            'Applied after include_paths filtering.'
        ),
    )

    models_file: str = Field(
        DEFAULT_MODELS_FILENAME, description='File name for generated models.'
    )

    models_import_path: str | None = Field(
        None, description='Optional import path for generated models.'
    )

    endpoints_file: str = Field(
        DEFAULT_ENDPOINTS_FILENAME, description='File name for generated endpoints.'
    )

    generate_async: bool = Field(
        True, description='Whether to generate async endpoint functions.'
    )

    generate_sync: bool = Field(
        True, description='Whether to generate sync endpoint functions.'
    )

    client_class_name: str | None = Field(
        None, description='Optional name for a generated client class.'
    )

    client_style: Literal['functions', 'client', 'resource'] = Field(
        default='functions',
        description=(
            'Shape of the generated public API. "functions" (default) exposes a '
            'standalone function per endpoint and variant (e.g. ``get_user``, '
            '``async_get_user``, ``get_user_df``). "client" additionally exposes '
            '``Client`` and ``AsyncClient`` classes with a flat method per '
            'endpoint (``client.get_user(...)``), without the ``async_`` prefix. '
            '"resource" groups those methods into resource sub-clients derived '
            'from the same strategy as ``module_split`` (tags/path/custom), e.g. '
            '``client.users.get_user(...)``. Methods keep the function name; '
            'they are never shortened or renamed per resource (with '
            '``resource_naming="operation_id"`` the operationId names them).'
        ),
    )

    result_objects: bool = Field(
        default=False,
        description=(
            'When True (with ``client_style="client"`` or ``"resource"``), every '
            'list endpoint (one returning ``list[X]``) returns a deferred '
            '``Query`` object instead of separate ``_df`` / ``_pl`` / ``_iter`` / '
            '``_export`` methods; other endpoints are unaffected. Terminals '
            'materialize it: ``client.users.list_users().all()`` / '
            '``.to_pandas()`` / ``.iter()`` / ``.export(path)``. A terminal whose '
            'feature (dataframe / pagination / export) is disabled raises.'
        ),
    )

    resource_naming: Literal['tag', 'path', 'operation_id'] = Field(
        default='tag',
        description=(
            'How resource sub-clients are derived when ``client_style="resource"``. '
            '"tag" (default) uses the ``module_split`` strategy (usually one level). '
            '"path" nests by URL path segments '
            '(``/identity/users/{id}`` -> ``client.identity.users.get_user(...)``). '
            '"operation_id" nests by the dotted/slash hierarchy in each '
            'operationId and names the method after its last part '
            '(``identity.users.get`` -> ``client.identity.users.get()``). '
            'Otherwise method names stay the function names. '
            'Ignored for other client styles.'
        ),
    )

    function_naming: Literal['operation_id', 'path'] = Field(
        default='operation_id',
        description=(
            'How to derive generated endpoint function names. "operation_id" '
            '(default) uses the spec\'s operationId. "path" derives the name '
            'from the HTTP method and URL path instead, which avoids the many '
            'numerically-suffixed duplicates (e.g. ``feed_changes2`` .. '
            '``feed_changes43``) produced by specs that reuse the same '
            'operationId across distinct paths.'
        ),
    )

    raw_response: bool = Field(
        default=False,
        description=(
            'Also generate <name>_with_response for every endpoint whose response '
            'is parsed: it returns a RawResponse with the status code, headers '
            'and the HTTP response, and parse() returns what <name> would. Class '
            'clients get the same as <method>_with_response.'
        ),
    )

    naming: NamingConfig = Field(
        default_factory=NamingConfig,
        description='Regex rules and exact overrides for endpoint function names.',
    )

    versioning: VersioningConfig | None = Field(
        default=None,
        description=(
            'Route operations that exist in several path versions: the newest '
            'keeps the plain name, older ones move to a submodule or get a '
            'version suffix.'
        ),
    )

    reexport_models: bool = Field(
        default=False,
        description=(
            'When True, all Pydantic models used in an endpoint module are '
            "added to that module's ``__all__``, making them importable directly "
            'from the endpoint module instead of only from the models module.'
        ),
    )

    reexport_model_exclude_patterns: list[str] = Field(
        default_factory=list,
        description=(
            'Glob patterns of model names to exclude from re-export when '
            '``reexport_models`` is True. For example, '
            '``["*Envelope*", "*ErrorResponse"]`` hides pagination wrappers '
            'and error response bodies from the public API surface.'
        ),
    )

    target_python: Literal['3.11', '3.12', '3.13', '3.14'] = Field(
        default='3.11',
        description=(
            'Oldest Python version the generated code has to run on. The '
            'default keeps the emitted runtime helpers compatible with '
            'Python 3.11. From "3.12" on, the helpers use PEP 695 type '
            'parameters (``def paginate_offset[T](...)``) instead of module-'
            'level ``TypeVar``s, which is what linters configured for a modern '
            'Python expect (the UP047 rule in ruff).'
        ),
    )

    http_library: Literal['httpx2', 'httpx'] = Field(
        default='httpx2',
        description=(
            'HTTP library the generated client imports. "httpx2" is pydantic\'s '
            'maintained fork of httpx 0.28.1 with the same API; choose "httpx" '
            'for projects that already depend on the original package. The '
            'generated package needs the chosen library installed.'
        ),
    )

    pydantic_version: Literal[1, 2] = Field(
        default=2,
        description=(
            'Target Pydantic version (1 or 2). '
            'Controls generated model syntax (model_config dict vs nested class Config, '
            'model_dump() vs dict()), the RootModel / __root__ pattern in the '
            'generated client, and the emitted _dataframe.py helper.'
        ),
    )

    module_split: ModuleSplitConfig = Field(
        default_factory=ModuleSplitConfig,
        description='Configuration for splitting endpoints into submodules.',
    )

    dataframe: DataFrameConfig = Field(
        default_factory=DataFrameConfig,
        description='Configuration for DataFrame conversion methods.',
    )

    pagination: PaginationConfig = Field(
        default_factory=PaginationConfig,
        description='Configuration for automatic pagination.',
    )

    response_unwrap: ResponseUnwrapConfig = Field(
        default_factory=ResponseUnwrapConfig,
        description='Configuration for response unwrapping.',
    )

    export: ExportConfig = Field(
        default_factory=ExportConfig,
        description='Configuration for tabular file export helpers.',
    )

    auth: AuthConfig = Field(
        default_factory=AuthConfig,
        description="Configuration for the spec's security schemes.",
    )

    request_body: RequestBodyConfig = Field(
        default_factory=RequestBodyConfig,
        description='Configuration for request body serialization.',
    )

    @field_validator('source')
    @classmethod
    def validate_source(cls, v: str) -> str:
        """Validate that source is a non-empty string."""
        if not v or not v.strip():
            raise ValueError('source cannot be empty')
        return v.strip()

    @field_validator('output')
    @classmethod
    def validate_output(cls, v: str) -> str:
        """Validate that output is a non-empty string."""
        if not v or not v.strip():
            raise ValueError('output cannot be empty')
        return v.strip()

    @field_validator('models_file', 'endpoints_file')
    @classmethod
    def validate_filename(cls, v: str) -> str:
        """Validate that file names end with .py."""
        if not v.endswith('.py'):
            raise ValueError(f'File name must end with .py, got: {v}')
        return v

    @model_validator(mode='after')
    def _validate_client_options(self) -> DocumentConfig:
        """Cross-field checks for the client-style options."""
        if self.result_objects and self.client_style == 'functions':
            raise ValueError(
                'result_objects requires client_style="client" or "resource"; '
                'it has no effect with the default client_style="functions".'
            )
        return self

    @property
    def target_python_version(self) -> tuple[int, int]:
        """``target_python`` as a comparable ``(major, minor)`` tuple."""
        major, minor = self.target_python.split('.')
        return int(major), int(minor)

    model_config = {'extra': 'forbid'}


class CodegenConfig(BaseSettings):
    """Main configuration for OtterAPI code generation."""

    documents: list[DocumentConfig] = Field(
        ..., description='List of OpenAPI documents to process.'
    )

    generate_endpoints: bool = Field(
        True, description='Whether to generate endpoint functions.'
    )

    format_output: bool = Field(
        True, description='Whether to format generated code with black/ruff.'
    )

    validate_output: bool = Field(
        True, description='Whether to validate generated code syntax.'
    )

    create_py_typed: bool = Field(
        True, description='Whether to create py.typed marker files.'
    )

    lenient: bool = Field(
        False,
        description=(
            'Drop unrecognized, structurally-invalid fields from the input '
            'specification instead of failing validation. Dropped fields are '
            'reported as warnings. Vendor extensions (x-*) are always '
            'preserved, except on the type-discriminated security-scheme '
            'objects, which still reject unknown keys to keep their union '
            'unambiguous.'
        ),
    )

    @field_validator('documents')
    @classmethod
    def validate_documents(cls, v: list[DocumentConfig]) -> list[DocumentConfig]:
        """Validate that at least one document is configured."""
        if not v:
            raise ValueError('At least one document must be configured')
        return v

    model_config = {
        'env_prefix': 'OTTER_',
        'env_nested_delimiter': '__',
    }
