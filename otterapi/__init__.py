"""OtterAPI - Generate type-safe Python clients from OpenAPI specifications.

OtterAPI is a code generation library that creates fully-typed Python client
code from OpenAPI 3.x specifications. It generates Pydantic models for data
validation and httpx2-based endpoint functions for making API requests.

Quick Start:
    >>> from otterapi import Codegen, DocumentConfig
    >>>
    >>> config = DocumentConfig(
    ...     source="https://api.example.com/openapi.json",
    ...     output="./client"
    ... )
    >>> codegen = Codegen(config)
    >>> codegen.generate()

CLI Usage:
    $ otter generate --source ./api.yaml --output ./client
    $ otter init  # Create a configuration file interactively
    $ otter validate ./api.yaml  # Validate an OpenAPI spec

For more information, see the documentation at:
https://github.com/danplischke/otterapi
"""

from importlib.metadata import PackageNotFoundError, version as _distribution_version

from otterapi.codegen.codegen import Codegen
from otterapi.codegen.schema import SchemaLoader, SchemaResolver
from otterapi.codegen.types import TypeGenerator
from otterapi.config import (
    CodegenConfig,
    ConfigValidationError,
    DocumentConfig,
    get_config,
)
from otterapi.exceptions import (
    CodeGenerationError,
    ConfigurationError,
    EndpointGenerationError,
    OtterAPIError,
    OutputError,
    SchemaError,
    SchemaLoadError,
    SchemaReferenceError,
    SchemaValidationError,
    TypeGenerationError,
    UnsupportedFeatureError,
)

__all__ = [
    # Main classes
    'Codegen',
    'SchemaLoader',
    'SchemaResolver',
    'TypeGenerator',
    # Configuration
    'CodegenConfig',
    'DocumentConfig',
    'get_config',
    # Exceptions
    'OtterAPIError',
    'SchemaError',
    'SchemaLoadError',
    'SchemaValidationError',
    'SchemaReferenceError',
    'CodeGenerationError',
    'TypeGenerationError',
    'EndpointGenerationError',
    'ConfigurationError',
    'ConfigValidationError',
    'OutputError',
    'UnsupportedFeatureError',
]

# The build derives the version from git (uv-dynamic-versioning) and records it
# only in the distribution metadata; no _version.py is generated.
try:
    __version__ = _distribution_version('otterapi')
except PackageNotFoundError:
    __version__ = 'unknown'
