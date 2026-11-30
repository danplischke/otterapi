"""Module splitting, naming, and path-versioning configuration models."""

from __future__ import annotations

import keyword
import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class SplitStrategy(StrEnum):
    """Strategy for splitting endpoints into modules."""

    NONE = 'none'  # No splitting, all endpoints in one file
    PATH = 'path'  # Split based on URL path segments
    TAG = 'tag'  # Split based on OpenAPI tags
    HYBRID = 'hybrid'  # Combine tag and path strategies
    CUSTOM = 'custom'  # Use custom module_map only


class ModuleDefinition(BaseModel):
    """Definition for a single module or module group.

    Supports both flat modules (with just paths) and nested module hierarchies.
    """

    paths: list[str] = Field(
        default_factory=list, description='Glob patterns matching endpoint paths.'
    )
    modules: dict[str, ModuleDefinition] = Field(
        default_factory=dict, description='Nested submodules (recursive).'
    )
    strip_prefix: str | None = Field(
        default=None, description='Prefix to strip from paths in this group.'
    )
    package_prefix: str | None = Field(
        default=None, description='Prefix for generated imports.'
    )
    file_name: str | None = Field(
        default=None, description='Override for the generated file name.'
    )
    description: str | None = Field(default=None, description='Module docstring.')

    model_config = {'extra': 'forbid'}


# Rebuild model to resolve forward references
ModuleDefinition.model_rebuild()


# Type alias for module_map values which can be:
# - A list of path patterns (shorthand)
# - A single path pattern string (shorthand)
# - A full ModuleDefinition
ModuleMapValue = ModuleDefinition | list[str] | str | dict


class ModuleSplitConfig(BaseModel):
    """Configuration for splitting endpoints into submodules."""

    enabled: bool = Field(default=False, description='Enable module splitting.')
    strategy: SplitStrategy | Literal['none', 'path', 'tag', 'hybrid', 'custom'] = (
        Field(default=SplitStrategy.HYBRID, description='The splitting strategy.')
    )
    global_strip_prefixes: list[str] = Field(
        default_factory=lambda: ['/api', '/api/v1', '/api/v2', '/api/v3'],
        description='Prefixes stripped from every path before matching.',
    )
    path_depth: int = Field(
        default=1,
        ge=1,
        le=5,
        description='Number of path segments the path strategy uses.',
    )
    min_endpoints: int = Field(
        default=2,
        ge=1,
        description='Modules with fewer endpoints fold into the fallback module.',
    )
    fallback_module: str = Field(
        default='common', description='Module for endpoints that match no rule.'
    )
    module_map: dict[str, ModuleMapValue] = Field(
        default_factory=dict,
        description='Module names mapped to path patterns or module definitions.',
    )
    flat_structure: bool = Field(
        default=False, description='Generate flat files instead of directories.'
    )
    split_models: bool = Field(
        default=False, description='Split models per module (advanced).'
    )
    shared_models_module: str = Field(
        default='_models',
        description='Module for shared models when split_models is on.',
    )

    model_config = {'extra': 'forbid'}

    @field_validator('strategy', mode='before')
    @classmethod
    def normalize_strategy(cls, v: Any) -> SplitStrategy:
        """Convert string strategy to enum."""
        if isinstance(v, str):
            return SplitStrategy(v.lower())
        return v

    @field_validator('module_map', mode='before')
    @classmethod
    def normalize_module_map_before(cls, v: Any) -> dict[str, ModuleDefinition]:
        """Normalize shorthand module_map syntax to full ModuleDefinition objects.

        Handles:
        - {"users": ["/user/*"]} → ModuleDefinition(paths=["/user/*"])
        - {"users": "/user/*"} → ModuleDefinition(paths=["/user/*"])
        - Nested dicts without paths/modules → nested ModuleDefinition
        """
        if isinstance(v, dict):
            return _normalize_module_map(v)
        return v


def _is_module_definition_dict(value: dict) -> bool:
    """Check if a dict looks like a ModuleDefinition (has known keys)."""
    known_keys = {
        'paths',
        'modules',
        'strip_prefix',
        'package_prefix',
        'file_name',
        'description',
    }
    return bool(set(value.keys()) & known_keys)


def _normalize_module_value(key: str, value: ModuleMapValue) -> ModuleDefinition:
    """Normalize a single module_map entry into a ModuleDefinition."""
    if isinstance(value, ModuleDefinition):
        # Already a ModuleDefinition, but recursively normalize its modules
        if value.modules:
            return value.model_copy(
                update={'modules': _normalize_module_map(value.modules)}
            )
        return value

    if isinstance(value, str):
        # Single path pattern string → ModuleDefinition with one path
        return ModuleDefinition(paths=[value])

    if isinstance(value, list):
        # List of path patterns → ModuleDefinition with paths
        return ModuleDefinition(paths=value)

    if isinstance(value, dict):
        # Dict that's not yet a ModuleDefinition - could be:
        # 1. A dict that should be parsed as ModuleDefinition (has known keys)
        # 2. A dict of nested modules (shorthand for modules={...})
        if _is_module_definition_dict(value):
            definition = ModuleDefinition.model_validate(value)
            if definition.modules:
                definition = definition.model_copy(
                    update={'modules': _normalize_module_map(definition.modules)}
                )
            return definition

        # Treat the dict as a nested module structure
        # This handles cases like: {"identity": {"users": [...], "auth": [...]}}
        return ModuleDefinition(modules=_normalize_module_map(value))

    raise ValueError(
        f"Invalid module_map value for '{key}': expected str, list, dict, "
        f'or ModuleDefinition, got {type(value).__name__}'
    )


def _normalize_module_map(
    module_map: Mapping[str, ModuleMapValue],
) -> dict[str, ModuleDefinition]:
    """Recursively normalize module_map values to ModuleDefinition objects."""
    return {
        key: _normalize_module_value(key, value) for key, value in module_map.items()
    }


class NamingRule(BaseModel):
    """One regex rewrite (``re.sub``) applied to every operation's name."""

    pattern: str = Field(description='Regular expression to search for.')
    replace: str = Field(default='', description='Replacement text (re.sub syntax).')

    model_config = {'extra': 'forbid'}

    @field_validator('pattern')
    @classmethod
    def _compiles(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f'invalid regular expression {v!r}: {exc}') from exc
        return v


class NamingConfig(BaseModel):
    """Rewrite the names of generated endpoint functions.

    ``rules`` run in order on each operation's raw name (its operationId, or
    the path-derived name with ``function_naming: path``); ``overrides`` then
    pins individual operations to an exact name. Every generated variant
    (``_df``, ``_iter``, ``async_*`` ...) derives from the result.

    A rename that makes two operations share a name is an error -- unless
    ``versioning`` resolves it (the operations differ in path version).
    """

    rules: list[NamingRule] = Field(
        default_factory=list,
        description='Regex rewrites applied in order to each operation name.',
    )
    overrides: dict[str, str] = Field(
        default_factory=dict,
        description='Exact function names keyed by operationId.',
    )

    model_config = {'extra': 'forbid'}

    @field_validator('overrides')
    @classmethod
    def _identifiers(cls, v: dict[str, str]) -> dict[str, str]:
        for key, name in v.items():
            if not name.isidentifier() or keyword.iskeyword(name):
                raise ValueError(
                    f'naming.overrides[{key!r}] = {name!r} is not a valid '
                    'function name (an identifier that is not a Python keyword)'
                )
        return v

    def apply(self, raw_name: str) -> str:
        """The name for an operation whose raw name is ``raw_name``."""
        if raw_name in self.overrides:
            return self.overrides[raw_name]
        name = raw_name
        for rule in self.rules:
            name = re.sub(rule.pattern, rule.replace, name)
        return name


class VersioningConfig(BaseModel):
    """Route endpoints that exist in several path versions.

    When two operations end up with the same function name (usually after a
    ``naming`` rule strips a ``_v2`` suffix) and their paths carry different
    versions, the newest keeps the plain name in its module and older ones
    are moved out of the way. An operation that exists in only one version
    stays where it is.

    ``legacy: submodule`` needs module splitting and ``client_style:
    functions``; ``suffix`` works with every layout.
    """

    path_pattern: str = Field(
        default=r'/v(?P<version>\d+)(?=/|$)',
        description="Regex with a 'version' group reading the version from a path.",
    )
    legacy: Literal['submodule', 'suffix'] = Field(
        default='submodule',
        description=(
            "Where older versions go: 'submodule' (<module>/v<N>.py, same name) "
            "or 'suffix' (<name>_v<N> in the main module)."
        ),
    )

    model_config = {'extra': 'forbid'}

    @field_validator('path_pattern')
    @classmethod
    def _has_version_group(cls, v: str) -> str:
        try:
            compiled = re.compile(v)
        except re.error as exc:
            raise ValueError(f'invalid regular expression {v!r}: {exc}') from exc
        if 'version' not in compiled.groupindex:
            raise ValueError(
                f"versioning.path_pattern {v!r} needs a '(?P<version>...)' group"
            )
        return v

    def version_of(self, path: str) -> int | None:
        """The path's version, or None when it has none."""
        match = re.search(self.path_pattern, path)
        if match is None:
            return None
        try:
            return int(match.group('version'))
        except (TypeError, ValueError):
            return None
