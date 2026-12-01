"""Module splitting utilities for organizing endpoints into a hierarchy.

This module provides utilities for:
- Building a hierarchical structure of modules from endpoints (ModuleTree)
- Resolving endpoint paths to target modules (ModuleMapResolver)
- Emitting organized endpoint modules to the filesystem (SplitModuleEmitter)
"""

from __future__ import annotations

import ast
import fnmatch
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from upath import UPath

from otterapi.codegen.ast_utils import HTTP_MODULE, _all
from otterapi.codegen.emit import (
    EmitConfig,
    EmitSink,
    TypeResolver,
    build_endpoint_sink,
    build_endpoints_module_body,
)
from otterapi.codegen.utils import ModuleWriter, to_module_name
from otterapi.exceptions import ConfigurationError

if TYPE_CHECKING:
    from otterapi.codegen.types import Endpoint, Type
    from otterapi.config import (
        DataFrameConfig,
        ExportConfig,
        ModuleDefinition,
        ModuleSplitConfig,
        PaginationConfig,
        ResponseUnwrapConfig,
    )

__all__ = [
    # Tree classes
    'ModuleTree',
    'ModuleTreeBuilder',
    'build_module_tree',
    # Resolver classes
    'ResolvedModule',
    'ModuleMapResolver',
    # Emitter classes
    'EmittedModule',
    'SplitModuleEmitter',
]

# =============================================================================
# Module Tree
# =============================================================================


@dataclass
class ModuleTree:
    """Tree structure representing the module hierarchy.

    Each node in the tree can contain endpoints and/or child modules.
    The root node typically has an empty name and contains top-level modules.

    Attributes:
        name: The name of this module node.
        endpoints: List of endpoints that belong directly to this module.
        children: Child modules keyed by their name.
        definition: The ModuleDefinition associated with this node (if any).
        description: Optional description for this module.
    """

    name: str
    endpoints: list[Endpoint] = field(default_factory=list)
    children: dict[str, ModuleTree] = field(default_factory=dict)
    definition: ModuleDefinition | None = None
    description: str | None = None
    #: An older path version of its parent module's endpoints (``v1`` under
    #: ``widgets``): emitted as ``widgets/v1.py`` and never re-exported, since
    #: its functions share their names with the parent's.
    is_legacy_version: bool = False

    def add_endpoint(self, module_path: list[str], endpoint: Endpoint) -> None:
        """Add an endpoint to the tree at the specified module path.

        Creates intermediate nodes as needed.

        Args:
            module_path: List of module path components, e.g., ["api", "v1", "users"].
            endpoint: The endpoint to add.
        """
        if not module_path:
            self.endpoints.append(endpoint)
            return

        current = self
        for part in module_path:
            if part not in current.children:
                current.children[part] = ModuleTree(name=part)
            current = current.children[part]

        current.endpoints.append(endpoint)

    def get_node(self, module_path: list[str]) -> ModuleTree | None:
        """Get a node at the specified path.

        Args:
            module_path: List of module path components.

        Returns:
            The ModuleTree node at the path, or None if not found.
        """
        if not module_path:
            return self

        current = self
        for part in module_path:
            if part not in current.children:
                return None
            current = current.children[part]

        return current

    def walk(self) -> Iterator[tuple[list[str], ModuleTree]]:
        """Iterate over all nodes in the tree depth-first.

        Yields:
            Tuples of (module_path, node) for each node in the tree.
        """
        yield from self._walk_recursive([])

    def _walk_recursive(
        self, current_path: list[str]
    ) -> Iterator[tuple[list[str], ModuleTree]]:
        """Recursively walk the tree."""
        yield current_path, self

        for child_name, child_node in sorted(self.children.items()):
            child_path = current_path + [child_name]
            yield from child_node._walk_recursive(child_path)

    def walk_leaves(self) -> Iterator[tuple[list[str], ModuleTree]]:
        """Iterate over leaf nodes (nodes with endpoints).

        Yields:
            Tuples of (module_path, node) for leaf nodes with endpoints.
        """
        for path, node in self.walk():
            if node.endpoints:
                yield path, node

    def count_endpoints(self) -> int:
        """Count the total number of endpoints in this subtree."""
        total = len(self.endpoints)
        for child in self.children.values():
            total += child.count_endpoints()
        return total

    def is_empty(self) -> bool:
        """Check if this subtree has no endpoints."""
        return self.count_endpoints() == 0

    def flatten(self) -> dict[str, list[Endpoint]]:
        """Flatten the tree into a dictionary mapping module paths to endpoints."""
        result: dict[str, list[Endpoint]] = {}

        for path, node in self.walk():
            if node.endpoints:
                module_name = '.'.join(path) if path else '__root__'
                result[module_name] = node.endpoints

        return result


class ModuleTreeBuilder:
    """Builds a ModuleTree from a list of endpoints and configuration.

    Example:
        >>> from otterapi.config import ModuleSplitConfig
        >>> config = ModuleSplitConfig(enabled=True, strategy="tag")
        >>> builder = ModuleTreeBuilder(config)
        >>> tree = builder.build(endpoints)
    """

    def __init__(
        self, config: ModuleSplitConfig, reserved: frozenset[str] = frozenset()
    ):
        """Initialize the tree builder.

        Args:
            config: The module split configuration.
            reserved: Top-level names used by generated files; see
                :class:`ModuleMapResolver`.
        """
        self.config = config
        self.resolver = ModuleMapResolver(config, reserved)

    def build(self, endpoints: list[Endpoint]) -> ModuleTree:
        """Build a module tree from a list of endpoints.

        Args:
            endpoints: List of Endpoint objects to organize.

        Returns:
            A ModuleTree with endpoints organized according to the configuration.
        """
        root = ModuleTree(name='__root__')
        legacy = [ep for ep in endpoints if ep.legacy_version is not None]

        for endpoint in endpoints:
            if endpoint.legacy_version is not None:
                continue
            tags = getattr(endpoint, 'tags', None)

            resolved = self.resolver.resolve(
                path=endpoint.path,
                method=endpoint.method,
                tags=tags,
            )

            root.add_endpoint(resolved.module_path, endpoint)

            if resolved.definition:
                node = root.get_node(resolved.module_path)
                if node and not node.definition:
                    node.definition = resolved.definition
                    if resolved.definition.description:
                        node.description = resolved.definition.description

        if self.config.min_endpoints > 1:
            self._consolidate_small_modules(root)

        # Older path versions go under wherever their newest version ended up
        # (after consolidation, so they follow it into the fallback module).
        for endpoint in legacy:
            assert endpoint.legacy_version is not None
            home = self._module_of(root, endpoint.sync_fn_name)
            if home is None:
                home = self.resolver.resolve(
                    endpoint.path, endpoint.method, endpoint.tags
                ).module_path
            version_path = [*home, f'v{endpoint.legacy_version}']
            root.add_endpoint(version_path, endpoint)
            node = root.get_node(version_path)
            assert node is not None
            node.is_legacy_version = True

        return root

    @staticmethod
    def _module_of(root: ModuleTree, fn_name: str) -> list[str] | None:
        """Module path of the (non-legacy) endpoint named ``fn_name``."""
        for path, node in root.walk():
            if node.is_legacy_version:
                continue
            if any(
                ep.sync_fn_name == fn_name and ep.legacy_version is None
                for ep in node.endpoints
            ):
                return path
        return None

    def _consolidate_small_modules(self, root: ModuleTree) -> None:
        """Consolidate modules with fewer than min_endpoints into fallback."""
        to_consolidate: list[tuple[list[str], ModuleTree]] = []

        for path, node in root.walk():
            if not path or path == [self.config.fallback_module]:
                continue

            if node.endpoints and not node.children and not node.is_legacy_version:
                if len(node.endpoints) < self.config.min_endpoints:
                    to_consolidate.append((path, node))

        for path, node in to_consolidate:
            for endpoint in node.endpoints:
                root.add_endpoint([self.config.fallback_module], endpoint)
            node.endpoints = []

        self._remove_empty_nodes(root)

    def _remove_empty_nodes(self, node: ModuleTree) -> bool:
        """Remove empty nodes from the tree."""
        empty_children = []
        for child_name, child_node in node.children.items():
            if self._remove_empty_nodes(child_node):
                empty_children.append(child_name)

        for child_name in empty_children:
            del node.children[child_name]

        return not node.endpoints and not node.children


def strip_path_prefix(path: str, prefix: str) -> str | None:
    """Strip ``prefix`` from ``path`` at a path-segment boundary.

    Returns the remainder (always starting with ``/``), or None when ``path``
    does not start with ``prefix`` as whole segments: ``/api`` strips
    ``/api/users`` and ``/api`` itself, but not ``/apikeys`` -- a plain
    ``startswith`` would turn that into ``/keys``.
    """
    if not prefix:
        return None
    base = prefix.rstrip('/')
    if not base:  # a bare '/' prefix strips nothing
        return path
    if path != base and not path.startswith(base + '/'):
        return None
    return path[len(base) :] or '/'


def strip_global_prefixes(path: str, prefixes: list[str]) -> str:
    """Strip the first of ``prefixes`` that matches ``path`` (see above)."""
    for prefix in prefixes:
        stripped = strip_path_prefix(path, prefix)
        if stripped is not None:
            return stripped
    return path


def build_module_tree(
    endpoints: list[Endpoint],
    config: ModuleSplitConfig,
) -> ModuleTree:
    """Convenience function to build a module tree.

    Args:
        endpoints: List of Endpoint objects to organize.
        config: The module split configuration.

    Returns:
        A ModuleTree with endpoints organized according to the configuration.
    """
    builder = ModuleTreeBuilder(config)
    return builder.build(endpoints)


# =============================================================================
# Module Map Resolver
# =============================================================================


@dataclass
class ResolvedModule:
    """Result of resolving an endpoint to a module.

    Attributes:
        module_path: List of module path components, e.g., ["api", "v1", "users"].
        definition: The ModuleDefinition that matched (if any).
        resolution: How the module was resolved: "custom", "tag", "path", "fallback".
        stripped_path: The endpoint path after applying strip_prefix transformations.
    """

    module_path: list[str]
    definition: ModuleDefinition | None = None
    resolution: str = 'fallback'
    stripped_path: str = ''

    @property
    def module_name(self) -> str:
        """Get the dotted module name, e.g., 'api.v1.users'."""
        return '.'.join(self.module_path)

    @property
    def file_path(self) -> str:
        """Get the relative file path for this module."""
        if len(self.module_path) == 1:
            return f'{self.module_path[0]}.py'
        return '/'.join(self.module_path[:-1]) + f'/{self.module_path[-1]}.py'

    @property
    def flat_file_path(self) -> str:
        """Get the flat file path for this module, e.g., 'api_v1_users.py'."""
        return '_'.join(self.module_path) + '.py'


class ModuleMapResolver:
    """Resolves endpoint paths to target modules based on configuration.

    The resolver uses the following priority:
    1. Custom module_map patterns (if strategy is 'custom' or 'hybrid')
    2. OpenAPI tags (if strategy is 'tag' or 'hybrid')
    3. Path segments (if strategy is 'path' or 'hybrid')
    4. Fallback module

    Example:
        >>> from otterapi.config import ModuleSplitConfig
        >>> config = ModuleSplitConfig(
        ...     enabled=True,
        ...     strategy="custom",
        ...     module_map={"users": ["/users/*", "/user/*"]}
        ... )
        >>> resolver = ModuleMapResolver(config)
        >>> result = resolver.resolve("/users/123", "GET", tags=None)
        >>> result.module_name
        'users'
    """

    def __init__(
        self, config: ModuleSplitConfig, reserved: frozenset[str] = frozenset()
    ):
        """Initialize the resolver with configuration.

        Args:
            config: The module split configuration.
            reserved: Top-level names the generated package already uses for
                its own files (``models``, ``client``, ``_client`` ...). A tag
                or path segment that sanitizes to one of them gets a trailing
                ``_``; a configured ``module_map`` key or ``fallback_module``
                that uses one is rejected, since it would overwrite that file.

        Raises:
            ConfigurationError: If a configured module name is reserved.
        """
        self.config = config
        self.reserved = reserved
        configured = [*(config.module_map or {}), config.fallback_module]
        clashes = sorted({name for name in configured if name in reserved})
        if clashes:
            raise ConfigurationError(
                f'Module name(s) {", ".join(map(repr, clashes))} would overwrite '
                'a generated file; rename them in module_split.module_map / '
                'fallback_module'
            )

    def resolve(
        self,
        path: str,
        method: str,
        tags: list[str] | None = None,
    ) -> ResolvedModule:
        """Resolve an endpoint path to a target module.

        Args:
            path: The API endpoint path, e.g., "/users/{id}".
            method: The HTTP method (GET, POST, etc.).
            tags: Optional list of OpenAPI tags for this operation.

        Returns:
            A ResolvedModule indicating where the endpoint should be placed.
        """
        stripped_path = self._strip_global_prefixes(path)

        if self.config.module_map and self._should_use_module_map():
            result = self._match_module_map(
                stripped_path,
                cast('dict[str, ModuleDefinition]', self.config.module_map),
                [],
            )
            if result:
                result.stripped_path = stripped_path
                return result

        if self._should_use_tags() and tags:
            module_name = self._unreserved(self._sanitize(tags[0]))
            return ResolvedModule(
                module_path=[module_name],
                resolution='tag',
                stripped_path=stripped_path,
            )

        if self._should_use_path():
            path_module = self._extract_from_path(stripped_path)
            if path_module:
                return ResolvedModule(
                    module_path=[self._unreserved(path_module)],
                    resolution='path',
                    stripped_path=stripped_path,
                )

        return ResolvedModule(
            module_path=[self.config.fallback_module],
            resolution='fallback',
            stripped_path=stripped_path,
        )

    def _should_use_module_map(self) -> bool:
        """Check if module_map should be used based on strategy."""
        from otterapi.config import SplitStrategy

        strategy = self.config.strategy
        if isinstance(strategy, str):
            strategy = SplitStrategy(strategy)
        return strategy in (SplitStrategy.CUSTOM, SplitStrategy.HYBRID)

    def _should_use_tags(self) -> bool:
        """Check if tags should be used based on strategy."""
        from otterapi.config import SplitStrategy

        strategy = self.config.strategy
        if isinstance(strategy, str):
            strategy = SplitStrategy(strategy)
        return strategy in (SplitStrategy.TAG, SplitStrategy.HYBRID)

    def _should_use_path(self) -> bool:
        """Check if path extraction should be used based on strategy."""
        from otterapi.config import SplitStrategy

        strategy = self.config.strategy
        if isinstance(strategy, str):
            strategy = SplitStrategy(strategy)
        return strategy in (SplitStrategy.PATH, SplitStrategy.HYBRID)

    def _strip_global_prefixes(self, path: str) -> str:
        """Strip the first configured global prefix that matches the path."""
        return strip_global_prefixes(path, self.config.global_strip_prefixes)

    @staticmethod
    def _strip_prefix(path: str, prefix: str) -> str:
        """Strip ``prefix`` from ``path`` if present, preserving a leading slash."""
        stripped = strip_path_prefix(path, prefix)
        return path if stripped is None else stripped

    def _match_module_definition(
        self,
        working_path: str,
        match_path: str,
        current_path: list[str],
        definition: ModuleDefinition,
    ) -> ResolvedModule | None:
        """Try to resolve ``working_path`` against a single module definition."""
        if definition.paths:
            for pattern in definition.paths:
                if not self._path_matches(working_path, pattern):
                    continue
                if definition.modules:
                    nested_result = self._match_module_map(
                        match_path, definition.modules, current_path, definition
                    )
                    if nested_result:
                        return nested_result
                return ResolvedModule(
                    module_path=current_path,
                    definition=definition,
                    resolution='custom',
                )
            return None

        if definition.modules:
            return self._match_module_map(
                match_path, definition.modules, current_path, definition
            )

        return None

    def _match_module_map(
        self,
        path: str,
        module_map: dict[str, ModuleDefinition],
        parent_path: list[str],
        parent_definition: ModuleDefinition | None = None,
    ) -> ResolvedModule | None:
        """Recursively match a path against the module_map."""
        working_path = path
        if parent_definition and parent_definition.strip_prefix:
            working_path = self._strip_prefix(
                working_path, parent_definition.strip_prefix
            )

        for module_name, definition in module_map.items():
            current_path = parent_path + [module_name]

            match_path = working_path
            if definition.strip_prefix:
                match_path = self._strip_prefix(match_path, definition.strip_prefix)

            result = self._match_module_definition(
                working_path, match_path, current_path, definition
            )
            if result:
                return result

        return None

    def _path_matches(self, path: str, pattern: str) -> bool:
        """Check if a path matches a glob pattern."""
        path = path.rstrip('/')
        pattern = pattern.rstrip('/')

        if '**' in pattern:
            regex_pattern = self._glob_to_regex(pattern)
            return bool(re.match(regex_pattern, path))

        return fnmatch.fnmatch(path, pattern)

    def _glob_to_regex(self, pattern: str) -> str:
        """Convert a glob pattern to a regex pattern."""
        result = ''
        i = 0
        while i < len(pattern):
            if pattern[i : i + 2] == '**':
                result += '.*'
                i += 2
            elif pattern[i] == '*':
                result += '[^/]*'
                i += 1
            elif pattern[i] == '?':
                result += '[^/]'
                i += 1
            else:
                if pattern[i] in r'\.^$+{}[]|()':
                    result += '\\' + pattern[i]
                else:
                    result += pattern[i]
                i += 1

        return f'^{result}$'

    def _extract_from_path(self, path: str) -> str | None:
        """Extract a module name from the path based on path_depth."""
        segments = [s for s in path.split('/') if s and not s.startswith('{')]

        if not segments:
            return None

        depth = min(self.config.path_depth, len(segments))
        if depth == 1:
            return self._sanitize(segments[0])
        else:
            return '_'.join(self._sanitize(s) for s in segments[:depth])

    def _sanitize(self, name: str) -> str:
        """Sanitize a name to be a valid Python module identifier."""
        return to_module_name(name)

    def _unreserved(self, module_name: str) -> str:
        """Suffix ``_`` to a derived module name that matches a generated file."""
        return f'{module_name}_' if module_name in self.reserved else module_name


# =============================================================================
# Split Module Emitter
# =============================================================================


@dataclass
class EmittedModule:
    """Information about an emitted module.

    Attributes:
        path: The file path where the module was written.
        module_path: The module path components, e.g., ["api", "v1", "users"].
        endpoint_names: Names of endpoints (functions) in this module.
    """

    path: Path | UPath
    module_path: list[str]
    endpoint_names: list[str] = field(default_factory=list)
    #: A ``v<N>`` legacy-version module: importable, never re-exported.
    is_legacy_version: bool = False


class SplitModuleEmitter:
    """Emits split modules based on a ModuleTree structure.

    This emitter generates:
    - Endpoint files organized by module hierarchy
    - __init__.py files with proper exports
    - Handles both flat and nested directory structures

    Example:
        >>> from otterapi.config import ModuleSplitConfig
        >>> config = ModuleSplitConfig(enabled=True)
        >>> emitter = SplitModuleEmitter(config, output_dir, models_file)
        >>> emitter.emit(tree)
    """

    def __init__(
        self,
        config: ModuleSplitConfig,
        output_dir: Path | UPath,
        models_file: Path | UPath,
        models_import_path: str | None = None,
        client_class_name: str = 'APIClient',
        dataframe_config: DataFrameConfig | None = None,
        pagination_config: PaginationConfig | None = None,
        response_unwrap_config: ResponseUnwrapConfig | None = None,
        export_config: ExportConfig | None = None,
        generate_sync: bool = True,
        generate_async: bool = True,
        client_style: str = 'functions',
        result_objects: bool = False,
        reexport_models: bool = False,
        reexport_model_exclude_patterns: list[str] | None = None,
        root_reexports: list[ast.stmt] | None = None,
        root_reexport_names: list[str] | None = None,
        format_output: bool = True,
        validate_output: bool = True,
        http_module: str = HTTP_MODULE,
        raw_response: bool = False,
    ):
        """Initialize the split module emitter.

        Args:
            config: The module split configuration.
            output_dir: The root output directory for generated files.
            models_file: Path to the models file for import generation.
            models_import_path: Optional custom import path for models.
            client_class_name: Name of the client class.
            dataframe_config: Optional DataFrame configuration.
            pagination_config: Optional pagination configuration.
            response_unwrap_config: Optional response unwrap configuration.
            export_config: Optional export configuration.
            generate_sync: Whether to emit synchronous endpoint functions.
            generate_async: Whether to emit asynchronous endpoint functions.
            client_style: Public-API shape. With ``client``/``resource`` the root
                ``__init__`` exports ``Client`` / ``AsyncClient`` (from
                ``_clients.py``, written by the caller) instead of re-exporting the
                per-module free functions.
            result_objects: Whether list endpoints return result objects; the
                root ``__init__`` then also exports the result-object runtime.
            reexport_models: Whether to include model names in __all__.
            reexport_model_exclude_patterns: Glob patterns of model names to exclude.
            root_reexports: Extra import statements for the root ``__init__``
                (the error hierarchy and enabled runtime helpers), built by the
                caller exactly as for the single-module layout.
            root_reexport_names: The names those statements bring in, for
                ``__all__``.
            format_output: Whether to format generated code with ruff/black.
            validate_output: Whether to validate generated code syntax.
            http_module: HTTP library the generated modules import.
            raw_response: Also emit ``_with_response`` variants.
        """
        self.config = config
        self.output_dir = UPath(output_dir)
        self.models_file = UPath(models_file)
        self.models_import_path = models_import_path
        self.client_class_name = client_class_name
        self.dataframe_config = dataframe_config
        self.pagination_config = pagination_config
        self.response_unwrap_config = response_unwrap_config
        self.raw_response = raw_response
        self.export_config = export_config
        self.generate_sync = generate_sync
        self.generate_async = generate_async
        self.client_style = client_style
        self.result_objects = result_objects
        #: One sink per emitted module, in emission order. The class-style
        #: layout writer wraps these function defs instead of re-emitting them.
        self.emitted_sinks: list[EmitSink] = []
        self.reexport_models = reexport_models
        self.reexport_model_exclude_patterns: list[str] = (
            reexport_model_exclude_patterns or []
        )
        self.root_reexports: list[ast.stmt] = list(root_reexports or [])
        self.root_reexport_names: list[str] = list(root_reexport_names or [])
        self.format_output = format_output
        self.validate_output = validate_output
        self.http_module = http_module
        self._emitted_modules: list[EmittedModule] = []
        self._typegen_types: dict[str, Type] = {}

    @property
    def _writer(self) -> ModuleWriter:
        """Module writer bound to the current format, validation, and HTTP options."""
        return ModuleWriter(
            format_code=self.format_output,
            validate_code=self.validate_output,
            http_module=self.http_module,
        )

    def emit(
        self,
        tree: ModuleTree,
        typegen_types: dict[str, Type] | None = None,
    ) -> list[EmittedModule]:
        """Emit all modules from the tree.

        Args:
            tree: The ModuleTree containing organized endpoints.
            typegen_types: Optional dict of types for collecting model imports.

        Returns:
            List of EmittedModule objects describing what was written.
        """
        self._emitted_modules = []
        self.emitted_sinks = []
        self._typegen_types = typegen_types or {}

        if self.config.flat_structure:
            self._emit_flat(tree)
        else:
            self._emit_nested(tree)

        return self._emitted_modules

    def _emit_flat(self, tree: ModuleTree) -> None:
        """Emit modules as flat files (no subdirectories)."""
        all_exports: dict[str, list[str]] = {}

        for module_path, node in tree.walk_leaves():
            if not node.endpoints:
                continue

            flat_name = '_'.join(module_path) if module_path else 'endpoints'
            file_path = self.output_dir / f'{flat_name}.py'

            endpoint_names = self._emit_module_file(
                file_path=file_path,
                endpoints=node.endpoints,
                description=node.description,
            )

            if not node.is_legacy_version:
                all_exports[flat_name] = endpoint_names

            self._emitted_modules.append(
                EmittedModule(
                    path=file_path,
                    module_path=module_path,
                    endpoint_names=endpoint_names,
                    is_legacy_version=node.is_legacy_version,
                )
            )

        self._emit_flat_init(all_exports)

    def _emit_nested(self, tree: ModuleTree) -> None:
        """Emit modules as nested directories."""
        directories: set[tuple[str, ...]] = set()
        # Directories whose __init__.py *is* an endpoint module: a module with
        # legacy-version children (``widgets`` with ``widgets/v1.py``) must be
        # a package, or the ``widgets/`` directory would shadow widgets.py.
        package_modules: set[tuple[str, ...]] = set()

        for module_path, node in tree.walk_leaves():
            if not node.endpoints:
                continue

            if (
                module_path
                and node.children
                and all(child.is_legacy_version for child in node.children.values())
            ):
                dir_path = self.output_dir / '/'.join(module_path)
                dir_path.mkdir(parents=True, exist_ok=True)
                for i in range(1, len(module_path)):
                    directories.add(tuple(module_path[:i]))
                package_modules.add(tuple(module_path))
                file_path = dir_path / '__init__.py'
                endpoint_names = self._emit_module_file(
                    file_path=file_path,
                    endpoints=node.endpoints,
                    description=node.description,
                    # widgets/__init__.py is the module pkg.widgets, but its
                    # relative imports resolve from inside the package.
                    package_depth=len(module_path) + 1,
                )
                self._emitted_modules.append(
                    EmittedModule(
                        path=file_path,
                        module_path=module_path,
                        endpoint_names=endpoint_names,
                    )
                )
                continue

            if len(module_path) > 1:
                dir_path = self.output_dir / '/'.join(module_path[:-1])
                dir_path.mkdir(parents=True, exist_ok=True)
                directories.add(tuple(module_path[:-1]))

                for i in range(1, len(module_path) - 1):
                    directories.add(tuple(module_path[:i]))

                file_path = dir_path / f'{module_path[-1]}.py'
            else:
                module_name = module_path[0] if module_path else 'endpoints'
                file_path = self.output_dir / f'{module_name}.py'

            endpoint_names = self._emit_module_file(
                file_path=file_path,
                endpoints=node.endpoints,
                description=node.description,
                # ('store', 'pets') -> store/pets.py, one directory down.
                package_depth=max(len(module_path), 1),
            )

            self._emitted_modules.append(
                EmittedModule(
                    path=file_path,
                    module_path=module_path,
                    endpoint_names=endpoint_names,
                    is_legacy_version=node.is_legacy_version,
                )
            )

        self._emit_nested_inits(tree, directories - package_modules)

    def _emit_module_file(
        self,
        file_path: Path | UPath,
        endpoints: list[Endpoint],
        description: str | None = None,
        package_depth: int = 1,
    ) -> list[str]:
        """Emit a single endpoint module file.

        Per-endpoint emission is delegated to the shared, layout-agnostic core in
        :mod:`otterapi.codegen.emit`, which the non-split writer uses too.

        Args:
            file_path: Where to write the module.
            endpoints: The endpoints this module owns.
            description: Optional module docstring.
            package_depth: How deep the module sits below the package root; 1
                for a root-level module.  ``client.py``, ``models.py`` and the
                runtime helpers always live at the root, so a nested module has
                to reach further up to import them.
        """
        emit_config = EmitConfig(
            pagination=self.pagination_config,
            dataframe=self.dataframe_config,
            response_unwrap=self.response_unwrap_config,
            export=self.export_config,
            generate_sync=self.generate_sync,
            generate_async=self.generate_async,
            raw_response=self.raw_response,
        )
        resolver = TypeResolver(self._typegen_types)
        sink = build_endpoint_sink(endpoints, emit_config, resolver, description)
        self.emitted_sinks.append(sink)
        body, endpoint_names = build_endpoints_module_body(
            endpoints,
            emit_config,
            resolver,
            reexport_models=self.reexport_models,
            reexport_model_exclude_patterns=self.reexport_model_exclude_patterns,
            description=description,
            package_depth=package_depth,
            sink=sink,
        )

        file_path = UPath(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer.write(body, file_path)

        return endpoint_names

    def _emit_flat_init(self, all_exports: dict[str, list[str]]) -> None:
        """Emit __init__.py for flat structure."""
        body: list[ast.stmt] = []
        all_names: list[str] = []

        for module_name, endpoint_names in sorted(all_exports.items()):
            body.append(
                ast.ImportFrom(
                    module=module_name,
                    names=[
                        ast.alias(name=name, asname=None)
                        for name in sorted(endpoint_names)
                    ],
                    level=1,
                )
            )
            all_names.extend(endpoint_names)

        if all_names:
            body.insert(0, _all(sorted(all_names)))

        self._emit_root_init_base(body)

    def _emit_nested_inits(
        self, tree: ModuleTree, directories: set[tuple[str, ...]]
    ) -> None:
        """Emit __init__.py files for nested structure."""
        for dir_tuple in sorted(directories, key=len, reverse=True):
            dir_path = self.output_dir / '/'.join(dir_tuple)
            self._emit_directory_init(dir_path, list(dir_tuple))

        self._emit_root_init()

    def _emit_directory_init(
        self, dir_path: Path | UPath, module_path: list[str]
    ) -> None:
        """Emit __init__.py for a directory."""
        body: list[ast.stmt] = []
        all_names: list[str] = []

        for emitted in self._emitted_modules:
            if emitted.is_legacy_version:
                continue
            if (
                len(emitted.module_path) > len(module_path)
                and emitted.module_path[: len(module_path)] == module_path
            ):
                remaining = emitted.module_path[len(module_path) :]
                if len(remaining) == 1:
                    body.append(
                        ast.ImportFrom(
                            module=remaining[0],
                            names=[
                                ast.alias(name=name, asname=None)
                                for name in sorted(emitted.endpoint_names)
                            ],
                            level=1,
                        )
                    )
                    all_names.extend(emitted.endpoint_names)

        if all_names:
            body.insert(0, _all(sorted(all_names)))

        init_path = UPath(dir_path) / '__init__.py'
        if body:
            self._writer.write(body, init_path)
        else:
            init_path.touch()

    def _emit_root_init(self) -> None:
        """Emit the root __init__.py file."""
        body: list[ast.stmt] = []
        all_names: list[str] = []
        imported_modules: set[str] = set()

        # In client/resource style the public surface is Client / AsyncClient
        # (emitted into _clients.py by the caller); the per-module free functions
        # stay importable from their modules but are not re-exported here.
        if self.client_style in ('client', 'resource'):
            self._emit_root_init_base(body, all_names)
            return

        for emitted in self._emitted_modules:
            if emitted.is_legacy_version:
                continue
            if len(emitted.module_path) == 1:
                module_name = emitted.module_path[0]
                if module_name not in imported_modules:
                    body.append(
                        ast.ImportFrom(
                            module=module_name,
                            names=[
                                ast.alias(name=name, asname=None)
                                for name in sorted(emitted.endpoint_names)
                            ],
                            level=1,
                        )
                    )
                    all_names.extend(emitted.endpoint_names)
                    imported_modules.add(module_name)
            elif len(emitted.module_path) > 1:
                top_module = emitted.module_path[0]
                if top_module not in imported_modules:
                    body.append(
                        ast.ImportFrom(
                            module=f'.{top_module}',
                            names=[ast.alias(name='*', asname=None)],
                            level=0,
                        )
                    )
                    imported_modules.add(top_module)

        for emitted in self._emitted_modules:
            if len(emitted.module_path) > 1 and not emitted.is_legacy_version:
                all_names.extend(emitted.endpoint_names)

        self._emit_root_init_base(body, all_names)

    def _emit_root_init_base(
        self, body: list[ast.stmt], all_names: list[str] | None = None
    ) -> None:
        """Emit the base root __init__.py content."""
        if all_names is None:
            all_names = []

        # Import and export the public client(s). In client/resource style the
        # method-carrying Client / AsyncClient live in _clients.py; otherwise the
        # infrastructure Client from client.py is the export.
        if self.client_style in ('client', 'resource'):
            body.append(
                ast.ImportFrom(
                    module='_clients',
                    names=[
                        ast.alias(name='AsyncClient', asname=None),
                        ast.alias(name='Client', asname=None),
                    ],
                    level=1,
                )
            )
            all_names.extend(['AsyncClient', 'Client'])
            if self.result_objects:
                body.append(
                    ast.ImportFrom(
                        module='_query',
                        names=[
                            ast.alias(name='AsyncQuery', asname=None),
                            ast.alias(name='Query', asname=None),
                        ],
                        level=1,
                    )
                )
                all_names.extend(['AsyncQuery', 'Query'])
        else:
            body.append(
                ast.ImportFrom(
                    module='client',
                    names=[ast.alias(name='Client', asname=None)],
                    level=1,
                )
            )
            all_names.append('Client')

        # Import and export BaseClient
        base_client_name = f'Base{self.client_class_name}'
        body.append(
            ast.ImportFrom(
                module='_client',
                names=[ast.alias(name=base_client_name, asname=None)],
                level=1,
            )
        )
        all_names.append(base_client_name)

        # The error hierarchy and enabled runtime helpers, as in the
        # single-module layout (``from my_pkg import NotFoundError``).
        body.extend(self.root_reexports)
        all_names.extend(self.root_reexport_names)

        # Import and export all models
        model_names = self._get_model_names()
        if model_names:
            body.append(
                ast.ImportFrom(
                    module='models',
                    names=[
                        ast.alias(name=name, asname=None)
                        for name in sorted(model_names)
                    ],
                    level=1,
                )
            )
            all_names.extend(model_names)

        # Add __all__
        unique_names = sorted(set(all_names))
        if unique_names:
            body.insert(0, _all(unique_names))

        # Write __init__.py
        init_path = self.output_dir / '__init__.py'
        if body:
            self._writer.write(body, init_path)

    def _get_model_names(self) -> list[str]:
        """Get model names from the typegen_types."""
        if not self._typegen_types:
            return []

        return [
            type_.name
            for type_ in self._typegen_types.values()
            if type_.name and type_.implementation_ast
        ]
