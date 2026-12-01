"""Code generation module for OtterAPI.

This module provides the main Codegen class that orchestrates the generation
of Python client code from OpenAPI specifications.
"""

import ast
import logging
import os
from collections.abc import Callable
from importlib.resources import files
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urljoin

from upath import UPath

from otterapi.codegen._features import all_features, write_enabled_features
from otterapi.codegen.ast_utils import (
    ImportCollector,
    _all,
    _assign,
    _class_def,
    _name,
    merge_imports,
)
from otterapi.codegen.auth import AuthScheme, collect_auth_schemes
from otterapi.codegen.client import (
    build_logging_setup,
    generate_api_error_hierarchy,
    generate_base_client_class,
    generate_client_stub,
    generate_type_adapter_cache,
)
from otterapi.codegen.client_layout import (
    build_client_module_body,
    build_resource_client_module_body,
)
from otterapi.codegen.emit import (
    EmitConfig,
    EmitSink,
    TypeResolver,
    build_endpoint_sink,
    build_endpoints_module_body,
    endpoint_function_defs,
)
from otterapi.codegen.schema import SchemaLoader
from otterapi.codegen.types import (
    Endpoint,
    Parameter,
    ResponseInfo,
    Type,
    TypeGenerator,
)
from otterapi.codegen.utils import (
    EXPORTED_ERROR_NAMES,
    ModuleWriter,
    OpenAPIProcessor,
    is_url,
    sanitize_identifier,
    to_attribute_name,
    to_env_var_name,
)
from otterapi.config import DocumentConfig
from otterapi.exceptions import (
    ConfigurationError,
    OutputError,
    SchemaValidationError,
    UnsupportedFeatureError,
)
from otterapi.openapi import OpenAPI, Operation

logger = logging.getLogger(__name__)


def _load_models_mixin_source() -> str:
    return (
        files('otterapi.codegen.runtime')
        .joinpath('_models_mixin.py')
        .read_text('utf-8')
    )


def _snapshot_directory(directory: UPath) -> dict[str, bytes]:
    """Read every file under *directory* into memory, keyed by relative path.

    Generated packages are a handful of Python source files, so holding them
    in memory costs less than the temp-directory bookkeeping the alternative
    would need -- and it works the same for a remote ``UPath``.
    """
    snapshot: dict[str, bytes] = {}
    for path in directory.rglob('*'):
        if path.is_file():
            snapshot[str(path.relative_to(directory))] = path.read_bytes()
    return snapshot


def _restore_directory(
    directory: UPath, snapshot: dict[str, bytes] | None, *, existed: bool
) -> None:
    """Put *directory* back the way it was before generation started.

    Best-effort: a failure here must not mask the generation error that
    triggered the rollback, and one stubborn file must not stop the rest from
    being restored, so each file is handled on its own and every failure is
    collected into a single warning.
    """
    failures: list[str] = []

    def attempt(action: Callable[[], object], path: UPath) -> None:
        try:
            action()
        except OSError as exc:
            failures.append(f'{path}: {exc}')

    if not existed:
        if directory.exists():
            _remove_tree(directory, failures)
    else:
        # Restore first, so a failure while cleaning up leaves the user's
        # files in place rather than deleted.
        for relative, content in (snapshot or {}).items():
            target = directory / relative

            def restore(target: UPath = target, content: bytes = content) -> None:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)

            attempt(restore, target)

        kept = set(snapshot or {})
        kept_dirs = {
            str(parent)
            for relative in kept
            for parent in PurePosixPath(relative).parents
        }
        for path in list(directory.rglob('*')):
            relative = path.relative_to(directory).as_posix()
            if path.is_file() and relative not in kept:
                attempt(path.unlink, path)
        for path in sorted(
            (p for p in directory.rglob('*') if p.is_dir()),
            key=lambda p: len(p.parts),
            reverse=True,
        ):
            if path.relative_to(directory).as_posix() not in kept_dirs:
                attempt(path.rmdir, path)

    if failures:
        logger.warning(
            'Could not fully roll back %s after a failed generation: %s',
            directory,
            '; '.join(failures),
        )


def _remove_tree(directory: UPath, failures: list[str]) -> None:
    """Delete *directory* and everything under it, noting what could not go."""
    for path in sorted(directory.rglob('*'), key=lambda p: len(p.parts), reverse=True):
        try:
            if path.is_file():
                path.unlink()
            else:
                path.rmdir()
        except OSError as exc:
            failures.append(f'{path}: {exc}')
    try:
        directory.rmdir()
    except OSError as exc:
        failures.append(f'{directory}: {exc}')


def _topo_sort_by_base_classes(
    types_list: list,
    model_names: set[str],
) -> list:
    """Return *types_list* re-ordered so every base class precedes its subclasses.

    ``get_sorted_types()`` uses field-level dependency edges.  When it breaks a
    field-level cycle it may place a subclass before its base class.
    ``from __future__ import annotations`` defers annotation evaluation, so
    field-level cycles are fine — but ``class Foo(Bar):`` base expressions are
    evaluated *eagerly* at class-definition time.  Inheritance always forms a
    DAG in Python (cycles are a ``TypeError``), so a simple DFS topological sort
    on base-class edges always terminates and produces a valid ordering.

    Types with no name (primitive aliases, etc.) are appended unchanged after
    the named types.
    """
    name_to_type: dict[str, object] = {t.name: t for t in types_list if t.name}

    def base_deps(t: object) -> set[str]:
        impl = t.implementation_ast  # type: ignore[attr-defined]
        if isinstance(impl, ast.Assign) and isinstance(impl.value, ast.Name):
            # ``Alias = Model`` needs ``Model`` defined first, like a base.
            return {impl.value.id} & name_to_type.keys()
        if not isinstance(impl, ast.ClassDef):
            return set()
        return {
            b.id for b in impl.bases if isinstance(b, ast.Name) and b.id in model_names
        }

    result: list = []
    visited: set[str] = set()

    def dfs(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        t = name_to_type.get(name)
        if t is None:
            return
        for base_name in base_deps(t):
            dfs(base_name)
        result.append(t)

    for t in types_list:
        if t.name:
            dfs(t.name)

    # Preserve unnamed entries (should be rare / none for ClassDef models)
    for t in types_list:
        if not t.name:
            result.append(t)

    return result


class Codegen(OpenAPIProcessor):
    """Main code generator for creating Python clients from OpenAPI specifications.

    This class orchestrates the entire code generation process, including:
    - Loading and validating OpenAPI schemas
    - Generating Pydantic models from schema definitions
    - Creating typed endpoint functions for API operations
    - Writing output files with proper imports and structure

    The generator supports OpenAPI 3.x specifications and produces
    fully typed Python code compatible with httpx2 for HTTP requests
    and Pydantic for data validation.

    Attributes:
        config: The DocumentConfig containing source and output settings.
        openapi: The loaded OpenAPI schema (populated after _load_schema).
        typegen: The TypeGenerator for creating Pydantic models.

    Example:
        >>> from otterapi.config import DocumentConfig
        >>> from otterapi.codegen.codegen import Codegen
        >>>
        >>> config = DocumentConfig(
        ...     source="https://api.example.com/openapi.json",
        ...     output="./client"
        ... )
        >>> codegen = Codegen(config)
        >>> codegen.generate()
        # Creates models.py and endpoints.py in ./client/

    Note:
        The schema is not loaded until generate() is called or
        _load_schema() is explicitly invoked.
    """

    def __init__(
        self,
        config: DocumentConfig,
        schema_loader: SchemaLoader | None = None,
        *,
        format_output: bool = True,
        validate_output: bool = True,
        generate_endpoints: bool = True,
        create_py_typed: bool = True,
        lenient: bool = False,
    ):
        """Initialize the code generator.

        Args:
            config: Configuration specifying source schema and output location.
            schema_loader: Optional custom schema loader. If not provided,
                          a default SchemaLoader will be created.
            format_output: Whether to format generated code with ruff/black.
            validate_output: Whether to validate generated code syntax.
            generate_endpoints: Whether to generate endpoint functions.
            create_py_typed: Whether to create a py.typed marker file.
            lenient: Whether to drop unrecognized, structurally-invalid fields
                from the input specification instead of failing validation.
                Ignored when a custom ``schema_loader`` is supplied.
        """
        super().__init__(None)
        self.config = config
        self.openapi: OpenAPI | None = None
        self.typegen: TypeGenerator | None = None
        self._cached_adapter: Any = None
        self._cached_extractor: Any = None
        self._schema_loader = schema_loader or SchemaLoader(lenient=lenient)
        self.format_output = format_output
        self.validate_output = validate_output
        self.generate_endpoints = generate_endpoints
        self.create_py_typed = create_py_typed

    @property
    def _writer(self) -> ModuleWriter:
        """Module writer bound to the current format, validation, and HTTP options."""
        return ModuleWriter(
            format_code=self.format_output,
            validate_code=self.validate_output,
            http_module=self.config.http_library,
        )

    @property
    def _adapter(self):
        """Facade over ``self.openapi`` that hides the parser's attribute shape.

        Cached per ``self.openapi`` instance so repeated accesses reuse the
        adapter while subclasses / tests that swap ``openapi`` still get a
        fresh one.
        """
        from otterapi.codegen._openapi_adapter import OpenAPIAdapter

        if self.openapi is None:
            raise RuntimeError(
                'Codegen.openapi is not loaded yet; call _load_schema() first.'
            )
        if (
            self._cached_adapter is None
            or self._cached_adapter.document is not self.openapi
        ):
            self._cached_adapter = OpenAPIAdapter(self.openapi)
        return self._cached_adapter

    def _load_schema(self) -> None:
        """Load and parse the OpenAPI schema from the configured source.

        This method loads the schema from a URL or file path, validates it
        against the OpenAPI specification, and initializes the type generator.

        After calling this method, self.openapi and self.typegen will be
        populated and ready for code generation.

        Raises:
            SchemaLoadError: If the schema cannot be loaded from the source.
            SchemaValidationError: If the schema is not valid OpenAPI.
        """
        self.openapi = self._schema_loader.load(self.config.source)
        self.typegen = TypeGenerator(
            self.openapi, pydantic_version=self.config.pydantic_version
        )

    def _operation_extractor(self):
        """Return an OperationExtractor bound to the loaded document and typegen.

        Built once and reused, like ``_adapter``: it is only rebuilt when the
        document, type generator or config it was bound to has been replaced
        (a reload, or a test swapping one in).
        """
        from otterapi.codegen._operations import OperationExtractor

        if self.typegen is None:
            raise RuntimeError(
                'TypeGenerator is not initialized; call _load_schema() first.'
            )
        adapter = self._adapter
        cached = self._cached_extractor
        if (
            cached is None
            or cached.adapter is not adapter
            or cached.typegen is not self.typegen
            or cached.config is not self.config
        ):
            cached = OperationExtractor(
                config=self.config,
                adapter=adapter,
                resolver=self._schema_resolver(),
                typegen=self.typegen,
            )
            self._cached_extractor = cached
        return cached

    def _extract_response_info(self, operation: Operation) -> dict[int, ResponseInfo]:
        return self._operation_extractor()._extract_response_info(operation)

    def _get_response_models(
        self, operation: Operation
    ) -> tuple[list[ResponseInfo], Type | None]:
        return self._operation_extractor()._get_response_models(operation)

    def _extract_operation_parameters(
        self,
        operation: Operation,
        path_item_parameters: list | None = None,
    ) -> list[Parameter]:
        return self._operation_extractor()._extract_operation_parameters(
            operation, path_item_parameters
        )

    def _generate_endpoints(self) -> list[Endpoint]:
        return self._operation_extractor()._generate_endpoints()

    def _auth_schemes(self) -> list[AuthScheme]:
        """Security schemes to wire into the generated client.

        Returns an empty list when the feature is switched off or the document
        declares no supported scheme, in which case no credential parameters
        and no ``_apply_auth`` method are emitted.
        """
        if not self.config.auth.enabled or self.openapi is None:
            return []
        env_prefix = self.config.auth.env_prefix
        if env_prefix is None:
            env_prefix = self._default_env_prefix()
        return collect_auth_schemes(
            self._adapter,
            env_prefix,
            self.config.auth.env_vars,
        )

    def _default_env_prefix(self) -> str:
        """Credential env-var prefix derived from the generated package name.

        ``./petstore_client`` gives ``PETSTORE_CLIENT``.  When the output path
        has no usable final component (``.``), the client class name is used.
        A leading digit gets a ``_`` (``./3scale`` gives ``_3SCALE``), as for
        module names, since a shell variable cannot start with one.
        """
        prefix = to_env_var_name(UPath(self.config.output).name) or to_env_var_name(
            self._get_client_class_name()
        )
        return f'_{prefix}' if prefix[:1].isdigit() else prefix

    def _is_absolute_url(self, url: str) -> bool:
        """Check if a URL is absolute (has scheme and netloc)."""
        return is_url(url)

    def _resolve_base_url(self) -> str:
        """Resolve the base URL from config or OpenAPI spec.

        If the server URL in the spec is relative, it is resolved against the
        source URL when the spec was loaded from one. A spec loaded from a file
        has nothing to resolve against, so the relative URL is kept as the
        client default and the caller is told to pass an absolute base URL --
        a relative server (``/``) is valid OpenAPI and common in specs served
        from a doc endpoint, so it must not fail generation.

        Returns:
            The base URL to use for API requests.

        Raises:
            ConfigurationError: If no base URL can be determined.
            UnsupportedFeatureError: If the document declares multiple servers
                and no ``base_url`` is configured.
        """
        # Config base_url takes precedence
        if self.config.base_url:
            return self.config.base_url

        # Fetch declared servers through the adapter.
        servers = self._adapter.servers()
        if not servers:
            raise ConfigurationError(
                'No base url provided. Pass an absolute base URL with -b/--base-url, '
                'set base_url in the otterapi config, or make sure the OpenAPI '
                'document contains a valid servers section'
            )

        # Only support single server
        if len(servers) > 1:
            raise UnsupportedFeatureError(
                'Multiple servers are not supported',
                suggestion='Pick one by passing -b/--base-url or by setting base_url in the otterapi config.',
            )

        server = servers[0]
        baseurl = server.url
        if server.variables:
            for name, variable in server.variables.items():
                baseurl = baseurl.replace(f'{{{name}}}', variable.default)

        if not baseurl:
            raise ConfigurationError(
                'No base url provided. Pass an absolute base URL with -b/--base-url, '
                'set base_url in the otterapi config, or make sure the OpenAPI '
                'document contains a valid servers section'
            )

        # Check if the server URL is relative
        if not self._is_absolute_url(baseurl):
            # Try to resolve against the source URL if it's a URL
            source = self.config.source
            if self._is_absolute_url(source):
                # Resolve relative server URL against the source URL
                resolved_url = urljoin(source, baseurl)
                logger.info(
                    f"Resolved relative server URL '{baseurl}' to '{resolved_url}' "
                    f"using source URL '{source}'"
                )
                return resolved_url

            # Source is a file path: there is no origin to resolve against.
            # Keep the relative URL as the generated default -- the client is
            # usable as soon as the caller supplies an absolute base URL.
            logger.warning(
                f"Server URL '{baseurl}' is relative and the OpenAPI spec was "
                f'loaded from a file, so it cannot be resolved to an absolute '
                f'URL. The generated client defaults to it as-is; pass an '
                f'absolute base URL with -b/--base-url (or set base_url in the '
                f'otterapi config) to bake one in, or pass base_url= when '
                f'constructing the client.'
            )

        return baseurl

    def _generate_endpoint_file(
        self, path: UPath, endpoints: list[Endpoint]
    ) -> tuple[set[str], list[EmitSink]]:
        """Generate the endpoints Python file with standalone functions.

        Returns ``(exported_names, sinks)`` so callers can pass them directly
        to ``_generate_init_file`` and ``_generate_client_layout_file`` without
        recomputing or relying on hidden instance state.
        """
        assert self.typegen is not None
        emit_config = EmitConfig.from_document(self.config)
        resolver = TypeResolver(self.typegen.types)
        sink = build_endpoint_sink(endpoints, emit_config, resolver)
        body, names = build_endpoints_module_body(
            endpoints,
            emit_config,
            resolver,
            reexport_models=self.config.reexport_models,
            reexport_model_exclude_patterns=self.config.reexport_model_exclude_patterns,
            sink=sink,
        )
        self._writer.write(body, path)
        return set(names), [sink]

    def _generate_client_layout_file(
        self,
        directory: UPath,
        endpoints: list[Endpoint],
        *,
        sinks: list[EmitSink] | None = None,
        module_of: dict[str, str] | None = None,
    ) -> None:
        """Emit ``_clients.py`` with ``Client`` / ``AsyncClient`` classes.

        Their methods delegate to the generated free functions (passing
        ``client=self``), giving a class-namespaced surface without the
        ``async_`` name prefix. With ``client_style="resource"`` the methods are
        grouped into resource sub-clients (``client.users.get(...)``).

        ``module_of`` / ``resource_of`` are supplied in split mode so each method
        calls its function's split module; otherwise every function comes from the
        single endpoints module.
        """
        assert self.typegen is not None
        resolver = TypeResolver(self.typegen.types)
        # Wrap the function defs the endpoint sinks already hold rather than
        # running every feature builder over every endpoint a second time.
        active_sinks = sinks or [
            build_endpoint_sink(
                endpoints, EmitConfig.from_document(self.config), resolver
            )
        ]
        function_defs = [
            fn for sink in active_sinks for fn in endpoint_function_defs(sink)
        ]
        owner_of: dict[str, Endpoint] = {}
        variant_of: dict[str, str] = {}
        sink_imports: dict[str, set[str]] = {}
        for sink in active_sinks:
            owner_of.update(sink.owners)
            variant_of.update(sink.variants)
            merge_imports(sink_imports, sink.imports.as_dict())
        endpoints_module = self.config.endpoints_file.replace('.py', '')
        # BaseClient.__init__ assigns one attribute per auth scheme; a method
        # or resource accessor of that name must not shadow it.
        auth_members = frozenset(s.python_name for s in self._auth_schemes())

        if self.config.client_style == 'resource':
            resource_path_of = self._resource_path_of(owner_of)
            method_name_of = None
            if self.config.resource_naming == 'operation_id':
                method_name_of = self._operation_id_method_names(owner_of)
            body, _class_names = build_resource_client_module_body(
                function_defs,
                resolver,
                resource_path_of,
                owner_of=owner_of,
                variant_of=variant_of,
                sink_imports=sink_imports,
                base_client_name='Client',
                endpoints_module=endpoints_module,
                module_of=module_of,
                use_query=self.config.result_objects,
                method_name_of=method_name_of,
                reserved_members=auth_members,
            )
        else:
            body, _class_names = build_client_module_body(
                function_defs,
                resolver,
                owner_of=owner_of,
                variant_of=variant_of,
                sink_imports=sink_imports,
                base_client_name='Client',
                endpoints_module=endpoints_module,
                module_of=module_of,
                use_query=self.config.result_objects,
                reserved_members=auth_members,
            )
        self._writer.write(body, directory / '_clients.py')

    def _resource_path_of(
        self, owner_of: dict[str, Endpoint]
    ) -> dict[str, tuple[str, ...]]:
        """Map each generated function name to its nested resource path.

        The path is a tuple of segments (``('identity', 'users')`` ->
        ``client.identity.users``), derived per ``resource_naming``. An empty
        tuple means the method lives directly on the client.
        """
        mode = self.config.resource_naming
        per_endpoint: dict[int, tuple[str, ...]] = {}
        result: dict[str, tuple[str, ...]] = {}
        for fn_name, endpoint in owner_of.items():
            key = id(endpoint)
            if key not in per_endpoint:
                per_endpoint[key] = self._resource_segments(endpoint, mode)
            result[fn_name] = per_endpoint[key]
        return result

    def _resource_segments(self, endpoint: Endpoint, mode: str) -> tuple[str, ...]:
        if mode == 'path':
            return self._path_resource_segments(endpoint.path)
        if mode == 'operation_id':
            return self._operation_id_resource_segments(endpoint)
        # 'tag' (default): reuse the module_split strategy (usually one level).
        from otterapi.codegen.splitting import ModuleMapResolver

        resolved = ModuleMapResolver(self.config.module_split).resolve(
            endpoint.path, endpoint.method, endpoint.tags
        )
        return tuple(resolved.module_path) or ('common',)

    def _path_resource_segments(self, path: str) -> tuple[str, ...]:
        """Nested resource path from URL segments (params dropped, prefix stripped)."""
        from otterapi.codegen.splitting import strip_global_prefixes

        stripped = strip_global_prefixes(
            path, self.config.module_split.global_strip_prefixes
        )
        segments: list[str] = []
        for seg in stripped.split('/'):
            if not seg or (seg.startswith('{') and seg.endswith('}')):
                continue
            cleaned = to_attribute_name(seg.replace('{', '').replace('}', ''))
            if cleaned:
                segments.append(cleaned)
        return tuple(segments) or ('common',)

    @staticmethod
    def _operation_id_parts(endpoint: Endpoint) -> list[str]:
        """The operationId's hierarchy (``.`` / ``/``) as attribute names."""
        raw = (endpoint.operation_id or '').replace('/', '.').split('.')
        return [part for part in (to_attribute_name(p) for p in raw if p) if part]

    @classmethod
    def _operation_id_resource_segments(cls, endpoint: Endpoint) -> tuple[str, ...]:
        """Nested resource path from the operationId hierarchy (``.`` / ``/``).

        All but the last part form the resource path; the last part names the
        method (see :meth:`_operation_id_method_names`). A flat operationId (no
        separator) yields an empty path -> the method lives on the client.
        """
        return tuple(cls._operation_id_parts(endpoint)[:-1])

    @classmethod
    def _operation_id_method_names(
        cls, owner_of: dict[str, Endpoint]
    ) -> dict[str, str]:
        """``{endpoint function name: method name}`` for ``resource_naming=operation_id``.

        A hierarchical operationId declares its method name itself -- the last
        part: ``identity.users.get`` -> ``client.identity.users.get()`` -- so it
        is used verbatim rather than the flattened ``identity_users_get``. It
        depends on nothing but the operation's own operationId, so adding an
        operation never renames an existing method. Should two operations in the
        same resource declare the same name, both keep their full function names
        instead of one winning by order. Flat operationIds are left out (their
        function name already is the operationId).
        """
        declared: dict[tuple[str, ...], dict[str, list[str]]] = {}
        for endpoint in {id(e): e for e in owner_of.values()}.values():
            parts = cls._operation_id_parts(endpoint)
            if len(parts) < 2:
                continue
            by_name = declared.setdefault(tuple(parts[:-1]), {})
            by_name.setdefault(parts[-1], []).append(endpoint.sync_fn_name)
        names: dict[str, str] = {}
        for by_name in declared.values():
            for method, fn_names in by_name.items():
                if len(fn_names) == 1:
                    names[fn_names[0]] = method
        return names

    @staticmethod
    def _split_module_of(split_modules: list) -> dict[str, str]:
        """Map each function to the dotted module it was split into (for imports)."""
        module_of: dict[str, str] = {}
        for module in split_modules:
            dotted = '.'.join(module.module_path)
            for fn_name in module.endpoint_names:
                module_of[fn_name] = dotted
        return module_of

    @staticmethod
    def _inject_html_repr_mixin(impl: ast.stmt, all_model_names: set[str]) -> ast.stmt:
        """Prepend ``_HtmlReprMixin`` as the first base of a model ClassDef.

        This makes each model render as an HTML table in Jupyter without
        touching the per-model implementation_ast (which is exec'd in unit
        tests).  Injection is skipped when a base is itself a generated model:
        that base already gets ``_HtmlReprMixin``, so adding it again would
        produce an unresolvable MRO (e.g. ``Child(_HtmlReprMixin, Parent)``
        where ``Parent`` is already ``Child(_HtmlReprMixin, BaseModel)``).
        """
        if not isinstance(impl, ast.ClassDef):
            return impl
        has_model_base = any(
            isinstance(b, ast.Name) and b.id in all_model_names for b in impl.bases
        )
        if has_model_base:
            return impl
        return _class_def(
            name=impl.name,
            bases=[
                ast.Name(id='_HtmlReprMixin', ctx=ast.Load()),
                *impl.bases,
            ],
            body=impl.body,
            keywords=impl.keywords,
            decorator_list=impl.decorator_list,
        )

    def _forward_ref_rebuild_stmts(self, all_names: set[str]) -> list[ast.stmt]:
        """Emit ``model_rebuild()`` / ``update_forward_refs()`` for cyclic models.

        Cyclic models need an explicit rebuild so Pydantic can resolve the
        forward references introduced by ``from __future__ import annotations``
        and self-referential schemas.
        """
        assert self.typegen is not None
        method = (
            'update_forward_refs'
            if self.typegen.pydantic_version == 1
            else 'model_rebuild'
        )
        cyclic = self.typegen.cyclic_models
        stmts: list[ast.stmt] = []
        for model_name in sorted(cyclic):
            if model_name in all_names:
                stmts.append(
                    ast.Expr(
                        ast.Call(
                            func=ast.Attribute(
                                value=ast.Name(id=model_name, ctx=ast.Load()),
                                attr=method,
                                ctx=ast.Load(),
                            ),
                            args=[],
                            keywords=[],
                        )
                    )
                )
        return stmts

    def _generate_models_file(self, path: UPath) -> None:
        """Generate the models Python file with Pydantic models.

        Args:
            path: Path where the models file should be written.
        """
        if self.typegen is None:
            raise RuntimeError(
                'TypeGenerator is not initialized; call _load_schema() first.'
            )

        body: list[ast.stmt] = []
        import_collector = ImportCollector()
        all_names = set()

        # Names of all types that will get _HtmlReprMixin injected.  Used
        # below to skip re-injection for classes whose base is already a
        # generated model (which would cause an MRO conflict).
        all_model_names: set[str] = {
            type_.name
            for type_ in self.typegen.types.values()
            if type_.name and isinstance(type_.implementation_ast, ast.ClassDef)
        }

        # Emit types in dependency order (dependencies before dependents) so
        # that forward references in field annotations resolve at class-creation
        # time.  get_sorted_types() returns dependents-first; reversing gives
        # the dependencies-first order needed for correct emission.
        # Types not reachable from get_sorted_types (e.g. orphaned names) are
        # appended at the end via the seen-set guard.
        sorted_types = list(reversed(self.typegen.get_sorted_types()))
        seen: set[str] = {t.name for t in sorted_types if t.name}
        for extra in self.typegen.types.values():
            if extra.name not in seen:
                sorted_types.append(extra)

        # Re-sort to guarantee every base class precedes every subclass.
        # get_sorted_types() uses field-level dependencies; when it breaks a
        # field-level cycle it may place a subclass before its base class.
        # from __future__ import annotations makes field-type annotations lazy,
        # but base classes in `class Foo(Base):` are evaluated EAGERLY, so the
        # ordering of ClassDef nodes in the emitted file must respect the
        # inheritance DAG.  Python forbids inheritance cycles, so this sort
        # always terminates.
        sorted_types = _topo_sort_by_base_classes(sorted_types, all_model_names)

        for type_ in sorted_types:
            if type_.implementation_ast:
                impl = type_.implementation_ast
                # Inject _HtmlReprMixin as the first base of every model class so
                # it renders as an HTML table in Jupyter.
                impl = self._inject_html_repr_mixin(impl, all_model_names)
                body.append(impl)
                if type_.name:
                    all_names.add(type_.name)

                # Collect imports from implementation and annotations
                import_collector.add_imports(type_.implementation_imports)
                import_collector.add_imports(type_.annotation_imports)

        # Emit model_rebuild() / update_forward_refs() for cyclic models so
        # that Pydantic can resolve the forward references introduced by
        # from __future__ import annotations and self-referential schemas.
        body.extend(self._forward_ref_rebuild_stmts(all_names))

        # Prepend the _HtmlReprMixin helper (defines _repr_html_ for Jupyter)
        body[0:0] = ast.parse(_load_models_mixin_source()).body

        # Add __all__ export
        body.insert(0, _all(sorted(all_names)))

        # Add all imports at the beginning
        for import_stmt in import_collector.to_ast():
            body.insert(0, import_stmt)

        # from __future__ import annotations must be the very first statement
        # so forward references in type annotations resolve lazily.  This is
        # required when cyclic models refer to each other before their class
        # bodies are fully defined.
        body.insert(
            0,
            ast.ImportFrom(
                module='__future__',
                names=[ast.alias(name='annotations')],
                level=0,
            ),
        )

        self._writer.write(body, path)

    def generate(self):
        """Generate the client, leaving the output directory untouched on failure.

        Generation writes many files and can fail partway through -- an
        unresolvable relative server URL, a schema the type generator rejects,
        a validation error on an emitted module. Without the rollback below,
        the user is left with a half-written package that imports but is
        wrong, which is worse than no package at all.

        Returns:
            The list of generated file paths, relative to the output directory.

        Raises:
            OutputError: If a file or directory cannot be written (the
                ``OSError`` is its ``__cause__``).
        """
        self._load_schema()

        if self.openapi is None:
            raise RuntimeError(
                'OpenAPI document was not loaded; _load_schema() failed silently.'
            )

        if not self._adapter.has_paths():
            raise SchemaValidationError(
                self.config.source,
                errors=['OpenAPI spec has no paths to generate endpoints from'],
            )

        directory = UPath(self.config.output)
        existed = directory.exists()
        # Snapshot rather than generate-then-swap: client.py is deliberately
        # preserved across runs, as is anything else the user keeps in the
        # output directory, and a swap would discard both.
        try:
            snapshot = _snapshot_directory(directory) if existed else None
        except OSError as exc:
            path = str(exc.filename) if exc.filename else str(directory)
            raise OutputError(path, cause=exc) from exc

        try:
            return self._generate_into(directory)
        except OSError as exc:
            # Writes not routed through ModuleWriter (directories, py.typed,
            # runtime helper modules, the client.py stub).
            _restore_directory(directory, snapshot, existed=existed)
            path = str(exc.filename) if exc.filename else str(directory)
            raise OutputError(path, cause=exc) from exc
        except BaseException:
            _restore_directory(directory, snapshot, existed=existed)
            raise

    def _generate_into(self, directory: UPath):
        """Write every generated file into *directory*."""
        directory.mkdir(parents=True, exist_ok=True)

        if not os.access(str(directory), os.W_OK):
            raise OutputError(
                str(directory),
                cause=PermissionError(f'Directory {directory} is not writable'),
            )

        generated_files: list[str] = []
        output_name = self.config.output

        # Stage 1: extract endpoints (also registers inline request/response/
        # parameter schemas on self.typegen).
        endpoints = self._generate_endpoints()

        # Stage 2: emit models.py (depends on Stage 1 having registered all
        # inline models).
        models_file = directory / self.config.models_file
        self._generate_models_file(models_file)
        generated_files.append(f'{output_name}/{self.config.models_file}')

        base_url = self._resolve_base_url()

        # Stage 3: emit enabled runtime helper modules (_pagination, _export, ...).
        for written in write_enabled_features(self.config, directory, all_features()):
            generated_files.append(f'{output_name}/{written.name}')

        client_name = self._get_client_class_name()
        client_style = self.config.client_style

        # Stage 4: emit endpoint module(s) (split or single-file).
        split_modules: list = []
        endpoint_sinks: list[EmitSink] = []
        endpoint_names: set[str] = set()
        if self.generate_endpoints:
            if self.config.module_split.enabled:
                (
                    split_files,
                    split_modules,
                    endpoint_sinks,
                ) = self._generate_split_endpoints(
                    directory, models_file, endpoints, client_name
                )
                generated_files.extend(split_files)
            else:
                endpoints_file = directory / self.config.endpoints_file
                endpoint_names, endpoint_sinks = self._generate_endpoint_file(
                    endpoints_file, endpoints
                )
                generated_files.append(f'{output_name}/{self.config.endpoints_file}')

        # Stage 5: emit _client.py, client.py stub, and optional _clients.py.
        client_files = self._generate_client_file(
            directory, endpoints, base_url, client_name
        )
        generated_files.extend(client_files)

        if self.generate_endpoints and client_style in ('client', 'resource'):
            module_of = (
                self._split_module_of(split_modules)
                if self.config.module_split.enabled
                else None
            )
            self._generate_client_layout_file(
                directory,
                endpoints,
                sinks=endpoint_sinks,
                module_of=module_of,
            )
            generated_files.append(f'{output_name}/_clients.py')

        # Stage 6: emit package __init__.py (split mode writes its own) and py.typed.
        if not self.config.module_split.enabled:
            self._generate_init_file(directory, endpoint_names, client_name)
            generated_files.append(f'{output_name}/__init__.py')

        if self.create_py_typed:
            py_typed = directory / 'py.typed'
            py_typed.touch()
            generated_files.append(f'{output_name}/py.typed')

        return generated_files

    @staticmethod
    def _add_reexport(
        body: list[ast.stmt],
        all_names: list[str],
        module: str,
        names: list[str],
    ) -> None:
        """Append ``from .<module> import <names>`` and record them for ``__all__``.

        No-op when ``names`` is empty so callers can pass conditionally-built
        export lists without guarding each one.
        """
        if not names:
            return
        body.append(
            ast.ImportFrom(
                module=module,
                names=[ast.alias(name=n, asname=None) for n in names],
                level=1,
            )
        )
        all_names.extend(names)

    def _add_feature_reexports(
        self, body: list[ast.stmt], all_names: list[str]
    ) -> None:
        """Re-export runtime helpers from any enabled feature modules.

        Keeps the package's public surface entirely in __init__.py; the
        underscore-prefixed feature files remain the "regenerated, do not edit"
        source of truth that users never import from directly.
        """
        if self.config.pagination.enabled:
            self._add_reexport(
                body,
                all_names,
                '_pagination',
                [
                    'paginate_offset',
                    'paginate_offset_async',
                    'paginate_cursor',
                    'paginate_cursor_async',
                    'paginate_page',
                    'paginate_page_async',
                    'iterate_offset',
                    'iterate_offset_async',
                    'iterate_cursor',
                    'iterate_cursor_async',
                    'iterate_page',
                    'iterate_page_async',
                    'Page',
                    'AsyncPage',
                ],
            )
        if self.config.export.enabled:
            self._add_reexport(
                body,
                all_names,
                '_export',
                [
                    'export',
                    'export_async',
                    'to_csv',
                    'to_csv_async',
                    'to_tsv',
                    'to_tsv_async',
                    'to_jsonl',
                    'to_jsonl_async',
                    'to_parquet',
                    'to_parquet_async',
                ],
            )
        if self.config.dataframe.enabled:
            df_exports: list[str] = []
            if self.config.dataframe.pandas:
                df_exports.append('to_pandas')
            if self.config.dataframe.polars:
                df_exports.append('to_polars')
            self._add_reexport(body, all_names, '_dataframe', df_exports)
        self._add_reexport(
            body,
            all_names,
            '_concurrency',
            ['run_concurrently', 'run_concurrently_async', 'run_sync'],
        )
        if self.config.request_body.flatten or self.config.request_body.paths:
            # Callers need NOTSET to build a flattened call programmatically,
            # e.g. passing a value or the sentinel from a conditional.
            self._add_reexport(body, all_names, '_serialization', ['NOTSET', 'NotSet'])

    def _generate_init_file(
        self,
        directory: UPath,
        endpoint_names: set[str],
        client_class_name: str,
    ) -> None:
        """Generate __init__.py with all exports for non-split mode."""
        body: list[ast.stmt] = []
        all_names: list[str] = []

        # Re-export endpoints, the Client, and the error hierarchy. In
        # client_style="client" the public surface is the Client / AsyncClient
        # classes (whose methods wrap the functions) rather than the free
        # functions, which stay in endpoints.py as the implementation.
        # ``_clients.py`` only exists when endpoints were generated, so without
        # them fall back to the plain ``Client`` re-export.
        client_style = self.config.client_style
        if not self.generate_endpoints:
            client_style = 'functions'
        if endpoint_names and client_style == 'functions':
            self._add_reexport(
                body,
                all_names,
                self.config.endpoints_file.replace('.py', ''),
                sorted(endpoint_names),
            )
        if client_style in ('client', 'resource'):
            self._add_reexport(body, all_names, '_clients', ['AsyncClient', 'Client'])
            if self.config.result_objects:
                self._add_reexport(body, all_names, '_query', ['AsyncQuery', 'Query'])
        else:
            self._add_reexport(body, all_names, 'client', ['Client'])
        # BaseClient + the full error hierarchy from _client.py so users can
        # ``from my_pkg import NotFoundError`` without reaching into the
        # underscore-prefixed runtime module.
        self._add_reexport(
            body,
            all_names,
            '_client',
            [f'Base{client_class_name}', *EXPORTED_ERROR_NAMES],
        )

        # Re-export runtime helpers from enabled feature modules.
        self._add_feature_reexports(body, all_names)

        # Re-export model classes from the models module.
        assert self.typegen is not None
        all_model_names = {
            type_.name
            for type_ in self.typegen.types.values()
            if type_.name and type_.implementation_ast
        }
        self._add_reexport(
            body,
            all_names,
            self.config.models_file.replace('.py', ''),
            sorted(all_model_names),
        )

        # Add __all__ at the beginning
        body.insert(0, _all(sorted(set(all_names))))

        # Write __init__.py
        init_path = directory / '__init__.py'
        self._writer.write(body, init_path)

    def _generate_split_endpoints(
        self,
        directory: UPath,
        models_file: UPath,
        endpoints: list[Endpoint],
        client_class_name: str,
    ) -> tuple[list[str], list, list[EmitSink]]:
        """Generate split endpoint modules based on configuration.

        Args:
            directory: Output directory.
            models_file: Path to the models file.
            endpoints: List of Endpoint objects.
            client_class_name: Name of the client class (e.g., 'SwaggerPetstoreOpenAPI30Client').

        Returns:
            A tuple of (relative file paths, emitted modules, emitted sinks).
            The emitted modules carry each module's path + function names, used
            to route client-style methods to their function's module, and the
            sinks carry the emitted function defs for ``_clients.py``.
        """
        from otterapi.codegen.splitting import (
            ModuleTreeBuilder,
            SplitModuleEmitter,
        )

        # Build the module tree. Endpoint modules share the package root with
        # the generated files, so their names must not collide with them.
        reserved = frozenset(
            {
                self.config.models_file.removesuffix('.py'),
                self.config.endpoints_file.removesuffix('.py'),
                'endpoints',
                'client',
                '_client',
                '_clients',
                '__init__',
                *(f.module_filename.removesuffix('.py') for f in all_features()),
            }
        )
        builder = ModuleTreeBuilder(self.config.module_split, reserved)
        tree = builder.build(endpoints)

        # Emit the split modules
        # The root package re-exports the error hierarchy and enabled runtime
        # helpers in split mode too, exactly as the single-module layout does.
        root_reexports: list[ast.stmt] = []
        root_reexport_names: list[str] = []
        self._add_reexport(
            root_reexports, root_reexport_names, '_client', list(EXPORTED_ERROR_NAMES)
        )
        self._add_feature_reexports(root_reexports, root_reexport_names)

        emitter = SplitModuleEmitter(
            config=self.config.module_split,
            output_dir=directory,
            models_file=models_file,
            models_import_path=self.config.models_import_path,
            client_class_name=client_class_name,
            dataframe_config=self.config.dataframe,
            pagination_config=self.config.pagination,
            response_unwrap_config=self.config.response_unwrap,
            export_config=self.config.export,
            generate_sync=self.config.generate_sync,
            generate_async=self.config.generate_async,
            client_style=self.config.client_style,
            result_objects=self.config.result_objects,
            reexport_models=self.config.reexport_models,
            reexport_model_exclude_patterns=self.config.reexport_model_exclude_patterns,
            root_reexports=root_reexports,
            root_reexport_names=root_reexport_names,
            format_output=self.format_output,
            validate_output=self.validate_output,
            http_module=self.config.http_library,
            raw_response=self.config.raw_response,
        )

        assert self.typegen is not None
        emitted = emitter.emit(
            tree=tree,
            typegen_types=self.typegen.types,
        )
        emitted_sinks = list(emitter.emitted_sinks)

        # Collect generated file paths
        output_name = self.config.output
        generated_files = []
        for module in emitted:
            # Both sides may be UPath; PurePath.relative_to's overloads only
            # cover str / os.PathLike, which UPath satisfies at runtime.
            rel_path = str(module.path.relative_to(str(directory)))
            generated_files.append(f'{output_name}/{rel_path}')

        # Add __init__.py files
        generated_files.append(f'{output_name}/__init__.py')

        return generated_files, emitted, emitted_sinks

    def _get_client_class_name(self) -> str:
        """Get the client class name from config or derive from API title."""
        if self.config.client_class_name:
            return self.config.client_class_name

        # Derive from API title (via the adapter so the parser's attribute
        # shape stays encapsulated).
        if self.openapi is not None and self._adapter.title():
            title = self._adapter.title()
            # Convert to PascalCase and add Client suffix
            name = sanitize_identifier(title, escape_keywords=False)
            if not name.endswith('Client'):
                name = f'{name}Client'
            return name

        return 'APIClient'

    def _generate_client_file(
        self,
        directory: UPath,
        endpoints: list[Endpoint],
        base_url: str,
        client_name: str,
    ) -> list[str]:
        """Generate the client class files.

        Generates:
        - _client.py: Always regenerated, contains BaseClient class
        - client.py: Created once if missing, user can customize
        - _dataframe.py: Generated if DataFrame methods are enabled

        Args:
            directory: Output directory.
            endpoints: List of Endpoint objects.
            base_url: Default base URL from spec.
            client_name: Name for the client class.

        Returns:
            List of relative paths to generated files.
        """
        base_client_name = f'Base{client_name}'

        output_name = self.config.output
        generated_files = []

        # Generate base client class (infrastructure only, no endpoint methods)
        class_ast, client_imports = generate_base_client_class(
            class_name=base_client_name,
            default_base_url=base_url,
            default_timeout=30.0,
            pydantic_version=self.config.pydantic_version,
            auth_schemes=self._auth_schemes(),
        )

        # Build the _client.py file
        body: list[ast.stmt] = []
        import_collector = ImportCollector()
        import_collector.add_imports(client_imports)
        # Request logging: the auth names to redact, and the <CLIENT>_LOG opt-in.
        logging_stmts, logging_imports = build_logging_setup(
            client_name, self._auth_schemes()
        )
        import_collector.add_imports(logging_imports)

        # No model imports needed in _client.py anymore - models are imported in module files

        # Add other imports
        for import_stmt in import_collector.to_ast():
            body.insert(0, import_stmt)

        # Add __all__ export (include the full per-status error hierarchy
        # so users can ``from .<pkg>._client import NotFoundError`` etc.).
        body.append(_all(sorted([base_client_name, *EXPORTED_ERROR_NAMES])))
        body.extend(logging_stmts)

        # Add the BaseAPIError + per-status subclass hierarchy.
        body.extend(generate_api_error_hierarchy())

        # Add APIError = BaseAPIError alias for internal use
        body.append(_assign(_name('APIError'), _name('BaseAPIError')))

        body.extend(generate_type_adapter_cache())

        # Add the client class
        body.append(class_ast)

        # Write _client.py (always regenerated)
        client_file = directory / '_client.py'
        self._writer.write(body, client_file)
        generated_files.append(f'{output_name}/_client.py')

        # Generate client.py stub (only if it doesn't exist)
        user_client_file = directory / 'client.py'
        if not user_client_file.exists():
            stub_content = generate_client_stub(
                class_name=client_name,
                base_class_name=base_client_name,
                module_name='_client',
            )
            user_client_file.write_text(stub_content, encoding='utf-8')
            generated_files.append(f'{output_name}/client.py')

        return generated_files
