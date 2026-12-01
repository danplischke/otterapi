"""OpenAPI operation extraction for OtterAPI code generation.

Translates parsed OpenAPI paths and operations into :class:`Endpoint`
descriptors (parameters, request bodies, response models, naming, and
versioning metadata) so :class:`~otterapi.codegen.codegen.Codegen` can focus on
orchestrating file emission.
"""

from __future__ import annotations

import ast
import fnmatch
import logging
from typing import Any, Literal, cast

from otterapi.codegen._openapi_adapter import OpenAPIAdapter
from otterapi.codegen.ast_utils import HTTP_MODULE, _name, _union_expr
from otterapi.codegen.naming import path_based_name
from otterapi.codegen.schema import SchemaResolver
from otterapi.codegen.types import (
    BodyField,
    Endpoint,
    Parameter,
    RequestBodyInfo,
    ResponseInfo,
    Type,
    TypeGenerator,
)
from otterapi.codegen.utils import (
    capitalize,
    sanitize_identifier,
    sanitize_parameter_field_name,
)
from otterapi.config import DocumentConfig
from otterapi.exceptions import ConfigurationError
from otterapi.openapi.constants import MediaType, base_media_type, is_json_media_type
from otterapi.openapi.v3_2.v3_2 import (
    Operation,
    Parameter as OpenAPIParameter,
    Reference,
)

logger = logging.getLogger(__name__)


#: Default ``style`` per parameter location, per the OpenAPI specification.
_DEFAULT_PARAM_STYLE = {
    'query': 'form',
    'cookie': 'form',
    'path': 'simple',
    'header': 'simple',
}


def _resolve_param_serialization(param: OpenAPIParameter) -> tuple[str, bool]:
    """Resolve a parameter's ``(style, explode)`` against the spec defaults.

    ``explode`` defaults to ``True`` for ``form`` and ``False`` for every other
    style, so it cannot be defaulted without first knowing the style.
    """
    style = getattr(param, 'style', None) or _DEFAULT_PARAM_STYLE.get(param.in_, 'form')
    explode = getattr(param, 'explode', None)
    if explode is None:
        explode = style == 'form'
    return style, bool(explode)


def _field_from_annassign(node: ast.AnnAssign) -> BodyField | None:
    """Read one model field off its ``AnnAssign``, or None if unreadable.

    A field is optional exactly when its ``Field(...)`` call carries a
    ``default`` -- which is how ``_create_pydantic_field`` writes it -- and its
    input key is the ``alias`` when one was needed to reach a name that is not
    a Python identifier.
    """
    if not isinstance(node.target, ast.Name) or node.annotation is None:
        return None

    name = node.target.id
    wire_name = name
    required = node.value is None

    if isinstance(node.value, ast.Call):
        keywords = {kw.arg: kw.value for kw in node.value.keywords if kw.arg}
        required = 'default' not in keywords
        alias = keywords.get('alias')
        if isinstance(alias, ast.Constant) and isinstance(alias.value, str):
            wire_name = alias.value

    return BodyField(
        name=name,
        wire_name=wire_name,
        annotation_ast=node.annotation,
        required=required,
    )


def _disambiguate_flattened_fields(
    parameters: list[Parameter], fields: list[BodyField]
) -> None:
    """Rename flattened body fields that collide with a real parameter.

    A body field named ``status`` and a query parameter named ``status`` would
    otherwise emit a function with a duplicate argument.  The parameter keeps
    its name -- it is the one tied to a URL -- and the body field gains a
    ``_body`` suffix.  ``wire_name`` is untouched, so the payload is unchanged.
    """
    taken = {p.name_sanitized for p in parameters}
    for field in fields:
        if field.name not in taken:
            taken.add(field.name)
            continue
        candidate = f'{field.name}_body'
        suffix = 2
        while candidate in taken:
            candidate = f'{field.name}_body_{suffix}'
            suffix += 1
        field.name = candidate
        taken.add(candidate)


def _pascal(name: str) -> str:
    return capitalize(sanitize_identifier(name, escape_keywords=False))


def _parameter_model_name(
    param_or_ref: Any, owner: str, param_name: str, location: str | None = None
) -> str:
    """Model name for a parameter's inline object schema.

    Derived from the parameter itself rather than the order schemas are met
    in, so adding a schema never renames another: ``{Owner}{Param}Param``,
    where the owner is the operation's function name (or the path, for a
    path-level parameter), or ``{Component}Param`` for a
    ``#/components/parameters`` reference shared between operations. When one
    name occurs in several locations of an operation, ``location`` is included
    (``{Owner}{Location}{Param}Param``) so the names do not depend on order.
    """
    if isinstance(param_or_ref, Reference):
        return f'{_pascal(param_or_ref.ref.rsplit("/", 1)[-1])}Param'
    where = _pascal(location) if location else ''
    return f'{_pascal(owner)}{where}{_pascal(param_name)}Param'


class OperationExtractor:
    """Extracts :class:`Endpoint` descriptors from an OpenAPI document."""

    def __init__(
        self,
        config: DocumentConfig,
        adapter: OpenAPIAdapter,
        resolver: SchemaResolver,
        typegen: TypeGenerator,
    ) -> None:
        self.config = config
        self.adapter = adapter
        self.resolver = resolver
        self.typegen = typegen

    def _extract_response_info(self, operation: Operation) -> dict[int, ResponseInfo]:
        """Extract response information including content type from an operation.

        This method extracts response schemas and content types for each status code.
        When multiple content types are available for a response, it prefers JSON
        content types for better type safety.

        For non-JSON content types (XML, binary, text, etc.), no response type is
        generated and the endpoint will return the raw httpx2.Response object.

        Args:
            operation: The OpenAPI operation to extract responses from.

        Returns:
            Dictionary mapping status codes to ResponseInfo objects.
        """
        responses: dict[int, ResponseInfo] = {}

        if not operation.responses:
            return responses

        for status_code_str, response_or_ref in operation.responses.root.items():
            try:
                status_code = int(status_code_str)
            except ValueError:
                logger.debug(f'Skipping non-numeric status code: {status_code_str}')
                continue

            # Resolve reference if needed
            response = self.resolver.resolve_response(response_or_ref)
            if response is None or not response.content:
                continue

            selected_content_type, selected_media_type = self._select_content_type(
                response.content
            )

            # Only generate typed response for JSON content types
            # For other content types (XML, binary, etc.), return raw httpx2.Response
            response_type = None

            if (
                is_json_media_type(selected_content_type)
                and selected_media_type.schema_ is not None
            ):
                response_type = self.typegen.schema_to_type(
                    selected_media_type.schema_,
                    base_name=f'{sanitize_identifier(operation.operationId or "", escape_keywords=False)}Response',
                )

            responses[status_code] = ResponseInfo(
                status_code=status_code,
                content_type=selected_content_type,
                type=response_type,
            )

        return responses

    def _select_content_type(self, content: dict) -> tuple[str, Any]:
        """Select the best content type from available options.

        Prefers JSON content types for better type safety.

        Args:
            content: Dictionary mapping content types to media type objects.

        Returns:
            Tuple of (selected_content_type, selected_media_type).
        """
        for content_type, media_type in content.items():
            if is_json_media_type(content_type):
                return content_type, media_type

        return next(iter(content.items()))

    def _create_response_union(self, types: list[Type]) -> Type:
        """Create a union type from multiple response types.

        Args:
            types: List of response types to combine into a union.

        Returns:
            A union Type combining all the input types.
        """
        union_type = Type(
            None,
            None,
            annotation_ast=_union_expr(
                [t.annotation_ast for t in types if t.annotation_ast is not None]
            ),
            implementation_ast=None,
            type='primitive',
        )
        union_type.copy_imports_from_sub_types(types)
        return union_type

    def _collect_non_json_types(self, response_list: list[ResponseInfo]) -> list[Type]:
        """Collect non-JSON response types.

        For all non-JSON content types (binary, text, XML, etc.), we return
        the raw httpx2.Response object. This gives users full control over
        how to handle the response (.content, .text, .json(), etc.).
        """
        # Check if there are any non-JSON responses
        has_non_json = any(not r.is_json for r in response_list)

        if has_non_json:
            response_type = Type(
                reference=None,
                name=None,
                type='primitive',
                annotation_ast=_name('Response'),
            )
            response_type.add_annotation_import(HTTP_MODULE, 'Response')
            return [response_type]

        return []

    @staticmethod
    def _dedupe_types(types: list[Type]) -> list[Type]:
        """Drop duplicate types (by rendered annotation), preserving order.

        An operation often maps several status codes (e.g. ``200`` and
        ``default``, or ``200`` and ``201``) to the same response model. Without
        deduplication the response union collapses to ``X | X``.
        """
        seen: set[str] = set()
        unique: list[Type] = []
        for t in types:
            key = (
                ast.dump(t.annotation_ast) if t.annotation_ast is not None else repr(t)
            )
            if key not in seen:
                seen.add(key)
                unique.append(t)
        return unique

    def _get_response_models(
        self, operation: Operation
    ) -> tuple[list[ResponseInfo], Type | None]:
        """Get response models and info from an operation.

        Args:
            operation: The OpenAPI operation to extract response models from.

        Only non-error responses shape the return type. The client raises on
        ``response.is_error`` before parsing, so a 4xx/5xx schema is never
        parsed -- and folding it in actively breaks the success path: pydantic's
        smart union prefers the arm needing the least coercion, so an error
        response typed ``{'type': 'object'}`` contributes a ``dict[str, Any]``
        arm that wins over the success model for every JSON object.

        Returns:
            A tuple of (response_infos, response_type) where:
            - response_infos: List of ResponseInfo objects for all status codes
            - response_type: The unified response type (single or union), or None
        """
        responses = self._extract_response_info(operation)

        if not responses:
            return [], None

        response_list = list(responses.values())
        parsed_list = [r for r in response_list if not r.is_error]

        json_types = [r.type for r in parsed_list if r.is_json and r.type]
        non_json_types = self._collect_non_json_types(parsed_list)

        all_types = self._dedupe_types(json_types + non_json_types)

        if len(all_types) == 0:
            return response_list, None
        elif len(all_types) == 1:
            return response_list, all_types[0]
        else:
            return response_list, self._create_response_union(all_types)

    def _extract_operation_parameters(
        self,
        operation: Operation,
        path_item_parameters: list | None = None,
        fn_name: str | None = None,
        path: str = '',
    ) -> list[Parameter]:
        """Extract path, query, header, and cookie parameters from an operation.

        Merges path-level parameters with operation-level parameters.
        Operation parameters override path-level parameters with the same name and location.
        Handles $ref references to #/components/parameters/.

        Args:
            operation: The OpenAPI operation to extract parameters from.
            path_item_parameters: Optional path-level parameters to inherit.
            fn_name: The operation's function name, which names its inline
                parameter models (defaults to the operationId).
            path: The URL path, which names inline path-level parameter models.

        Returns:
            List of Parameter objects for path/query/header/cookie parameters.
        """
        op_name = fn_name or operation.operationId or ''

        # Operation-level parameters take precedence; path-level ones are
        # added unless overridden.
        candidates: list[tuple[Any, OpenAPIParameter, str]] = []
        param_keys_seen: set[tuple[str, str]] = set()
        for param_or_ref in operation.parameters or []:
            param = self.resolver.resolve_parameter(param_or_ref)
            if param is None:
                continue
            candidates.append((param_or_ref, param, op_name))
            param_keys_seen.add((param.name, param.in_))
        for param_or_ref in path_item_parameters or []:
            param = self.resolver.resolve_parameter(param_or_ref)
            if param is not None and (param.name, param.in_) not in param_keys_seen:
                candidates.append((param_or_ref, param, path))

        locations_by_name: dict[str, set[str]] = {}
        for _, param, _ in candidates:
            locations_by_name.setdefault(param.name, set()).add(param.in_)

        all_params: list[Parameter] = []
        for param_or_ref, param, owner in candidates:
            ambiguous = len(locations_by_name[param.name]) > 1
            built = self._build_parameter(
                param,
                _parameter_model_name(
                    param_or_ref,
                    owner,
                    param.name,
                    param.in_ if ambiguous else None,
                ),
            )
            if built is not None:
                all_params.append(built)

        # Distinct OpenAPI parameters can map to the same Python identifier
        # (e.g. a query and header of the same name, or "user id" and
        # "user-id" which both sanitize to "user_id"), which would emit a
        # function with a duplicate argument. Disambiguate the generated
        # identifier while preserving the wire name (param.name).
        used_names: set[str] = set()
        for built_param in all_params:
            candidate = built_param.name_sanitized
            if candidate in used_names:
                suffix = 2
                while f'{candidate}_{suffix}' in used_names:
                    suffix += 1
                candidate = f'{candidate}_{suffix}'
                built_param.name_sanitized = candidate
            used_names.add(candidate)

        return all_params

    def _flatten_body_fields(self, info: RequestBodyInfo) -> list[BodyField] | None:
        """Return the body model's fields for flattening, or None if it cannot be.

        Only a JSON body backed by a generated model can be spread: there is
        nothing to spread a bare array, a primitive, or a multipart upload
        into.  Anything unflattenable keeps the single ``body=`` parameter and
        says so once in the log, rather than silently looking like it worked.
        """
        body_type = info.type
        if not info.is_json or body_type is None or body_type.type != 'model':
            logger.warning(
                'Cannot flatten the %s request body: flattening needs a JSON '
                'object model. Keeping the single body parameter.',
                info.content_type,
            )
            return None

        fields = self._collect_model_fields(body_type.name, set())
        if not fields:
            logger.warning(
                'Request body model %r has no fields to flatten; keeping the '
                'single body parameter.',
                body_type.name,
            )
            return None
        return fields

    def _collect_model_fields(
        self, model_name: str | None, seen: set[str]
    ) -> list[BodyField]:
        """Collect a model's fields, including those it inherits.

        ``allOf`` composition becomes real base classes, so a required field
        can live on a base.  Missing those would emit a client that cannot
        satisfy its own model, failing at validation time rather than here.
        """
        if not model_name or model_name in seen:
            return []
        seen.add(model_name)

        registered = self.typegen.types.get(model_name)
        class_def = registered.implementation_ast if registered else None
        if not isinstance(class_def, ast.ClassDef):
            return []

        inherited: list[BodyField] = []
        for base in class_def.bases:
            if isinstance(base, ast.Name):
                inherited.extend(self._collect_model_fields(base.id, seen))

        own = [
            field
            for field in (
                _field_from_annassign(stmt)
                for stmt in class_def.body
                if isinstance(stmt, ast.AnnAssign)
            )
            if field is not None
        ]

        # A subclass redeclaring a field wins over the base's version.
        by_name = {field.name: field for field in inherited}
        for field in own:
            by_name[field.name] = field
        # Required first, so the generated signature can make them positional.
        return sorted(by_name.values(), key=lambda f: not f.required)

    def _build_parameter(
        self, param: OpenAPIParameter, model_name: str | None = None
    ) -> Parameter | None:
        """Build a Parameter from a resolved OpenAPI parameter object.

        ``model_name`` names the model an inline object schema becomes.
        Returns None for a parameter the generated client cannot send, after
        logging why.
        """
        if param.in_ == 'querystring':
            return self._build_querystring_parameter(param, model_name)

        param_type = None
        style, explode = _resolve_param_serialization(param)

        if param.schema_ is not None:
            param_type = self.typegen.schema_to_type(
                param.schema_, fallback_name=model_name
            )
        elif param.content:
            content_type, media = next(iter(param.content.items()))
            if media.schema_ is not None:
                param_type = self.typegen.schema_to_type(
                    media.schema_, fallback_name=model_name
                )
            if is_json_media_type(content_type):
                style, explode = 'json', False

        return Parameter(
            name=param.name,
            name_sanitized=sanitize_parameter_field_name(param.name),
            location=cast(
                "Literal['query', 'path', 'header', 'cookie', 'body']", param.in_
            ),
            required=param.required or False,
            type=param_type,
            description=param.description,
            style=style,
            explode=explode,
        )

    def _build_querystring_parameter(
        self, param: OpenAPIParameter, model_name: str | None = None
    ) -> Parameter | None:
        """Map an OpenAPI 3.2 ``in: querystring`` parameter onto a query parameter.

        A ``querystring`` parameter describes the whole query string through
        ``content``. Form-encoded content is exactly an exploded ``form``
        object, which the runtime already serialises key by key, so it becomes
        one object-valued query parameter. Other media types would need the
        query string built from a serialised document and are skipped.
        """
        form_schema = next(
            (
                media.schema_
                for content_type, media in (param.content or {}).items()
                if base_media_type(content_type) == MediaType.FORM_URLENCODED
            ),
            None,
        )
        if form_schema is None:
            logger.warning(
                'Skipping querystring parameter %r: only '
                'application/x-www-form-urlencoded content with a schema is '
                'supported (got %s).',
                param.name,
                ', '.join(sorted(param.content or {})) or 'no content',
            )
            return None

        return Parameter(
            name=param.name,
            name_sanitized=sanitize_parameter_field_name(param.name),
            location='query',
            required=param.required or False,
            type=self.typegen.schema_to_type(form_schema, fallback_name=model_name),
            description=param.description,
            style='form',
            explode=True,
        )

    def _extract_request_body(
        self, operation: Operation, path: str = ''
    ) -> RequestBodyInfo | None:
        """Extract request body information from an operation.

        Args:
            operation: The OpenAPI operation to extract request body from.
            path: The URL path, used to resolve per-path body configuration.

        Returns:
            RequestBodyInfo object with content type and schema, or None if no body exists.
        """
        if not operation.requestBody:
            return None

        body = self.resolver.resolve_request_body(operation.requestBody)
        if body is None or not body.content:
            return None

        selected_content_type, selected_media_type = self._select_content_type(
            body.content
        )

        body_type = None
        if selected_media_type.schema_ is not None:
            body_type = self.typegen.schema_to_type(
                selected_media_type.schema_,
                base_name=f'{sanitize_identifier(operation.operationId or "", escape_keywords=False)}RequestBody',
            )

        resolved = self.config.request_body.for_path(path)
        info = RequestBodyInfo(
            content_type=selected_content_type,
            type=body_type,
            required=body.required or False,
            description=body.description,
            exclude_unset=resolved.exclude_unset,
        )
        if resolved.flatten:
            info.flattened_fields = self._flatten_body_fields(info)
        return info

    def _get_param_model(
        self,
        operation: Operation,
        path_item_parameters: list | None = None,
        path: str = '',
        fn_name: str | None = None,
    ) -> tuple[list[Parameter], RequestBodyInfo | None]:
        """Get all parameters and request body info for an operation.

        Args:
            operation: The OpenAPI operation to extract parameters from.
            path_item_parameters: Optional path-level parameters to inherit.
            path: The URL path, used to resolve per-path body configuration.
            fn_name: The operation's function name, naming inline parameter
                models.

        Returns:
            A tuple of (parameters, request_body_info) where:
            - parameters: List of Parameter objects (path, query, header)
            - request_body_info: RequestBodyInfo object or None
        """
        params = self._extract_operation_parameters(
            operation, path_item_parameters, fn_name, path
        )
        body_info = self._extract_request_body(operation, path)
        if body_info is not None and body_info.flattened_fields:
            _disambiguate_flattened_fields(params, body_info.flattened_fields)

        return params, body_info

    def _raw_operation_name(self, method: str, path: str, operation: Operation) -> str:
        """Return the pre-sanitized function name for an operation.

        Honors the ``function_naming`` config option: ``'path'`` always derives
        the name from the method and path (useful for specs that reuse
        ``operationId`` across many paths, which otherwise collapse to a single
        name with numeric suffixes); otherwise the ``operationId`` is used,
        falling back to the path when it is absent.
        """
        if self.config.function_naming == 'path':
            return path_based_name(method, path)
        return operation.operationId or path_based_name(method, path)

    def _generate_endpoint(
        self,
        path: str,
        method: str,
        operation: Operation,
        fn_name: str,
        path_item_parameters: list | None = None,
    ) -> Endpoint:
        """Generate an endpoint with sync and async functions.

        Args:
            path: The API path for the endpoint.
            method: The HTTP method (get, post, etc.).
            operation: The OpenAPI operation definition.
            fn_name: The already sanitized and de-duplicated sync function name.
            path_item_parameters: Optional list of path-level parameters to inherit.

        Returns:
            An Endpoint object containing the generated functions and imports.
        """
        async_fn_name = f'async_{fn_name}'

        parameters, request_body_info = self._get_param_model(
            operation, path_item_parameters, path, fn_name
        )
        response_infos, response_model = self._get_response_models(operation)
        docs = self._build_operation_docs(operation)

        # Extract tags from operation
        tags = list(operation.tags) if operation.tags else None

        ep = Endpoint(
            sync_fn_name=fn_name,
            async_fn_name=async_fn_name,
            method=method,
            path=path,
            description=docs,
            tags=tags,
            operation_id=operation.operationId,
            parameters=parameters,
            request_body=request_body_info,
            response_type=response_model,
            response_infos=response_infos,
        )

        return ep

    def _build_operation_docs(self, operation: Operation) -> str | None:
        """Build the docstring for an operation, including a deprecation notice."""
        docs = operation.description or ''
        if operation.deprecated:
            deprecation_notice = '.. deprecated::\n    This endpoint is deprecated.'
            docs = f'{docs}\n\n{deprecation_notice}' if docs else deprecation_notice
        return docs or None

    def _generate_endpoints(self) -> list[Endpoint]:
        """Generate all endpoints, naming every operation at once (see naming.py)."""
        from otterapi.codegen.naming import NamedOperation, assign_names

        self._check_versioning_layout()
        pending: list[tuple[str, str, Any, Any]] = []
        # Use the adapter for path access -- hides the "RootModel vs dict"
        # wrinkle from the rest of codegen.
        for path, path_item in self.adapter.paths().items():
            # Apply path filtering
            if not self._should_include_path(path):
                continue

            # Get path-level parameters to pass to each operation
            path_item_parameters = (
                path_item.parameters if hasattr(path_item, 'parameters') else None
            )
            for method, operation in path_item.operations():
                pending.append((path, method, operation, path_item_parameters))

        names = assign_names(
            [
                NamedOperation(
                    raw_name=self._raw_operation_name(method, path, operation),
                    method=method,
                    path=path,
                )
                for path, method, operation, _ in pending
            ],
            self.config.naming,
            self.config.versioning,
        )
        endpoints: list[Endpoint] = []
        for (path, method, operation, path_item_parameters), assigned in zip(
            pending, names, strict=True
        ):
            ep = self._generate_endpoint(
                path, method, operation, assigned.fn_name, path_item_parameters
            )
            ep.legacy_version = assigned.legacy_version
            ep.config_key = assigned.config_key
            endpoints.append(ep)
        self._normalize_endpoint_config_keys(endpoints)
        return endpoints

    def _check_versioning_layout(self) -> None:
        """``legacy: submodule`` needs a layout with modules to put it in."""
        versioning = self.config.versioning
        if versioning is None:
            return
        if versioning.legacy != 'submodule':
            return
        if not self.config.module_split.enabled:
            raise ConfigurationError(
                'versioning.legacy: submodule puts older versions in '
                '<module>/v<N>.py, which needs module_split.enabled; use '
                'legacy: suffix for a single endpoints module',
                field='versioning.legacy',
            )
        if self.config.client_style != 'functions':
            raise ConfigurationError(
                'versioning.legacy: submodule is only supported with '
                "client_style: functions (a client class can't hold two methods "
                'of the same name); use legacy: suffix',
                field='versioning.legacy',
            )

    def _normalize_endpoint_config_keys(self, endpoints: list[Endpoint]) -> None:
        """Re-key operationId keys of per-endpoint config to function names.

        Keys matching no endpoint are reported as a warning.
        """
        by_config_name = {ep.config_name: ep for ep in endpoints}
        by_operation_id: dict[str, Endpoint] = {}
        for ep in endpoints:
            if ep.operation_id and ep.operation_id not in by_config_name:
                by_operation_id.setdefault(ep.operation_id, ep)
        sections: dict[str, Any] = {
            'pagination': self.config.pagination,
            'response_unwrap': self.config.response_unwrap,
            'dataframe': self.config.dataframe,
            'export': self.config.export,
        }
        filtered = bool(self.config.include_paths or self.config.exclude_paths)
        for section_name, section in sections.items():
            entries = getattr(section, 'endpoints', None)
            if not entries:
                continue
            rekeyed: dict[str, Any] = {}
            for key, value in entries.items():
                if key in by_config_name:
                    rekeyed[key] = value
                elif key in by_operation_id:
                    rekeyed.setdefault(by_operation_id[key].config_name, value)
                else:
                    rekeyed[key] = value
                    if not filtered:
                        logger.warning(
                            '%s.endpoints.%s matches no generated endpoint; '
                            'keys are function names (or operationIds)%s.',
                            section_name,
                            key,
                            ', and older path versions are keyed <name>_v<N>'
                            if self.config.versioning is not None
                            else '',
                        )
            section.endpoints = rekeyed

    def _should_include_path(self, path: str) -> bool:
        """Check if a path should be included based on include_paths and exclude_paths.

        Args:
            path: The API path to check.

        Returns:
            True if the path should be included, False otherwise.
        """
        # Check include_paths first (if specified, path must match at least one)
        if self.config.include_paths:
            included = any(
                fnmatch.fnmatch(path, pattern) for pattern in self.config.include_paths
            )
            if not included:
                return False

        # Check exclude_paths (if path matches any, exclude it)
        if self.config.exclude_paths:
            excluded = any(
                fnmatch.fnmatch(path, pattern) for pattern in self.config.exclude_paths
            )
            if excluded:
                return False

        return True
