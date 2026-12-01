"""Type definitions and generation for OtterAPI code generation.

This module provides:
- Type dataclasses for representing generated types, parameters, responses, and endpoints
- TypeGenerator for creating Pydantic models from OpenAPI schemas
- ModelNameCollector for tracking model usage in generated code
"""

import ast
import dataclasses
import keyword
import logging
from collections.abc import Iterable, Iterator
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any, Literal, cast
from uuid import UUID

from pydantic import BaseModel, Field

from otterapi.codegen.ast_utils import (
    _call,
    _name,
    _subscript,
    _union_expr,
    annotation_includes_none,
)
from otterapi.codegen.utils import (
    OpenAPIProcessor,
    sanitize_identifier,
    sanitize_name_python_keywords,
    sanitize_parameter_field_name,
)
from otterapi.exceptions import SchemaReferenceError
from otterapi.openapi.constants import (
    MediaType,
    base_media_type,
    is_json_media_type,
)
from otterapi.openapi.v3_2 import Reference, Schema, Type as DataType

logger = logging.getLogger(__name__)

# Python builtin type names that appear as type annotations in generated code.
# A field named the same as one of these would shadow the builtin when Pydantic
# evaluates get_type_hints(), causing other fields in the same model to resolve
# their annotation to the FieldInfo descriptor instead of the actual type.
_PYTHON_BUILTIN_TYPE_NAMES: frozenset[str] = frozenset(
    {
        'int',
        'str',
        'bool',
        'float',
        'bytes',
        'bytearray',
        'list',
        'dict',
        'set',
        'frozenset',
        'tuple',
        'type',
        'object',
        'None',
        'complex',
    }
)

# Attributes/methods pydantic's ``BaseModel`` already defines. A field named
# after one of these shadows the parent attribute -- pydantic v2 emits a
# ``UserWarning`` at class-definition time (an error under ``filterwarnings =
# error``) and type-checkers flag the incompatible override -- so such fields
# are suffixed with ``_`` and keep the original name as an alias.
#
# A fixed list (pydantic 2.12's public ``BaseModel`` names, which include the
# v1 API) rather than ``dir(BaseModel)`` at import time: generated attribute
# names must not depend on which pydantic happens to be installed where the
# generator runs. ``test_reserved_names_cover_installed_pydantic`` flags a
# pydantic release that adds a name.
_PYDANTIC_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        'construct',
        'copy',
        'dict',
        'from_orm',
        'json',
        'model_computed_fields',
        'model_config',
        'model_construct',
        'model_copy',
        'model_dump',
        'model_dump_json',
        'model_extra',
        'model_fields',
        'model_fields_set',
        'model_json_schema',
        'model_parametrized_name',
        'model_post_init',
        'model_rebuild',
        'model_validate',
        'model_validate_json',
        'model_validate_strings',
        'parse_file',
        'parse_obj',
        'parse_raw',
        'schema',
        'schema_json',
        'update_forward_refs',
        'validate',
    }
)

_COMPONENT_SCHEMA_PREFIX = '#/components/schemas/'

__all__ = [
    'Type',
    'Parameter',
    'ResponseInfo',
    'RequestBodyInfo',
    'Endpoint',
    'TypeGenerator',
    'ModelNameCollector',
    'collect_used_model_names',
]

_PRIMITIVE_TYPE_MAP = {
    # string formats
    ('string', None): str,
    ('string', 'date-time'): datetime,
    ('string', 'date'): date,
    ('string', 'time'): time,
    ('string', 'duration'): timedelta,
    ('string', 'uuid'): UUID,
    ('string', 'byte'): bytes,  # base64-encoded
    ('string', 'binary'): bytes,  # raw binary
    # unknown/semantic string formats that are still strings at runtime
    ('string', 'email'): str,
    ('string', 'idn-email'): str,
    ('string', 'uri'): str,
    ('string', 'uri-reference'): str,
    ('string', 'uri-template'): str,
    ('string', 'url'): str,
    ('string', 'hostname'): str,
    ('string', 'idn-hostname'): str,
    ('string', 'ipv4'): str,
    ('string', 'ipv6'): str,
    ('string', 'password'): str,
    # integer formats
    ('integer', None): int,
    ('integer', 'int32'): int,
    ('integer', 'int64'): int,
    ('integer', 'uint32'): int,
    ('integer', 'uint64'): int,
    # number formats
    ('number', None): float,
    ('number', 'float'): float,
    ('number', 'double'): float,
    ('number', 'decimal'): Decimal,
    # misc
    ('boolean', None): bool,
    ('null', None): None,
    (None, None): None,
}

# Base-type fallbacks for known OpenAPI types with unrecognised formats.
# Keeps generated code typed rather than falling back to Any.
_TYPE_FALLBACK = {
    'string': str,
    'integer': int,
    'number': float,
    'boolean': bool,
}


@dataclasses.dataclass
class Type:
    reference: str | None  # reference is None if type is 'primitive'
    name: str | None
    type: Literal['primitive', 'root', 'model']
    annotation_ast: ast.expr | None = dataclasses.field(default=None)
    implementation_ast: ast.stmt | None = dataclasses.field(default=None)
    dependencies: set[str] = dataclasses.field(default_factory=set)
    implementation_imports: dict[str, set[str]] = dataclasses.field(
        default_factory=dict
    )
    annotation_imports: dict[str, set[str]] = dataclasses.field(default_factory=dict)

    def add_dependency(self, type_: 'Type') -> None:
        if type_.name is not None:
            self.dependencies.add(type_.name)
        self.dependencies.update(type_.dependencies)

    def add_implementation_import(self, module: str, name: str | Iterable[str]) -> None:
        # Skip builtins - they don't need to be imported
        if module == 'builtins':
            return

        if isinstance(name, str):
            name = [name]

        if module not in self.implementation_imports:
            self.implementation_imports[module] = set()

        for n in name:
            self.implementation_imports[module].add(n)

    def add_annotation_import(self, module: str, name: str | Iterable[str]) -> None:
        # Skip builtins - they don't need to be imported
        if module == 'builtins':
            return

        if isinstance(name, str):
            name = [name]

        if module not in self.annotation_imports:
            self.annotation_imports[module] = set()

        for n in name:
            self.annotation_imports[module].add(n)

    def copy_imports_from_sub_types(self, types: Iterable['Type']):
        for t in types:
            for module, names in t.annotation_imports.items():
                self.add_annotation_import(module, names)

            for module, names in t.implementation_imports.items():
                self.add_implementation_import(module, names)

    @staticmethod
    def _ast_nodes_equal(a: ast.AST | None, b: ast.AST | None) -> bool:
        """Compare two optional AST nodes for structural equality via ast.dump."""
        if a is None and b is None:
            return True
        if a is None or b is None:
            return False
        return ast.dump(a) == ast.dump(b)

    def __eq__(self, other):
        """Deep comparison of Type objects, including AST nodes."""
        if not isinstance(other, Type):
            return False

        if (
            self.reference != other.reference
            or self.name != other.name
            or self.type != other.type
        ):
            return False

        if not self._ast_nodes_equal(
            self.annotation_ast, other.annotation_ast
        ) or not self._ast_nodes_equal(
            self.implementation_ast, other.implementation_ast
        ):
            return False

        if (
            self.dependencies != other.dependencies
            or self.implementation_imports != other.implementation_imports
            or self.annotation_imports != other.annotation_imports
        ):
            return False

        return True


@dataclasses.dataclass
class Parameter:
    name: str
    name_sanitized: str
    location: Literal['query', 'path', 'header', 'cookie', 'body']
    required: bool
    type: Type | None = None
    description: str | None = None
    # OpenAPI serialization rules. Both are already resolved against the
    # per-location defaults ('form' for query/cookie, 'simple' for path/header;
    # explode defaults to True for 'form' and False for everything else), so
    # consumers never have to re-derive them.
    style: str = 'form'
    explode: bool = True

    @property
    def uses_default_style(self) -> bool:
        """True when httpx2's own rendering already matches the spec.

        Endpoints only emit a ``param_styles`` entry for parameters that
        deviate, keeping the common case free of generated noise.
        """
        default_style = 'simple' if self.location in ('path', 'header') else 'form'
        return self.style == default_style and self.explode == (default_style == 'form')


@dataclasses.dataclass
class ResponseInfo:
    """Information about a response for a specific status code.

    Attributes:
        status_code: The HTTP status code for this response.
        content_type: The content type (e.g., 'application/json', 'application/octet-stream').
        type: The Type object for JSON responses, or None for raw responses.
    """

    status_code: int
    content_type: str
    type: Type | None = None

    @property
    def is_error(self) -> bool:
        """Check if this response is one the client raises on.

        The generated client raises on ``response.is_error`` -- httpx2's name
        for 4xx and 5xx -- before any parsing happens, so an error response's
        schema never reaches the parser and must not widen the return type.
        """
        return 400 <= self.status_code < 600

    @property
    def base_content_type(self) -> str:
        """The content type without its parameters, lowercased."""
        return base_media_type(self.content_type)

    @property
    def is_json(self) -> bool:
        """Check if this is a JSON response."""
        return is_json_media_type(self.content_type)

    @property
    def is_binary(self) -> bool:
        """Check if this is a binary response (file download)."""
        binary_types = (
            MediaType.OCTET_STREAM,
            'application/pdf',
            'application/zip',
            'application/gzip',
            'application/x-tar',
            'application/x-rar-compressed',
        )
        binary_prefixes = ('image/', 'audio/', 'video/', 'application/vnd.')
        base = self.base_content_type
        return base in binary_types or any(base.startswith(p) for p in binary_prefixes)

    @property
    def is_text(self) -> bool:
        """Check if this is a plain text response."""
        return self.base_content_type.startswith('text/') and not self.is_json


@dataclasses.dataclass
class BodyField:
    """One field of a request body model, as a flattened endpoint parameter.

    Attributes:
        name: The parameter name in the generated function.
        wire_name: The key the model expects on input -- the field's alias when
            it has one, since generated models do not set ``populate_by_name``.
        annotation_ast: The parameter's type annotation.
        required: Whether the schema marks the field required.
    """

    name: str
    wire_name: str
    annotation_ast: ast.expr
    required: bool = False


@dataclasses.dataclass
class RequestBodyInfo:
    """Information about a request body including its content type.

    Attributes:
        content_type: The content type (e.g., 'application/json', 'multipart/form-data').
        type: The Type object for the body schema, or None if no schema.
        required: Whether the request body is required.
        description: Optional description of the request body.
        exclude_unset: Whether the emitted ``model_dump`` drops fields the
            caller never set.  Carried here rather than passed down separately
            so the AST builders keep their existing signatures.
        flattened_fields: The body model's fields, when the endpoint should
            take them as individual parameters instead of one ``body=``
            argument.  ``None`` means the body stays a single parameter.
    """

    content_type: str
    type: Type | None = None
    required: bool = False
    description: str | None = None
    exclude_unset: bool = True
    flattened_fields: list['BodyField'] | None = None

    @property
    def base_content_type(self) -> str:
        """The content type without its parameters, lowercased."""
        return base_media_type(self.content_type)

    @property
    def is_json(self) -> bool:
        """Check if this is a JSON request body."""
        return is_json_media_type(self.content_type)

    @property
    def is_form(self) -> bool:
        """Check if this is a form-encoded request body."""
        return self.base_content_type == MediaType.FORM_URLENCODED

    @property
    def is_multipart(self) -> bool:
        """Check if this is a multipart form data request body."""
        return self.base_content_type == MediaType.MULTIPART

    @property
    def is_binary(self) -> bool:
        """Check if this is a binary request body."""
        return self.base_content_type == MediaType.OCTET_STREAM

    @property
    def httpx_param_name(self) -> str:
        """Get the httpx2 parameter name for this content type.

        Returns:
            The appropriate httpx2 parameter name: 'json', 'data', 'files', or 'content'.
        """
        if self.is_json:
            return 'json'
        elif self.is_form:
            return 'data'
        elif self.is_multipart:
            return 'files'
        elif self.is_binary:
            return 'content'
        else:
            return 'content'


@dataclasses.dataclass
class Endpoint:
    """An API operation, ready for the emitters to generate functions from."""

    # Function names
    sync_fn_name: str
    async_fn_name: str

    # Endpoint metadata
    method: str = ''
    path: str = ''
    description: str | None = None
    tags: list[str] | None = None  # OpenAPI tags for module splitting
    operation_id: str | None = None  # raw operationId (for resource_naming)

    # Parameters and body
    parameters: list['Parameter'] | None = None
    request_body: 'RequestBodyInfo | None' = None

    # Response info
    response_type: 'Type | None' = None
    response_infos: list['ResponseInfo'] | None = None

    # Path-version routing (see ``VersioningConfig``): set on an older version
    # of an operation that also exists at a newer path version.
    legacy_version: int | None = None
    # Key per-endpoint config sections are looked up by. Defaults to the
    # function name; an endpoint moved to a ``v<N>`` submodule shares its name
    # with the newest version, so it is keyed ``<name>_v<N>`` instead.
    config_key: str | None = None

    @property
    def config_name(self) -> str:
        """The name per-endpoint config (pagination, dataframe ...) is keyed by."""
        return self.config_key or self.sync_fn_name


def _schema_constraints_to_field_kwargs(schema: 'Schema') -> list[ast.keyword]:
    """Translate OpenAPI validation constraints into Pydantic ``Field()`` kwargs.

    Maps the JSON-Schema-derived validators on ``schema`` (minLength, pattern,
    minimum, multipleOf, ...) into the equivalent Pydantic v2 ``Field``
    arguments. Returns an empty list when the schema carries no constraints
    (or only carries OpenAPI defaults like ``minLength=0``), so callers can
    safely concatenate the result onto an existing keyword list.

    The OpenAPI 3.1+ semantics for ``exclusiveMinimum`` / ``exclusiveMaximum``
    (the value itself is the bound) are honored; OpenAPI 3.0's boolean form
    is upgraded earlier in the pipeline.
    """
    kwargs: list[ast.keyword] = []

    def _add(name: str, value):
        kwargs.append(ast.keyword(arg=name, value=ast.Constant(value=value)))

    # String constraints. minLength has an OpenAPI default of 0 which we treat
    # as "no constraint" -- only emit when the spec explicitly tightens it.
    min_length = getattr(schema, 'minLength', None)
    if min_length is not None and min_length > 0:
        _add('min_length', min_length)
    max_length = getattr(schema, 'maxLength', None)
    if max_length is not None:
        _add('max_length', max_length)
    pattern = getattr(schema, 'pattern', None)
    if pattern:
        _add('pattern', pattern)

    # Numeric constraints (Pydantic uses ge/le/gt/lt to disambiguate
    # inclusive vs. exclusive bounds, which matches OpenAPI 3.1+ semantics).
    minimum = getattr(schema, 'minimum', None)
    if minimum is not None:
        _add('ge', minimum)
    maximum = getattr(schema, 'maximum', None)
    if maximum is not None:
        _add('le', maximum)
    excl_min = getattr(schema, 'exclusiveMinimum', None)
    if excl_min is not None:
        _add('gt', excl_min)
    excl_max = getattr(schema, 'exclusiveMaximum', None)
    if excl_max is not None:
        _add('lt', excl_max)
    multiple_of = getattr(schema, 'multipleOf', None)
    if multiple_of is not None:
        _add('multiple_of', multiple_of)

    # Array constraints. Same minItems-default-of-0 caveat as minLength.
    min_items = getattr(schema, 'minItems', None)
    if min_items is not None and min_items > 0:
        _add('min_length', min_items)
    max_items = getattr(schema, 'maxItems', None)
    if max_items is not None:
        _add('max_length', max_items)

    return kwargs


def _single_tag(schema: Schema) -> list[Any] | None:
    """The one value a discriminator property pins, from ``enum`` or ``const``."""
    if schema.enum and len(schema.enum) == 1:
        return list(schema.enum)
    if 'const' in schema.model_fields_set and isinstance(
        schema.const, (str, int, bool)
    ):
        return [schema.const]
    return None


def _is_enum(type_: Type) -> bool:
    """True for a generated ``Enum``/``StrEnum`` class (also tagged ``'model'``)."""
    impl = type_.implementation_ast
    return isinstance(impl, ast.ClassDef) and any(
        isinstance(base, ast.Name) and base.id in ('Enum', 'StrEnum')
        for base in impl.bases
    )


def _iter_schemas(root: Any) -> Iterator[Schema]:
    """Yield every ``Schema`` reachable from ``root`` (an OpenAPI document).

    Walks pydantic model fields, dicts and lists; ``$ref``s are left as
    ``Reference`` objects, so the walk is a finite tree.
    """
    stack: list[Any] = [root]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Schema):
            yield node
        if isinstance(node, BaseModel):
            children: Iterable[Any] = (
                getattr(node, name, None) for name in type(node).model_fields
            )
        elif isinstance(node, dict):
            children = node.values()
        elif isinstance(node, (list, tuple)):
            children = node
        else:
            continue
        stack.extend(
            child
            for child in children
            if isinstance(child, (BaseModel, dict, list, tuple))
        )


@dataclasses.dataclass
class TypeGenerator(OpenAPIProcessor):
    types: dict[str, Type] = dataclasses.field(default_factory=dict)
    pydantic_version: int = 2
    # Names of models currently being built, in stack order (used to detect
    # recursive cycles).  List (not set) so we can mark the whole in-progress
    # chain as cyclic when a back-edge is detected.
    _building: list[str] = dataclasses.field(default_factory=list, init=False)
    # Names of models that participate in a reference cycle (need model_rebuild).
    _cyclic: set[str] = dataclasses.field(default_factory=set, init=False)

    @property
    def cyclic_models(self) -> frozenset[str]:
        """Names of generated models that participate in a reference cycle."""
        return frozenset(self._cyclic)

    # Names of *union* schemas (anyOf/oneOf) currently being expanded. A named
    # union is inlined (it has no cached class to break a cycle on), so a variant
    # that refs back to it would recurse forever; this tracks in-progress unions
    # so the re-entry can fall back to ``Any`` instead.
    _building_unions: set[str] = dataclasses.field(default_factory=set, init=False)
    # Model name -> refs of the components owning it (see _component_names).
    _component_name_owners: dict[str, set[str]] | None = dataclasses.field(
        default=None, init=False
    )
    # Locations already warned about by _boolean_schema_to_type.
    _warned_false_schemas: set[str] = dataclasses.field(default_factory=set, init=False)
    # ``$ref`` path -> name of the type generated for it (see schema_to_type).
    _ref_type_names: dict[str, str] = dataclasses.field(
        default_factory=dict, init=False
    )
    # ``$ref`` path -> registry name its in-progress build is expected to use.
    _refs_in_progress: dict[str, str] = dataclasses.field(
        default_factory=dict, init=False
    )
    # id(variant schema) -> {discriminator property: tag values}; built lazily
    # from the whole document by ``_discriminator_tags_for``.
    _discriminator_tags: dict[int, dict[str, list[Any]]] | None = dataclasses.field(
        default=None, init=False
    )

    @staticmethod
    def _rename_type(type_: Type, new_name: str) -> None:
        """Rename ``type_`` in place, syncing its annotation and implementation ASTs."""
        type_.name = new_name
        type_.annotation_ast = _name(new_name)
        if isinstance(type_.implementation_ast, ast.ClassDef):
            type_.implementation_ast.name = new_name

    def _find_unique_type_name(
        self, prefix: str, try_bare: bool, type_: Type
    ) -> str | Type:
        """Find a registry slot for ``type_`` starting from ``prefix``.

        Tries ``prefix`` itself first when ``try_bare``, then ``prefix1``,
        ``prefix2``, etc. Returns a free name to rename ``type_`` to, or an
        already-registered ``Type`` with an identical definition to reuse
        (this avoids generating near-duplicates like ``Detail20``/``Detail21``).
        """
        candidate = prefix if try_bare else None
        counter = 0
        while True:
            if candidate is not None:
                existing = self.types.get(candidate)
                if existing is None:
                    return candidate
                if existing == type_:
                    return existing
            counter += 1
            candidate = f'{prefix}{counter}'

    def add_type(self, type_: Type, base_name: str | None = None) -> Type:
        """Add a type to the registry, renaming it on a name collision.

        If a differently-defined type already holds the name, a unique one is
        generated from the ``base_name`` prefix.  Returns the type, which may
        carry the modified name.
        """
        # Skip types without names (primitive types, inline types, etc.)
        if not type_.name:
            return type_

        if type_.name in self.types:
            existing = self.types[type_.name]
            if existing == type_:
                # Same type already registered, return the existing one
                return existing

            # Different definition with same name - find a unique slot.
            # With base_name, prefer "{base_name}{name}" before falling back
            # to a numbered suffix; without it, go straight to numbering.
            prefix = f'{base_name}{type_.name}' if base_name else type_.name
            result = self._find_unique_type_name(
                prefix, try_bare=bool(base_name), type_=type_
            )
            if isinstance(result, Type):
                return result
            self._rename_type(type_, result)

        self.types[type_.name] = type_
        return type_

    def _resolve_enum_name(
        self,
        schema: Schema,
        name: str | None,
        base_name: str | None,
        field_name: str | None,
    ) -> str:
        """Derive an enum class name from the explicit name, title, or surrounding context."""
        enum_name = name or (
            sanitize_identifier(schema.title) if schema.title else None
        )
        if enum_name:
            return enum_name

        # Derived names yield to a component that owns the same name.
        if field_name:
            # e.g., Pet + status -> 'PetStatus', Order + status -> 'OrderStatus'
            field_part = sanitize_identifier(field_name, escape_keywords=False)
            if field_part:
                field_part = field_part[0].upper() + field_part[1:]
            if base_name:
                base_part = sanitize_identifier(base_name, escape_keywords=False)
                derived = f'{base_part}{field_part}'
            else:
                derived = sanitize_name_python_keywords(field_part)
            return self._claim_name(derived, None) or derived

        if base_name:
            derived = f'{sanitize_identifier(base_name, escape_keywords=False)}Enum'
            return self._claim_name(derived, None) or derived

        return 'AutoEnum'

    def _find_existing_identical_enum(
        self, enum_values_key: tuple[tuple[str, str], ...]
    ) -> Type | None:
        """Find a previously-registered Enum class with the same value set.

        Reusing an identical enum avoids generating near-duplicates like
        ``Status``/``Status1`` for schemas that share the same value set.

        Values are compared together with their Python type: a string enum
        ``['1', '2']`` must not reuse an integer enum ``[1, 2]``, or the shared
        class rejects the string side's default (``Level('2')``) at import.
        """
        for existing_type in self.types.values():
            if existing_type.type != 'model' or not isinstance(
                existing_type.implementation_ast, ast.ClassDef
            ):
                continue
            existing_class = existing_type.implementation_ast
            if not any(
                isinstance(base, ast.Name) and base.id in ('Enum', 'StrEnum')
                for base in existing_class.bases
            ):
                continue
            existing_values = [
                (type(node.value.value).__name__, str(node.value.value))
                for node in existing_class.body
                if isinstance(node, ast.Assign)
                and node.value
                and isinstance(node.value, ast.Constant)
            ]
            if tuple(sorted(existing_values)) == enum_values_key:
                return existing_type
        return None

    def _make_unique_enum_name(self, name: str) -> str:
        """Append a numeric suffix to ``name`` until it is free in the registry."""
        if name not in self.types:
            return name
        counter = 1
        while f'{name}{counter}' in self.types:
            counter += 1
        return f'{name}{counter}'

    @staticmethod
    def _build_enum_member_assignments(values: list[Any]) -> list[ast.stmt]:
        """Build ``NAME = 'value'`` assignments for each non-null enum value.

        Sanitizes values into valid identifiers and disambiguates collisions
        (e.g. 'mesoderm' and 'Mesoderm' both sanitize to 'MESODERM').
        """
        enum_body: list[ast.stmt] = []
        seen_member_names: dict[str, int] = {}
        for value in values:
            if value is None:
                continue
            if isinstance(value, str):
                member_name = sanitize_identifier(value, escape_keywords=False).upper()
                if member_name and member_name[0].isdigit():
                    member_name = f'_{member_name}'
            else:
                member_name = f'VALUE_{value}'

            if member_name in seen_member_names:
                seen_member_names[member_name] += 1
                member_name = f'{member_name}_{seen_member_names[member_name]}'
            else:
                seen_member_names[member_name] = 0

            enum_body.append(
                ast.Assign(
                    targets=[ast.Name(id=member_name, ctx=ast.Store())],
                    value=ast.Constant(value=value),
                )
            )
        return enum_body

    @staticmethod
    def _enum_type_is_string(t: Any) -> bool:
        """Whether an enum schema's ``type`` is string (or a nullable string).

        ``schema.type`` may be a list -- a nullable type array such as
        ``["string", "null"]``.
        """
        if isinstance(t, list):
            return any(
                (hasattr(item, 'value') and item.value == 'string') or item == 'string'
                for item in t
            )
        return bool(t and hasattr(t, 'value') and t.value == 'string')

    def _create_enum_type(
        self,
        schema: Schema,
        name: str | None = None,
        base_name: str | None = None,
        field_name: str | None = None,
    ) -> Type:
        """Create an Enum class for schema with enum values.

        Args:
            schema: The schema containing enum values.
            name: Optional explicit name for the enum.
            base_name: Optional base name prefix (e.g., parent model name).
            field_name: Optional field name this enum is used for (e.g., 'status').

        Returns:
            A Type representing the generated Enum class.
        """
        enum_name = self._resolve_enum_name(schema, name, base_name, field_name)

        # A ``type: string`` enum is a StrEnum, whose members must be str. YAML
        # 1.1 reads unquoted ``ON`` / ``OFF`` / ``yes`` as booleans, so coerce
        # such values with ``str()`` -- what the former ``(str, Enum)`` base did
        # to them at runtime -- instead of failing at import.
        is_string_enum = self._enum_type_is_string(schema.type)
        values = [
            v if isinstance(v, str) or not is_string_enum else str(v)
            for v in (schema.enum or [])
            if v is not None
        ]

        enum_values_key = tuple(sorted((type(v).__name__, str(v)) for v in values))
        existing = self._find_existing_identical_enum(enum_values_key)
        if existing is not None:
            return existing

        enum_name = self._make_unique_enum_name(enum_name)

        enum_body = self._build_enum_member_assignments(values)
        if not enum_body:
            return self._create_literal_type(schema)

        # class EnumName(StrEnum):  # string enums; plain Enum otherwise
        #     MEMBER = 'value'
        # StrEnum (3.11+, the oldest supported target) is what ``(str, Enum)``
        # is spelled as on 3.11 (ruff UP042), and its ``str()`` / f-string
        # rendering is the value rather than ``EnumName.MEMBER``.
        enum_base = 'StrEnum' if is_string_enum else 'Enum'
        bases: list[ast.expr] = [_name(enum_base)]

        enum_class = ast.ClassDef(
            name=enum_name,
            bases=bases,
            keywords=[],
            body=enum_body,
            decorator_list=[],
            type_params=[],
        )

        type_ = Type(
            reference=None,
            name=enum_name,
            annotation_ast=_name(enum_name),
            implementation_ast=enum_class,
            type='model',  # Treat as model so it gets included in models.py
        )
        type_.add_implementation_import('enum', enum_base)

        self.types[enum_name] = type_

        return type_

    def _create_literal_type(self, schema: Schema) -> Type:
        """Create a Literal type for enum values (fallback)."""
        literal_values: list[ast.expr] = [
            ast.Constant(value=v) for v in (schema.enum or [])
        ]
        # ``Literal['a']`` for one value; a tuple would render ``Literal['a',]``.
        literal_slice: ast.expr = (
            literal_values[0]
            if len(literal_values) == 1
            else ast.Tuple(elts=literal_values, ctx=ast.Load())
        )
        type_ = Type(
            None,
            sanitize_identifier(schema.title) if schema.title else None,
            annotation_ast=_subscript('Literal', literal_slice),
            implementation_ast=None,
            type='primitive',
        )
        type_.add_annotation_import('typing', 'Literal')
        return type_

    def _is_nullable(self, schema: Schema) -> bool:
        """Check if a schema represents a nullable type.

        In OpenAPI 3.1+, nullable is expressed via type arrays like ["string", "null"].
        """
        if isinstance(schema.type, list):
            return any(
                t == DataType.null or (hasattr(t, 'value') and t.value == 'null')
                for t in schema.type
            )
        return False

    def _get_non_null_type(self, schema: Schema) -> DataType | None:
        """Extract the non-null type from a potentially nullable schema."""
        if isinstance(schema.type, list):
            for t in schema.type:
                if t != DataType.null and (
                    not hasattr(t, 'value') or t.value != 'null'
                ):
                    return t
            return None
        return schema.type

    @staticmethod
    def _is_none_annotation(node: ast.expr | None) -> bool:
        """True for a bare ``None`` annotation in either AST form.

        A ``null``-typed schema is emitted as ``ast.Name('None')`` (see
        ``_PRIMITIVE_TYPE_MAP``); ``ast.Constant(None)`` also occurs. Wrapping
        either in ``| None`` yields the invalid ``None | None``.
        """
        return (isinstance(node, ast.Constant) and node.value is None) or (
            isinstance(node, ast.Name) and node.id == 'None'
        )

    def _make_nullable_type(self, base_type: Type) -> Type:
        """Wrap a type annotation to make it nullable (T | None)."""
        assert base_type.annotation_ast is not None
        # A ``null``-typed base is already None; ``None | None`` is invalid.
        if self._is_none_annotation(base_type.annotation_ast):
            return base_type
        nullable_ast = _union_expr([base_type.annotation_ast, ast.Constant(value=None)])

        type_ = Type(
            reference=base_type.reference,
            name=base_type.name,
            annotation_ast=nullable_ast,
            implementation_ast=base_type.implementation_ast,
            type=base_type.type,
            dependencies=base_type.dependencies.copy(),
            implementation_imports=base_type.implementation_imports.copy(),
            annotation_imports=base_type.annotation_imports.copy(),
        )
        return type_

    @staticmethod
    def _make_any_type() -> Type:
        """Build a bare ``Any`` type.

        Accepts strings, numbers, null, arrays, and objects alike.
        """
        any_type = Type(
            reference=None,
            name=None,
            annotation_ast=_name('Any'),
            implementation_ast=None,
            type='primitive',
        )
        any_type.add_annotation_import('typing', 'Any')
        return any_type

    @staticmethod
    def _is_empty_schema(schema: Schema) -> bool:
        """True for a schema with no type and no constraining keywords.

        An empty schema (``{}``) means "any value" in JSON Schema / OpenAPI, so
        it must map to ``Any`` -- which accepts strings, numbers, null, arrays,
        and objects -- rather than ``dict[str, Any]``, which rejects everything
        that isn't an object. This is deliberately distinct from an explicit
        ``type: object`` (correctly ``dict[str, Any]``); only a *missing* type
        is treated as "any".

        ``additionalProperties`` defaults to ``True`` on the model, so only a
        schema/reference value or an explicit ``False`` counts as constraining;
        ``True``/``None`` do not.
        """
        if schema.type is not None:
            return False
        ap = schema.additionalProperties
        ap_constrains = isinstance(ap, (Schema, Reference)) or ap is False
        return not (
            schema.properties
            or schema.allOf
            or schema.anyOf
            or schema.oneOf
            or schema.enum
            or schema.items
            or schema.prefixItems
            or schema.contains
            or schema.patternProperties
            or schema.propertyNames
            or schema.not_
            or ap_constrains
        )

    def _get_primitive_type_ast(
        self,
        schema: Schema,
        base_name: str | None = None,
        field_name: str | None = None,
    ) -> Type:
        # Handle enum types - generate Enum class
        if schema.enum:
            return self._create_enum_type(
                schema, base_name=base_name, field_name=field_name
            )

        # Check for nullable type (type array with null)
        is_nullable = self._is_nullable(schema)
        actual_type = self._get_non_null_type(schema)

        # Fix: schema.type is a Type enum, need to use .value for string lookup
        type_value = actual_type.value if actual_type else None
        key = (type_value, schema.format or None)
        mapped: Any
        if key in _PRIMITIVE_TYPE_MAP:
            mapped = _PRIMITIVE_TYPE_MAP[key]
        elif type_value is not None:
            # unknown format → base type, not Any
            mapped = _TYPE_FALLBACK.get(type_value, Any)
        else:
            mapped = Any

        # Constant, not Name('None'): the nullable guards match Constant, and a
        # Name would make ``str | None`` read as non-nullable and gain a second
        # ``| None``.
        annotation_ast: ast.expr = (
            _name(mapped.__name__) if mapped is not None else ast.Constant(value=None)
        )

        type_ = Type(
            None,
            sanitize_identifier(schema.title) if schema.title else None,
            annotation_ast=annotation_ast,
            implementation_ast=None,
            type='primitive',
        )

        if mapped is not None and mapped.__module__ != 'builtins':
            type_.add_annotation_import(mapped.__module__, mapped.__name__)

        # Wrap in Union with None if nullable
        if is_nullable:
            type_ = self._make_nullable_type(type_)

        return type_

    def _create_pydantic_field(
        self,
        field_name: str,
        field_schema: Schema,
        field_type: Type,
        is_required: bool = False,
        is_nullable: bool = False,
        taken: set[str] | None = None,
        keep: frozenset[str] = frozenset(),
    ) -> ast.AnnAssign:
        """Build one model field.

        ``taken`` holds the Python names already used by this model's fields
        and receives this one's. ``keep`` holds the model's property names that
        are usable as-is; a *renamed* field (``_id`` -> ``field_id``) steps
        around both, so it never silently replaces a real ``field_id`` property
        -- whatever order the properties come in.
        """
        if hasattr(field_schema, 'ref'):
            resolved_field, _ = self._resolve_reference(field_schema)
            field_schema = (
                resolved_field if isinstance(resolved_field, Schema) else Schema()
            )

        field_keywords = []

        sanitized_field_name = sanitize_parameter_field_name(field_name)

        # pydantic forbids field names with a leading underscore (they are
        # treated as private attributes and rejected at class creation). A
        # property like ``_1`` must be renamed to a valid identifier; the
        # original is preserved as the alias below.
        if sanitized_field_name.startswith('_'):
            sanitized_field_name = 'field' + sanitized_field_name

        # Detect field-name / type-name clash: if the sanitized field name is
        # the same as a registered type name OR a Python builtin type name,
        # Pydantic's schema resolver picks up the field descriptor (FieldInfo)
        # instead of the intended class when evaluating the model's type hints
        # (e.g. `x: dict[str, x] = Field(...)` or `bigInt: int` in the same
        # class as `int: bool`).  Suffix with '_' to avoid the clash; the
        # original name is kept as the alias so serialization is unaffected.
        if (
            sanitized_field_name in self.types
            or sanitized_field_name in _PYTHON_BUILTIN_TYPE_NAMES
            or sanitized_field_name in _PYDANTIC_RESERVED_NAMES
        ):
            sanitized_field_name = sanitized_field_name + '_'

        # Resolve the default first: an optional (not-required) field with no
        # explicit default gets ``default=None`` and can therefore hold None at
        # runtime, which the annotation must admit (see ``defaults_to_none``).
        assert field_type.annotation_ast is not None
        annotation_ast: ast.expr = field_type.annotation_ast

        value = None
        defaults_to_none = False
        if field_schema.default is not None and isinstance(
            field_schema.default, (str, int, float, bool)
        ):
            default_ast: ast.expr = ast.Constant(field_schema.default)
            # An enum-typed field needs its default expressed as the enum, not a
            # bare scalar: ``mode: Mode = Field(default='ALWAYS')`` is a ``str``
            # where the annotation wants ``Mode``. Wrap it as ``Mode('ALWAYS')``
            # so it type-checks (pydantic already coerces at runtime). Guard on
            # the value being a declared member so a malformed spec default does
            # not raise at import time -- fall back to the raw constant instead.
            if (
                field_schema.enum
                and field_type.name
                and field_schema.default in field_schema.enum
            ):
                default_ast = _call(
                    func=_name(field_type.name),
                    args=[ast.Constant(field_schema.default)],
                )
            field_keywords.append(ast.keyword(arg='default', value=default_ast))
        elif field_schema.default is None and not is_required:
            # Only add default=None for optional (not required) fields
            # Nullable but required fields should NOT have a default
            field_keywords.append(ast.keyword(arg='default', value=ast.Constant(None)))
            defaults_to_none = True

        # Wrap the annotation in ``| None`` when the schema is nullable OR when
        # the field defaults to None: an omitted optional field is ``None`` at
        # runtime, so a bare ``T`` annotation is a lie the type-checker rejects.
        if (is_nullable or defaults_to_none) and not self._type_already_nullable(
            field_type
        ):
            annotation_ast = _union_expr(
                [field_type.annotation_ast, ast.Constant(value=None)]
            )

        if taken is not None:
            avoid = taken if sanitized_field_name == field_name else taken | keep
            while sanitized_field_name in avoid:
                sanitized_field_name += '_'
            taken.add(sanitized_field_name)

        if sanitized_field_name != field_name:
            field_keywords.append(
                ast.keyword(
                    arg='alias',
                    value=ast.Constant(field_name),  # original name before adding _
                )
            )
            field_name = sanitized_field_name

        # Forward OpenAPI validation constraints to Pydantic Field()
        field_keywords.extend(_schema_constraints_to_field_kwargs(field_schema))

        if field_keywords:
            value = _call(
                func=_name(Field.__name__),
                keywords=field_keywords,
            )

            field_type.add_implementation_import(module='pydantic', name=Field.__name__)

        return ast.AnnAssign(
            target=_name(field_name),
            annotation=annotation_ast,
            value=value,
            simple=1,
        )

    @classmethod
    def _type_already_nullable(cls, type_: Type) -> bool:
        """Check if a type's annotation already includes None."""
        return annotation_includes_none(type_.annotation_ast)

    def _build_allof_base_types(
        self, schema: Schema, base_name: str | None
    ) -> list[Type]:
        """Create object types for each ``allOf`` member to use as model bases."""
        bases: list[Type] = []
        for base_schema in schema.allOf or []:
            if isinstance(base_schema, bool):
                if not base_schema:
                    self._boolean_schema_to_type(
                        base_schema, context=f'{base_name or "<inline>"}.allOf'
                    )
                continue
            if isinstance(base_schema, Reference):
                # Reuse the model a $ref already built: rebuilding it can type
                # its fields differently and register a renamed duplicate.
                cached = self.schema_to_type(base_schema, base_name=base_name)
                if cached.type == 'model' and cached.name and not _is_enum(cached):
                    bases.append(cached)
                    continue
            bases.append(
                self._create_object_type(schema=base_schema, base_name=base_name)
            )
        return bases

    def _discriminator_is_literal(self, schema: Schema) -> bool:
        """Check that every variant pins the discriminator to one enum value.

        Pydantic v2 requires ``Literal`` types on the discriminator field.
        If any variant is missing the constraint we fall back to a plain union.
        """
        assert schema.discriminator is not None
        prop_name = schema.discriminator.propertyName
        if prop_name is None:
            # 3.2 lets a discriminator rely on ``defaultMapping`` alone; there
            # is no tag property to pin, so pydantic cannot dispatch on it.
            return False
        variants = schema.anyOf or schema.oneOf or []
        for variant in variants:
            if isinstance(variant, bool):
                return False
            resolved, _ = self._resolve_reference(variant)
            if not isinstance(resolved, Schema):
                return False
            props = resolved.properties or {}
            disc_prop = props.get(prop_name)
            if disc_prop is None or not isinstance(disc_prop, Schema):
                return False
            # A single-value enum or a const is the only reliable source of Literal.
            if _single_tag(disc_prop) is None:
                return False
        return True

    def _discriminator_tags_for(self, schema: Schema) -> dict[str, list[Any]]:
        """``{property: tag values}`` that ``schema`` carries as a union variant.

        A variant of a discriminated union (one ``_build_union_variant_type``
        emits ``Field(discriminator=...)`` for) must type its tag property as
        ``Literal['dog']``: pydantic rejects the union otherwise ("needs field
        'kind' to be of type Literal"), so every response would fail to parse.
        Variants are often built before the union that references them, so the
        whole document is scanned once, up front.
        """
        if self._discriminator_tags is None:
            self._discriminator_tags = self._collect_discriminator_tags()
        return self._discriminator_tags.get(id(schema), {})

    def _collect_discriminator_tags(self) -> dict[int, dict[str, list[Any]]]:
        tags: dict[int, dict[str, list[Any]]] = {}
        if self.openapi is None:
            return tags
        for union in _iter_schemas(self.openapi):
            if union.discriminator is None or not (union.oneOf or union.anyOf):
                continue
            try:
                prop = union.discriminator.propertyName
                if prop is None or not self._discriminator_is_literal(union):
                    continue
                for variant in union.oneOf or union.anyOf or []:
                    if isinstance(variant, bool):
                        continue
                    resolved, _ = self._resolve_reference(variant)
                    if not isinstance(resolved, Schema):
                        continue
                    disc_prop = cast('Schema', (resolved.properties or {})[prop])
                    tags.setdefault(id(resolved), {})[prop] = (
                        _single_tag(disc_prop) or []
                    )
            except (ValueError, KeyError, SchemaReferenceError):
                continue
        return tags

    def _build_union_variant_type(self, schema: Schema, base_name: str | None) -> Type:
        """Build an inline union type for an ``anyOf``/``oneOf`` schema.

        Uses ``schema_to_type`` for each variant to properly handle primitives,
        objects, etc., then wraps the union as ``Annotated[Union[...],
        Field(discriminator=...)]`` when the schema declares a discriminator —
        so Pydantic v2 enforces tag-based dispatch at validation time. Without
        this, polymorphic responses fall back to "first union member that
        validates wins", which silently mis-routes payloads when variants share
        field shapes.
        """
        types_ = [
            self.schema_to_type(t, base_name=base_name)
            for t in (schema.anyOf or schema.oneOf or [])
        ]

        # Variants can repeat a type: an alias (``A: {$ref: User}``) and its
        # target are the same model.
        members: dict[str, ast.expr] = {}
        for t in types_:
            if t.annotation_ast is not None:
                members.setdefault(ast.dump(t.annotation_ast), t.annotation_ast)
        union_ast = _union_expr(types=list(members.values()))

        extra_imports: dict[str, set[str]] = {}
        annotation_ast: ast.expr
        if (
            schema.discriminator is not None
            and len(members) > 1
            and self._discriminator_is_literal(schema)
        ):
            discriminator_kw = ast.keyword(
                arg='discriminator',
                value=ast.Constant(value=schema.discriminator.propertyName),
            )
            annotation_ast = ast.Subscript(
                value=_name('Annotated'),
                slice=ast.Tuple(
                    elts=[
                        union_ast,
                        _call(
                            func=_name(Field.__name__),
                            keywords=[discriminator_kw],
                        ),
                    ],
                    ctx=ast.Load(),
                ),
                ctx=ast.Load(),
            )
            extra_imports['typing'] = {'Annotated'}
            extra_imports.setdefault('pydantic', set()).add(Field.__name__)
        else:
            annotation_ast = union_ast

        union_type = Type(
            reference=None,
            name=None,  # Union type doesn't need a name, it's used inline
            annotation_ast=annotation_ast,
            implementation_ast=None,
            type='primitive',
        )
        union_type.copy_imports_from_sub_types(types_)
        for module, names in extra_imports.items():
            for n in names:
                union_type.add_annotation_import(module=module, name=n)
                union_type.add_implementation_import(module=module, name=n)
        return union_type

    def _build_pydantic_model_fields(
        self, schema: Schema, base_name: str | None
    ) -> tuple[list[ast.stmt], list[Type]]:
        """Build field assignments and resolve their types for each schema property."""
        body: list[ast.stmt] = []
        field_types: list[Type] = []
        required_fields = set(schema.required or [])
        properties = schema.properties or {}
        # Property names usable verbatim keep them; renamed ones step around.
        keep = frozenset(
            name
            for name in properties
            if name.isidentifier()
            and not keyword.iskeyword(name)
            and not name.startswith('_')
        )
        taken: set[str] = set()
        discriminator_tags = self._discriminator_tags_for(schema)
        for property_name, property_schema in properties.items():
            tag_values = discriminator_tags.get(property_name)
            if tag_values:
                field, tag_type = self._discriminator_tag_field(
                    property_name,
                    cast('Schema', property_schema),
                    tag_values,
                    is_required=property_name in required_fields,
                    taken=taken,
                    keep=keep,
                )
                body.append(field)
                field_types.append(tag_type)
                continue

            # Resolve reference to check for nullable
            resolved_schema: Any = property_schema
            if isinstance(property_schema, Reference):
                resolved_schema, _ = self._resolve_reference(property_schema)

            is_nullable = (
                self._is_nullable(resolved_schema)
                if isinstance(resolved_schema, Schema)
                else False
            )

            type_ = self.schema_to_type(
                property_schema,
                base_name=base_name,
                field_name=property_name,
            )
            is_required = property_name in required_fields
            field = self._create_pydantic_field(
                property_name,
                resolved_schema if isinstance(resolved_schema, Schema) else Schema(),
                type_,
                is_required,
                is_nullable,
                taken=taken,
                keep=keep,
            )

            body.append(field)
            field_types.append(type_)
        return body, field_types

    def _discriminator_tag_field(
        self,
        property_name: str,
        property_schema: Schema,
        tag_values: list[Any],
        *,
        is_required: bool,
        taken: set[str],
        keep: frozenset[str],
    ) -> tuple[ast.AnnAssign, Type]:
        """A union variant's tag property: ``kind: Literal['dog']``.

        Required when the spec requires it (as OpenAPI mandates for a
        discriminator). An optional tag defaults to its own value rather than
        ``None``, since a discriminator can never be ``None``.
        """
        tag_type = self._create_literal_type(Schema(enum=tag_values))
        field_schema = property_schema
        if not is_required:
            field_schema = property_schema.model_copy(update={'default': tag_values[0]})
        field = self._create_pydantic_field(
            property_name,
            field_schema,
            tag_type,
            is_required,
            False,
            taken=taken,
            keep=keep,
        )
        return field, tag_type

    def _prepend_model_config_and_docstring(
        self, body: list[ast.stmt], schema: Schema, name: str
    ) -> list[ast.stmt]:
        """Prepend ``model_config``/deprecation-docstring statements to a model body.

        For Pydantic v2 (default), mirrors ``additionalProperties: false`` via
        ``model_config = {'extra': 'forbid'}``.  For Pydantic v1, emits the
        equivalent nested ``class Config: extra = 'forbid'`` form instead.
        """
        if schema.additionalProperties is False:
            if self.pydantic_version == 1:
                # Pydantic v1: class Config: extra = 'forbid'
                config_class = ast.ClassDef(
                    name='Config',
                    bases=[],
                    keywords=[],
                    body=[
                        ast.Assign(
                            targets=[_name('extra')],
                            value=ast.Constant(value='forbid'),
                        )
                    ],
                    decorator_list=[],
                    type_params=[],
                )
                body = [config_class] + body
            else:
                # Pydantic v2: model_config = {'extra': 'forbid'}
                model_config_assign = ast.Assign(
                    targets=[_name('model_config')],
                    value=ast.Dict(
                        keys=[ast.Constant(value='extra')],
                        values=[ast.Constant(value='forbid')],
                    ),
                )
                body = [model_config_assign] + body

        if schema.deprecated:
            deprecation_doc = ast.Expr(
                value=ast.Constant(
                    value=f'{name} is deprecated.\n\n.. deprecated::\n    This model is deprecated.'
                )
            )
            body = [deprecation_doc] + body if body else [deprecation_doc]

        return body

    @staticmethod
    def _attach_model_dependencies(
        type_: Type, base_bases: list[Type], field_types: list[Type]
    ) -> None:
        """Register base-class and field-type dependencies on a generated model Type."""
        for base in base_bases:
            type_.add_dependency(base)

        for field_type in field_types:
            if field_type.name:
                type_.dependencies.add(field_type.name)
            # Always propagate transitive deps, even from anonymous types
            # (e.g. dict[str, SomeModel] or list[SomeModel] where the outer
            # type has no name of its own but SomeModel is a dependency).
            type_.dependencies.update(field_type.dependencies)

    def _finalize_model_type(
        self, type_: Type, base_bases: list, field_types: list
    ) -> None:
        """Attach dependencies and pydantic imports to a freshly built model Type."""
        self._attach_model_dependencies(type_, base_bases, field_types)
        type_.add_implementation_import(module='pydantic', name=BaseModel.__name__)
        type_.add_implementation_import(module='pydantic', name=Field.__name__)
        type_.copy_imports_from_sub_types(field_types)

    def _create_pydantic_model(
        self, schema: Schema, name: str | None = None, base_name: str | None = None
    ) -> Type:
        # Compute the stable name early so we can pre-register a placeholder
        # before any recursive allOf-base or field resolution happens.
        stable_name = name or (
            sanitize_identifier(schema.title) if schema.title else None
        )

        # Cycle guard: if we are already building this model (allOf cycle or
        # re-entry during field resolution), return the placeholder immediately.
        # Mark every model currently on the build stack as cyclic — they all
        # participate in the cycle that just closed.
        if stable_name and stable_name in self._building:
            self._cyclic.update(self._building)
            return self.types[stable_name]

        # Pre-register a placeholder before ANY recursive step so that
        # back-references ($ref pointing at this model) hit the cache in
        # schema_to_type instead of recursing forever.
        own_placeholder = False
        if stable_name and stable_name not in self.types:
            type_shell = Type(
                reference=None,
                name=stable_name,
                annotation_ast=_name(stable_name),
                implementation_ast=None,
                dependencies=set(),
                type='model',
            )
            self.types[stable_name] = type_shell
            self._building.append(stable_name)
            own_placeholder = True

        base_bases = self._build_allof_base_types(schema, base_name)

        if schema.anyOf or schema.oneOf:
            # Named anyOf/oneOf schemas: discard the placeholder because
            # _build_union_variant_type returns an anonymous inline union.
            if own_placeholder and stable_name is not None:
                self._building.remove(stable_name)
                del self.types[stable_name]
            # Recursive-union guard: an inlined union has no cached class for the
            # $ref cycle guard to break on, so a variant that (transitively) refs
            # back to this same union recurses forever. Track in-progress union
            # names and fall back to ``Any`` for the self-referential arm.
            if stable_name is not None:
                if stable_name in self._building_unions:
                    return self._make_any_type()
                self._building_unions.add(stable_name)
                try:
                    return self._build_union_variant_type(schema, base_name)
                finally:
                    self._building_unions.discard(stable_name)
            return self._build_union_variant_type(schema, base_name)

        name = stable_name or 'UnnamedModel'

        base_names = [b.name for b in base_bases if b.name] or [BaseModel.__name__]
        base_exprs: list[ast.expr] = [_name(base) for base in base_names]

        body, field_types = self._build_pydantic_model_fields(schema, base_name)
        body = self._prepend_model_config_and_docstring(body, schema, name)

        model = ast.ClassDef(
            name=name,
            bases=base_exprs,
            keywords=[],
            body=body or [ast.Pass()],
            decorator_list=[],
            type_params=[],
        )

        if own_placeholder:
            # Mutate the pre-registered placeholder in-place so that any Type
            # reference captured during field building still points to the
            # fully-built object.
            type_ = self.types[name]  # same object as type_shell
            type_.implementation_ast = model
            self._finalize_model_type(type_, base_bases, field_types)
            self._building.remove(name)
        else:
            type_ = Type(
                reference=None,
                name=name,
                annotation_ast=_name(name),
                implementation_ast=model,
                dependencies=set(),
                type='model',
            )
            self._finalize_model_type(type_, base_bases, field_types)

        type_ = self.add_type(type_, base_name=base_name)
        return type_

    def _create_array_type(self, schema: Schema, base_name: str | None = None) -> Type:
        if schema.type != DataType.array:
            raise ValueError('Schema is not an array')

        if schema.items is None or schema.items is True:
            type_ = Type(
                reference=None,
                name=None,
                type='primitive',
                annotation_ast=_subscript(
                    list.__name__,
                    ast.Name(id=Any.__name__, ctx=ast.Load()),
                ),
            )

            type_.add_annotation_import(module=list.__module__, name=list.__name__)
            type_.add_annotation_import(module=Any.__module__, name=Any.__name__)

            return type_

        item_type = self.schema_to_type(schema.items, base_name=base_name)
        assert item_type.annotation_ast is not None

        type_ = Type(
            None,
            None,
            annotation_ast=_subscript(
                list.__name__,
                item_type.annotation_ast,
            ),
            implementation_ast=None,
            type='primitive',
        )

        type_.add_annotation_import(list.__module__, list.__name__)
        type_.copy_imports_from_sub_types([item_type])

        if item_type:
            type_.add_dependency(item_type)

        return type_

    def _create_object_type(
        self,
        schema: Schema | Reference,
        name: str | None = None,
        base_name: str | None = None,
        fallback_name: str | None = None,
        owner_ref: str | None = None,
    ) -> Type:
        """Build the type for an object (or composition) schema.

        ``name`` is the schema's own name (from its ``$ref`` or ``title``);
        ``fallback_name`` is a caller-derived name (an inline parameter's
        model) used only when the schema has none. ``owner_ref`` is the
        ``$ref`` the schema was reached through, which decides whether it may
        take a name reserved by a component (see ``_claim_name``).
        """
        if isinstance(schema, Reference):
            owner_ref = schema.ref
        resolved, schema_name = self._resolve_reference(schema)
        if isinstance(resolved, bool):
            return self._boolean_schema_to_type(
                resolved, context=schema_name or name or base_name or '<inline>'
            )

        # Handle additionalProperties for dict-like types
        if (
            not resolved.properties
            and not resolved.allOf
            and not resolved.anyOf
            and not resolved.oneOf
        ):
            # Check for additionalProperties to determine value type
            value_type_ast: ast.expr = ast.Name(id=Any.__name__, ctx=ast.Load())
            value_type_imports: dict[str, set[str]] = {Any.__module__: {Any.__name__}}

            if (
                resolved.additionalProperties is not None
                and resolved.additionalProperties is not True
            ):
                if resolved.additionalProperties is False:
                    # No additional properties allowed - still generate dict[str, Any]
                    pass
                elif isinstance(resolved.additionalProperties, (Schema, Reference)):
                    # additionalProperties has a schema - use it for value type
                    additional_type = self.schema_to_type(
                        resolved.additionalProperties, base_name=base_name
                    )
                    assert additional_type.annotation_ast is not None
                    value_type_ast = additional_type.annotation_ast
                    value_type_imports = additional_type.annotation_imports.copy()

            type_ = Type(
                None,
                None,
                annotation_ast=_subscript(
                    dict.__name__,
                    ast.Tuple(
                        elts=[
                            ast.Name(id=str.__name__, ctx=ast.Load()),
                            value_type_ast,
                        ]
                    ),
                ),
                implementation_ast=None,
                type='primitive',
            )

            type_.add_annotation_import(dict.__module__, dict.__name__)
            for module, names in value_type_imports.items():
                for name_import in names:
                    type_.add_annotation_import(module, name_import)
            # Track the value-type as a dependency so the topological sort
            # emits it before any model that contains this dict-typed field.
            if (
                resolved.additionalProperties is not None
                and resolved.additionalProperties is not True
                and resolved.additionalProperties is not False
                and isinstance(resolved.additionalProperties, (Schema, Reference))
            ):
                # additional_type was built above; re-reference it here.
                # We do a quick look-up: if a named type was registered, add it.
                if additional_type.name:
                    type_.dependencies.add(additional_type.name)
                type_.dependencies.update(additional_type.dependencies)

            return type_

        own_name = schema_name or name
        if not own_name and self._is_allof_alias(resolved):
            # ``allOf: [$ref]`` is the usual way to decorate a reference (with a
            # description or ``nullable``); an anonymous wrapper subclass adds
            # nothing, so use the referenced type itself.
            return self.schema_to_type(
                cast('list', resolved.allOf)[0], base_name=base_name
            )

        return self._create_pydantic_model(
            resolved,
            self._claim_name(own_name or fallback_name, owner_ref),
            base_name=base_name,
        )

    def _component_names(self) -> dict[str, set[str]]:
        """Model name -> refs of the components that generate a model by that name.

        A component is named after its ``title`` when it has one, else its key.
        """
        if self._component_name_owners is None:
            owners: dict[str, set[str]] = {}
            components = self.openapi.components if self.openapi else None
            for key, schema in ((components and components.schemas) or {}).items():
                if isinstance(schema, bool):
                    continue
                title = getattr(schema, 'title', None)
                model_name = sanitize_identifier(title or key)
                ref = f'#/components/schemas/{key}'
                owners.setdefault(model_name, set()).add(ref)
            self._component_name_owners = owners
        return self._component_name_owners

    def _claim_name(self, name: str | None, owner_ref: str | None) -> str | None:
        """``name``, or a suffixed variant when a different component owns it.

        Components keep their own names however late they are first
        referenced; derived names (inline parameter models, schemas reached
        through a nested JSON Pointer) yield to them with a numeric suffix.
        """
        reserved = self._component_names()
        owners = reserved.get(name) if name else None
        if not name or not owners or owner_ref in owners:
            return name
        counter = 1
        while f'{name}{counter}' in reserved:
            counter += 1
        return f'{name}{counter}'

    @staticmethod
    def _is_allof_alias(schema: Schema) -> bool:
        """True for an ``allOf`` of exactly one member that adds no structure."""
        ap = schema.additionalProperties
        return (
            len(schema.allOf or []) == 1
            and not schema.properties
            and not schema.anyOf
            and not schema.oneOf
            and not schema.patternProperties
            and not isinstance(ap, (Schema, Reference))
            and ap is not False
            and schema.discriminator is None
        )

    def _referenced_type_name(self, ref: Reference) -> str | None:
        """Registry name a ``$ref``-ed schema is stored under.

        ``_create_object_type`` prefers a schema's ``title`` over its ``$ref``
        key when naming the generated model, so the two can differ (Stripe:
        key ``charge``, title ``Charge``). The cycle guard must know that
        title name or it misses the cache and rebuilds recursive schemas
        forever. Returns ``None`` for refs that cannot be resolved.
        """
        try:
            resolved, ref_based = self._resolve_reference(ref)
        except (ValueError, SchemaReferenceError):
            return None
        title = getattr(resolved, 'title', None)
        return self._claim_name(
            sanitize_identifier(title) if title else ref_based, ref.ref
        )

    def _boolean_schema_to_type(self, value: bool, context: str) -> Type:
        """Map a JSON Schema boolean (`true` / `false`) to a Python type."""
        if value:
            return self._make_any_type()
        # Every reference to a ``false`` component lands here with the same
        # context (the component name); warn once per location, not per use.
        if context not in self._warned_false_schemas:
            self._warned_false_schemas.add(context)
            logger.warning(
                'Boolean `false` schema encountered for %s; falling back to Any.',
                context,
            )
        return self._make_any_type()

    def schema_to_type(
        self,
        schema: Schema | Reference | bool,
        base_name: str | None = None,
        field_name: str | None = None,
        fallback_name: str | None = None,
    ) -> Type:
        """Map ``schema`` to a Python type.

        ``fallback_name`` names the model an inline, untitled object schema becomes;
        without it the model is called ``UnnamedModel`` (numbered on reuse).
        """
        if isinstance(schema, bool):
            context = '.'.join(part for part in (base_name, field_name) if part)
            return self._boolean_schema_to_type(schema, context=context or '<inline>')
        if not isinstance(schema, Reference):
            return self._schema_to_type_uncached(
                schema, base_name, field_name, fallback_name
            )

        # A ``$ref`` is cached by its own path: the generated model can be named
        # after the schema's ``title`` rather than its component key (Stripe:
        # key ``charge``, title ``Charge``), and titles are not unique -- two
        # schemas titled ``Address`` are different models -- so neither name is
        # a safe cache key on its own.
        ref = schema.ref
        known = self._ref_type_names.get(ref)
        if known is not None and known in self.types:
            if known in self._building:
                self._cyclic.update(self._building)
            return self.types[known]

        aliased = self._alias_to_type(schema, base_name, field_name)
        if aliased is not None:
            return aliased

        # Re-entry while this very ref is still being built (a recursive
        # schema): break on its own placeholder, registered under the name the
        # build is using -- which may be the title-derived one.
        in_progress = self._refs_in_progress.get(ref)
        if in_progress is not None and in_progress in self._building:
            self._cyclic.update(self._building)
            return self.types[in_progress]

        self._refs_in_progress[ref] = self._referenced_type_name(schema) or ''
        try:
            type_ = self._schema_to_type_uncached(schema, base_name, field_name)
        finally:
            self._refs_in_progress.pop(ref, None)
        if type_.name and type_.name in self.types:
            self._ref_type_names[ref] = type_.name
        return type_

    def _alias_to_type(
        self, ref: Reference, base_name: str | None, field_name: str | None
    ) -> Type | None:
        """The target's type when ``ref`` points at a bare ``$ref`` alias.

        ``UserAlias: {$ref: User}`` reuses ``User`` instead of emitting an
        identical ``UserAlias`` class, and registers ``UserAlias = User`` so
        the name still exists in the generated models. Chains (``A -> B ->
        User``) alias every hop to the final model. Returns ``None`` when
        ``ref`` is not an alias.
        """
        target_ref = self._schema_resolver().alias_target(ref.ref)
        if target_ref is None:
            return None
        # Follows the whole chain first, so a $ref cycle raises here.
        self._resolve_reference(ref)
        target = self.schema_to_type(target_ref, base_name, field_name)
        if target.name is None or target.name not in self.types:
            return target
        self._ref_type_names[ref.ref] = target.name
        alias_name = sanitize_identifier(ref.ref.rsplit('/', 1)[-1])
        direct = (
            ref.ref.startswith(_COMPONENT_SCHEMA_PREFIX)
            and '/' not in (ref.ref[len(_COMPONENT_SCHEMA_PREFIX) :])
        )
        if direct and alias_name != target.name and alias_name not in self.types:
            self.types[alias_name] = Type(
                reference=ref.ref,
                name=alias_name,
                type='root',
                annotation_ast=_name(target.name),
                implementation_ast=ast.Assign(
                    targets=[ast.Name(id=alias_name, ctx=ast.Store())],
                    value=_name(target.name),
                ),
                dependencies={target.name},
            )
        return target

    def _schema_to_type_uncached(
        self,
        schema: Schema | Reference,
        base_name: str | None = None,
        field_name: str | None = None,
        fallback_name: str | None = None,
    ) -> Type:
        resolved, schema_name = self._resolve_reference(schema)
        if isinstance(resolved, bool):
            return self._boolean_schema_to_type(
                resolved, context=schema_name or base_name or field_name or '<inline>'
            )
        owner_ref = schema.ref if isinstance(schema, Reference) else None

        # Use schema_name (from $ref) as base_name for nested types if available
        # This ensures enums inside Pet get names like "PetStatus" not "addPetRequestBodyStatus"
        effective_base_name = schema_name or base_name

        # ``not`` schemas describe what a value *isn't* -- Pydantic doesn't have
        # a 1:1 translation, so silently treating them as whatever the outer
        # type says would produce a model that accepts forbidden values. Log a
        # warning and fall back to ``Any`` so the payload is still accepted but
        # the looseness is visible.
        if getattr(resolved, 'not_', None) is not None:
            logger.warning(
                'OpenAPI ``not`` schema encountered for %s; falling back to '
                'Any (Pydantic has no direct equivalent).',
                effective_base_name or field_name or '<inline>',
            )
            return self._make_any_type()

        const_type = self._const_type(resolved)
        if const_type is not None:
            return const_type

        if resolved.type == DataType.array:
            type_ = self._create_array_type(
                schema=resolved, base_name=effective_base_name
            )
        elif self._is_empty_schema(resolved):
            # An empty schema (``{}``) means "any value", not an object. Emit
            # ``Any`` so string/number/null/array elements are accepted; routing
            # it to ``_create_object_type`` would wrongly yield ``dict[str, Any]``.
            type_ = self._make_any_type()
        elif resolved.type == DataType.object or resolved.type is None:
            type_ = self._create_object_type(
                resolved,
                name=schema_name,
                base_name=effective_base_name,
                fallback_name=fallback_name,
                owner_ref=owner_ref,
            )
        elif isinstance(resolved.type, list) and (
            resolved.properties
            or resolved.allOf
            or (
                (resolved.anyOf or resolved.oneOf)
                and self._get_non_null_type(resolved) in (None, DataType.object)
            )
        ):
            # OpenAPI 3.0 nullable object/composition schema converted to a
            # type array by the spec adapter (``nullable: true`` with no
            # explicit ``type`` becomes ``type: [null]``). Build the object or
            # composition and wrap it nullable, rather than reading the type
            # array alone (which would yield a bare ``None``).
            type_ = self._create_object_type(
                resolved,
                name=schema_name,
                base_name=effective_base_name,
                fallback_name=fallback_name,
                owner_ref=owner_ref,
            )
            if self._is_nullable(resolved):
                type_ = self._make_nullable_type(type_)
        elif self._is_structured_type_array(resolved):
            type_ = self._type_array_to_type(
                resolved, base_name=effective_base_name, field_name=field_name
            )
        else:
            type_ = self._get_primitive_type_ast(
                resolved, base_name=effective_base_name, field_name=field_name
            )

        return type_

    @staticmethod
    def _const_type(schema: Schema) -> Type | None:
        """``Literal[value]`` for a ``const`` schema, or ``None`` if there is none.

        Only values ``Literal`` can spell are handled (str, int, bool, null);
        a float or container ``const`` keeps its ordinary type.
        """
        if 'const' not in schema.model_fields_set:
            return None
        value = schema.const
        annotation: ast.expr
        if value is None:
            annotation = ast.Constant(value=None)
        elif isinstance(value, (str, int, bool)):
            annotation = _subscript('Literal', ast.Constant(value=value))
        else:
            return None
        type_ = Type(
            None,
            None,
            annotation_ast=annotation,
            implementation_ast=None,
            type='primitive',
        )
        if value is not None:
            type_.add_annotation_import('typing', 'Literal')
        return type_

    def _non_null_types(self, schema: Schema) -> list[DataType]:
        assert isinstance(schema.type, list)
        return [t for t in schema.type if t != DataType.null]

    def _is_structured_type_array(self, schema: Schema) -> bool:
        """True for a type array the primitive mapping cannot express alone.

        That is several non-null types (``[string, integer]``) or an array or
        object member (``[array, null]``); a plain ``[string, null]`` or an
        enum stays on the primitive path.
        """
        if not isinstance(schema.type, list) or schema.enum:
            return False
        non_null = self._non_null_types(schema)
        return len(non_null) > 1 or any(
            t in (DataType.array, DataType.object) for t in non_null
        )

    def _type_array_to_type(
        self, schema: Schema, base_name: str | None, field_name: str | None
    ) -> Type:
        """Union of the schema typed as each member of its ``type`` array."""
        members = [
            self._schema_to_type_uncached(
                schema.model_copy(update={'type': member}), base_name, field_name
            )
            for member in self._non_null_types(schema)
        ]
        if len(members) == 1:
            type_ = members[0]
        else:
            type_ = Type(
                None,
                None,
                annotation_ast=_union_expr(
                    [m.annotation_ast for m in members if m.annotation_ast is not None]
                ),
                implementation_ast=None,
                type='primitive',
            )
            type_.copy_imports_from_sub_types(members)
            for member in members:
                type_.add_dependency(member)
        if self._is_nullable(schema):
            type_ = self._make_nullable_type(type_)
        return type_

    def get_sorted_types(self) -> list[Type]:
        """Return the types in dependency order via a topological sort.

        Types with no dependencies come first.
        """
        sorted_types: list[Type] = []
        temp_mark: set[str] = set()
        perm_mark: set[str] = set()

        def visit(type_: Type) -> None:
            name = type_.name
            if name is None or name in perm_mark:
                return
            if name in temp_mark:
                # Cycle in the dependency graph — skip to break it gracefully.
                # Cyclic models are handled at emit time via model_rebuild().
                return

            temp_mark.add(name)

            # Sorted: iterating the set directly would make the emitted model
            # order depend on PYTHONHASHSEED.
            for dep_name in sorted(type_.dependencies):
                if dep_name in self.types:
                    visit(self.types[dep_name])

            perm_mark.add(name)
            temp_mark.remove(name)
            sorted_types.append(type_)

        for type_ in self.types.values():
            if type_.name not in perm_mark:
                visit(type_)

        return list(reversed(sorted_types))


# =============================================================================
# Type Registry
# =============================================================================


# =============================================================================
# Model Name Collector
# =============================================================================


class ModelNameCollector(ast.NodeVisitor):
    """AST visitor that collects model names from function definitions.

    This visitor walks AST nodes and identifies Name nodes that match
    a set of available model names, allowing us to determine which
    models are actually referenced in generated code.

    Example:
        >>> available = {'Pet', 'User', 'Order'}
        >>> collector = ModelNameCollector(available)
        >>> collector.visit(some_function_ast)
        >>> print(collector.used_models)
        {'Pet', 'User'}
    """

    def __init__(self, available_models: set[str]):
        """Initialize the collector.

        Args:
            available_models: Set of model names that are available for import.
        """
        self.available_models = available_models
        self.used_models: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        """Visit a Name node and check if it's an available model."""
        if node.id in self.available_models:
            self.used_models.add(node.id)
        self.generic_visit(node)


def collect_used_model_names(
    nodes: Iterable[ast.AST],
    typegen_types: dict[str, 'Type'],
) -> set[str]:
    """Collect model names that the given generated code references.

    Only collects models that have implementations (defined in models.py).

    Args:
        nodes: Generated AST nodes, typically the emitted endpoint functions.
        typegen_types: Dictionary mapping type names to Type objects.

    Returns:
        Set of model names the nodes reference.
    """
    available_models = {
        type_.name
        for type_ in typegen_types.values()
        if type_.name and type_.implementation_ast
    }

    collector = ModelNameCollector(available_models)
    for node in nodes:
        collector.visit(node)
    return collector.used_models
