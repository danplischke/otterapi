"""Schema loading and resolution utilities for OpenAPI documents.

This module provides utilities for:
- Loading OpenAPI schemas from various sources (URLs, local files, YAML/JSON)
- Automatic version detection and upgrading of older OpenAPI/Swagger specifications
- Resolving $ref references and managing schema lookups in OpenAPI documents
"""

import functools
import json
import logging
import re
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote, urljoin, urlparse

import httpx2
import yaml
from pydantic import TypeAdapter, ValidationError

from otterapi.exceptions import (
    SchemaError,
    SchemaLoadError,
    SchemaReferenceError,
    SchemaValidationError,
)
from otterapi.openapi import UniversalOpenAPI
from otterapi.openapi.v3_2 import (
    Parameter as OpenAPIParameter,
    Reference,
    RequestBody as OpenAPIRequestBody,
    Response as OpenAPIResponse,
    Schema,
)
from otterapi.openapi.v3_2.v3_2 import OpenAPI as OpenAPIv3

logger = logging.getLogger(__name__)

__all__ = [
    'SchemaLoader',
    'SchemaResolver',
]


# =============================================================================
# Schema Loader
# =============================================================================


class SchemaLoader:
    """Loads OpenAPI schemas from URLs or file paths.

    This class provides a unified interface for loading OpenAPI schemas
    from different sources (HTTP URLs or local files), supporting both
    JSON and YAML formats. It also handles automatic version detection
    and upgrading of Swagger 2.0 and older OpenAPI 3.x specifications.

    Features:
        - Load from URLs (http/https) or local file paths
        - Support for both JSON and YAML formats
        - Automatic version detection (Swagger 2.0, OpenAPI 3.0, 3.1, 3.2)
        - Automatic upgrade to OpenAPI 3.2 for code generation
        - External $ref resolution for URLs and relative files
        - Caching of loaded external schemas

    Example:
        >>> loader = SchemaLoader()
        >>> schema = loader.load('https://api.example.com/openapi.json')
        >>> # or
        >>> schema = loader.load('/path/to/openapi.yaml')
        >>> # or with external ref resolution
        >>> loader = SchemaLoader(resolve_external_refs=True)
        >>> schema = loader.load('./api.yaml')
    """

    def __init__(
        self,
        http_client: httpx2.Client | None = None,
        resolve_external_refs: bool = False,
        base_path: str | Path | None = None,
        lenient: bool = False,
    ):
        """Initialize the schema loader.

        Args:
            http_client: Optional HTTP client to use for URL requests.
                        If not provided, a default client will be created.
            resolve_external_refs: Whether to resolve external $ref references.
                                  If True, external URLs and relative file paths
                                  will be loaded and inlined.
            base_path: Base path for resolving relative file references.
                      Defaults to current working directory.
            lenient: When True, drop unrecognized, structurally-invalid fields
                    from the specification (e.g. stray keys emitted by some
                    generators) instead of failing validation. Dropped fields
                    are reported as warnings. Vendor extensions (``x-*``) are
                    always preserved, in both strict and lenient mode. The one
                    exception is the type-discriminated security-scheme objects,
                    which still reject unknown keys (including ``x-*``) so their
                    variant union stays unambiguous.
        """
        self._http_client = http_client
        self._resolve_external_refs = resolve_external_refs
        self._base_path = Path(base_path) if base_path else Path.cwd()
        self._external_cache: dict[str, dict] = {}
        self._upgrade_warnings: list[str] = []
        self._lenient = lenient

    def load(self, source: str) -> OpenAPIv3:
        """Load and validate an OpenAPI schema from a URL or file path.

        This method:
        1. Loads the content from the source (URL or file)
        2. Parses JSON or YAML content
        3. Detects the OpenAPI version
        4. Optionally resolves external $ref references
        5. Upgrades older versions to OpenAPI 3.2
        6. Validates the final schema

        Args:
            source: URL or file path to the OpenAPI schema.

        Returns:
            Validated OpenAPIv3 (3.2) object.

        Raises:
            SchemaLoadError: If the schema cannot be loaded from the source.
            SchemaValidationError: If the schema is not valid OpenAPI.
            SchemaError: If upgrading the schema to OpenAPI 3.2 fails.
        """
        try:
            if self._is_url(source):
                content = self._load_from_url(source)
            else:
                content = self._load_from_file(source)
                source_path = Path(source)
                if source_path.is_absolute():
                    self._base_path = source_path.parent
                else:
                    self._base_path = (Path.cwd() / source_path).parent

            if self._resolve_external_refs:
                content = self._resolve_refs(content, source)

            return self._validate_and_upgrade(content, source)

        except SchemaError:
            raise
        except Exception as e:
            raise SchemaLoadError(source, cause=e)

    def get_upgrade_warnings(self) -> list[str]:
        """Get any warnings generated during schema upgrade."""
        return self._upgrade_warnings.copy()

    def get_detected_version(self, content: dict) -> str:
        """Detect the OpenAPI/Swagger version from schema content."""
        if 'swagger' in content:
            return content.get('swagger', '2.0')
        openapi_version = content.get('openapi', '3.0.0')
        if openapi_version.startswith('3.0'):
            return '3.0'
        elif openapi_version.startswith('3.1'):
            return '3.1'
        elif openapi_version.startswith('3.2'):
            return '3.2'
        return openapi_version

    def _is_url(self, text: str) -> bool:
        """Check if a string is a URL."""
        try:
            result = urlparse(text)
            return result.scheme in ('http', 'https')
        except ValueError:
            return False

    def _load_from_url(self, url: str) -> dict:
        """Load schema content from a URL."""
        try:
            if self._http_client:
                response = self._http_client.get(url)
            else:
                response = httpx2.get(url, follow_redirects=True, timeout=30.0)

            response.raise_for_status()
            content_type = response.headers.get('content-type', '')
            content = response.text

            if 'yaml' in content_type or url.endswith(('.yaml', '.yml')):
                return yaml.safe_load(content)
            else:
                return json.loads(content)

        except httpx2.HTTPError as e:
            raise SchemaLoadError(url, cause=e)
        except (json.JSONDecodeError, yaml.YAMLError) as e:
            raise SchemaLoadError(url, cause=e)

    def _load_from_file(self, file_path: str) -> dict:
        """Load schema content from a file."""
        path = Path(file_path)
        if not path.is_absolute():
            path = self._base_path / path

        if not path.exists():
            raise SchemaLoadError(
                str(file_path), cause=FileNotFoundError(f'File not found: {path}')
            )

        try:
            content = path.read_text(encoding='utf-8')
            if path.suffix.lower() in ('.yaml', '.yml'):
                return yaml.safe_load(content)
            else:
                return json.loads(content)
        except (json.JSONDecodeError, yaml.YAMLError) as e:
            raise SchemaLoadError(str(file_path), cause=e)
        except OSError as e:
            raise SchemaLoadError(str(file_path), cause=e)

    def _resolve_refs(self, content: dict, source: str) -> dict:
        """Resolve all external $ref references in the schema."""
        return self._resolve_refs_recursive(content, source, set())

    def _resolve_refs_recursive(self, obj: Any, base: str, visited: set[str]) -> Any:
        """Recursively resolve external references."""
        if isinstance(obj, dict):
            if '$ref' in obj:
                ref = obj['$ref']
                if not ref.startswith('#'):
                    return self._resolve_external_ref(ref, base, visited)
            return {
                k: self._resolve_refs_recursive(v, base, visited)
                for k, v in obj.items()
            }
        elif isinstance(obj, list):
            return [self._resolve_refs_recursive(item, base, visited) for item in obj]
        return obj

    def _resolve_external_ref(self, ref: str, base: str, visited: set[str]) -> dict:
        """Resolve an external $ref reference."""
        if '#' in ref:
            file_part, pointer = ref.split('#', 1)
        else:
            file_part, pointer = ref, ''

        if self._is_url(file_part):
            location = file_part
        elif self._is_url(base):
            location = urljoin(base, file_part)
        else:
            base_path = Path(base).parent if not Path(base).is_dir() else Path(base)
            location = str(base_path / file_part)

        cache_key = f'{location}#{pointer}'
        if cache_key in visited:
            logger.warning(f'Circular reference detected: {cache_key}')
            return {'$ref': ref}

        visited = visited | {cache_key}

        if location not in self._external_cache:
            try:
                if self._is_url(location):
                    self._external_cache[location] = self._load_from_url(location)
                else:
                    self._external_cache[location] = self._load_from_file(location)
            except SchemaLoadError:
                logger.warning(f'Failed to resolve external reference: {ref}')
                return {'$ref': ref}

        content = self._external_cache[location]

        if pointer:
            content = self._resolve_json_pointer(content, pointer)

        return self._resolve_refs_recursive(content, location, visited)

    def _resolve_json_pointer(self, obj: Any, pointer: str) -> Any:
        """Resolve a JSON pointer within an object."""
        if not pointer or pointer == '/':
            return obj

        parts = pointer.strip('/').split('/')
        current = obj

        for part in parts:
            part = _unescape_pointer_token(part)
            if isinstance(current, dict):
                if part not in current:
                    raise ValueError(f'JSON pointer path not found: {pointer}')
                current = current[part]
            elif isinstance(current, list):
                if not _ARRAY_INDEX.fullmatch(part) or int(part) >= len(current):
                    raise ValueError(f'JSON pointer path not found: {pointer}')
                current = current[int(part)]
            else:
                raise ValueError(f'JSON pointer path not found: {pointer}')

        return current

    def _validate_and_upgrade(self, content: dict, source: str) -> OpenAPIv3:
        """Validate and upgrade schema content to OpenAPI 3.2."""
        self._upgrade_warnings = []
        dropped_keys: set[str] = set()
        context = {'lenient': self._lenient, 'dropped_keys': dropped_keys}

        try:
            universal: UniversalOpenAPI = TypeAdapter(UniversalOpenAPI).validate_python(
                content, context=context
            )
        except ValidationError as e:
            raise SchemaValidationError(
                source, errors=self._format_validation_errors(e)
            )

        if dropped_keys:
            summary = (
                f'Lenient mode dropped {len(dropped_keys)} unrecognized field '
                f'name(s) from the specification: '
                f'{", ".join(sorted(dropped_keys))}'
            )
            logger.warning(summary)
            self._upgrade_warnings.append(summary)

        try:
            schema = universal.root

            if isinstance(schema, OpenAPIv3):
                return schema

            while not isinstance(schema, OpenAPIv3):
                schema, warnings = schema.upgrade()
                self._upgrade_warnings.extend(warnings)

            return schema

        except SchemaError:
            raise
        except ValidationError as e:
            raise SchemaValidationError(
                source, errors=self._format_validation_errors(e)
            ) from e
        except Exception as e:
            raise SchemaError(f"Failed to upgrade schema from '{source}': {e}") from e

    def _format_validation_errors(
        self, error: ValidationError, limit: int = 15
    ) -> list[str]:
        """Render a pydantic ``ValidationError`` into concise messages.

        Identical problems that repeat across the document are grouped, so a
        spec with one mistake in fifty places reports it once.
        """
        grouped: dict[str, str] = {}
        for err in error.errors():
            msg = err.get('msg', '')
            loc = '.'.join(str(part) for part in err.get('loc', ()) if str(part))
            grouped.setdefault(msg, loc)

        messages = [f'{loc}: {msg}' if loc else msg for msg, loc in grouped.items()]
        if len(messages) > limit:
            hidden = len(messages) - limit
            messages = messages[:limit]
            messages.append(f'... and {hidden} more distinct validation error(s)')

        if not self._lenient:
            messages.append(
                'Hint: re-run with --lenient (or set lenient: true in your '
                'config) to drop unrecognized fields instead of failing.'
            )
        return messages


# =============================================================================
# Schema Resolver
# =============================================================================


def _unescape_pointer_token(token: str) -> str:
    """Decode a JSON Pointer reference token.

    A URI fragment is percent-decoded first, then RFC 6901 applies
    (``~1`` is ``/``, ``~0`` is ``~``).
    """
    return unquote(token).replace('~1', '/').replace('~0', '~')


_ARRAY_INDEX = re.compile(r'(0|[1-9][0-9]*)')


@functools.cache
def _schema_keyword_fields(model: type[Schema]) -> dict[str, str]:
    """Map each subschema-holding keyword of ``model`` to its attribute name."""
    return {
        (field.alias or attr): attr
        for attr, field in model.model_fields.items()
        if 'Schema' in str(field.annotation)
    }


class SchemaResolver:
    """Resolves $ref references and manages schema lookups in OpenAPI documents.

    This class provides a centralized way to resolve JSON References ($ref) in
    OpenAPI documents, supporting both local references (within the same document)
    and caching resolved references for performance.

    Example:
        >>> resolver = SchemaResolver(openapi_doc)
        >>> schema, name = resolver.resolve_reference(ref)
        >>> all_schemas = resolver.get_all_schemas()
    """

    def __init__(self, openapi: OpenAPIv3):
        """Initialize the schema resolver.

        Args:
            openapi: The OpenAPI document to resolve references from.
        """
        self.openapi = openapi
        self._cache: dict[str, tuple[Schema | bool, str | None]] = {}

    def resolve_reference(
        self, reference: Reference | Schema | bool
    ) -> tuple[Schema | bool, str | None]:
        """Resolve a $ref reference to its schema and name.

        If the input is already a Schema (or boolean schema), it is returned
        as-is with its title as the name (if available).  Chained ``$ref``s are
        followed with cycle detection.

        Args:
            reference: A Reference, Schema, or boolean schema to resolve.

        Returns:
            Tuple of (resolved Schema or bool, schema name).

        Raises:
            SchemaReferenceError: If the reference cannot be resolved or forms
                                  a cycle.
        """
        if isinstance(reference, bool):
            return reference, None
        if isinstance(reference, Schema):
            name = (
                reference.title
                if hasattr(reference, 'title') and reference.title
                else None
            )
            return reference, self._sanitize_name(name) if name else None

        ref_str = reference.ref

        if ref_str in self._cache:
            return self._cache[ref_str]

        # Every hop of a ``$ref`` chain is cached, not just the entry, so a
        # later lookup of any ref on it -- or of a chain that joins it -- is
        # not walked again.  Nothing is cached until the chain has resolved,
        # so a cycle raises on every attempt.
        chain: list[tuple[str, str | None]] = []
        tail_name: str | None = None
        current: Reference | Schema | bool = reference
        while isinstance(current, Reference):
            ref = current.ref
            if ref in self._cache:
                current, tail_name = self._cache[ref]
                break
            if any(ref == seen for seen, _ in chain):
                raise SchemaReferenceError(
                    ref, f'Circular $ref cycle detected involving {ref!r}'
                )
            resolved, name = self._resolve_ref_string(ref)
            chain.append((ref, name))
            current = resolved

        # Each ref is named after itself, or the first named ref after it.
        name = tail_name
        for ref, own_name in reversed(chain):
            if own_name is not None:
                name = own_name
            self._cache[ref] = (current, name)
        return self._cache[ref_str]

    def alias_target(self, ref: str) -> Reference | None:
        """The ``$ref`` the schema at ``ref`` consists of, if it is a bare alias.

        ``UserAlias: {$ref: '#/components/schemas/User'}`` gives the reference
        to ``User``; any other schema gives ``None``.
        """
        if not ref.startswith('#/'):
            return None
        target, _ = self._resolve_local_reference(ref)
        return target if isinstance(target, Reference) else None

    def resolve_component(
        self,
        item_or_ref: Any,
        section: str,
    ) -> Any | None:
        """Resolve a ``#/components/<section>/<name>`` reference with cycle guard.

        Follows chained ``Reference`` objects safely.  Logs a warning and
        returns ``None`` when a reference has an unsupported format, is
        missing, or cycles back to a previously visited ref.
        """
        prefix = f'#/components/{section}/'
        seen: set[str] = set()
        current = item_or_ref
        while isinstance(current, Reference):
            ref = current.ref
            if ref in seen:
                logger.warning(
                    'Circular %s reference detected: %s',
                    section,
                    ref,
                )
                return None
            seen.add(ref)
            if not ref.startswith(prefix):
                logger.warning('Unsupported %s reference format: %s', section, ref)
                return None
            name = ref[len(prefix) :]
            components = self.openapi.components
            mapping = getattr(components, section, None) if components else None
            if not mapping or name not in mapping:
                logger.warning(
                    "Referenced %s '%s' not found in components.%s",
                    section,
                    name,
                    section,
                )
                return None
            current = mapping[name]
        return current

    def resolve_parameter(
        self, param_or_ref: OpenAPIParameter | Reference
    ) -> OpenAPIParameter | None:
        """Resolve a parameter or ``#/components/parameters/...`` reference."""
        return cast(
            OpenAPIParameter | None,
            self.resolve_component(param_or_ref, 'parameters'),
        )

    def resolve_response(
        self, response_or_ref: OpenAPIResponse | Reference
    ) -> OpenAPIResponse | None:
        """Resolve a response or ``#/components/responses/...`` reference."""
        return cast(
            OpenAPIResponse | None,
            self.resolve_component(response_or_ref, 'responses'),
        )

    def resolve_request_body(
        self, body_or_ref: OpenAPIRequestBody | Reference
    ) -> OpenAPIRequestBody | None:
        """Resolve a request body or ``#/components/requestBodies/...`` reference."""
        return cast(
            OpenAPIRequestBody | None,
            self.resolve_component(body_or_ref, 'requestBodies'),
        )

    def _resolve_ref_string(
        self, ref: str
    ) -> tuple[Schema | Reference | bool, str | None]:
        """Resolve a $ref string to its schema.

        Args:
            ref: The $ref string (e.g., '#/components/schemas/Pet').

        Returns:
            Tuple of (resolved Schema, schema name).

        Raises:
            SchemaReferenceError: If the reference format is unsupported or
                                  the referenced schema doesn't exist.
        """
        # Handle local references
        if ref.startswith('#/'):
            return self._resolve_local_reference(ref)

        # Handle external references (not yet supported)
        if ref.startswith(('http://', 'https://')):
            raise SchemaReferenceError(
                ref,
                'External URL references are not yet supported. '
                'Consider inlining the referenced schema.',
            )

        # Anything else that isn't a local fragment points at another file
        # ('other.yaml#/...', './other.yaml#/...', '../x.json').
        if not ref.startswith('#'):
            raise SchemaReferenceError(
                ref,
                'File references are not yet supported. '
                'Consider using a tool to bundle your OpenAPI spec.',
            )

        raise SchemaReferenceError(ref, 'Unknown reference format')

    def _resolve_local_reference(
        self, ref: str
    ) -> tuple[Schema | Reference | bool, str | None]:
        """Resolve a local JSON Pointer reference.

        Args:
            ref: The local reference (e.g., '#/components/schemas/Pet').

        Returns:
            Tuple of (resolved Schema, schema name).

        Raises:
            SchemaReferenceError: If the reference path is invalid or
                                  the schema doesn't exist.
        """
        # Parse the JSON Pointer
        if not ref.startswith('#/'):
            raise SchemaReferenceError(ref, 'Local reference must start with #/')

        path_parts = ref[2:].split('/')

        if (
            len(path_parts) >= 3
            and path_parts[0] == 'components'
            and path_parts[1] == 'schemas'
        ):
            schema_name = _unescape_pointer_token(path_parts[2])
            schema, name = self._get_component_schema(schema_name, ref)
            if len(path_parts) == 3:
                return schema, name
            return self._walk_schema_pointer(schema, name, path_parts[3:], ref)

        if path_parts[0] == 'definitions':
            raise SchemaReferenceError(
                ref,
                'OpenAPI 3 documents have no root #/definitions (that is Swagger '
                '2.0); point at #/components/schemas/... instead.',
            )

        # Support components/parameters references
        if (
            len(path_parts) >= 3
            and path_parts[0] == 'components'
            and path_parts[1] == 'parameters'
        ):
            raise SchemaReferenceError(
                ref,
                'Parameter references should be resolved through the parameter resolver',
            )

        # Support components/responses references
        if (
            len(path_parts) >= 3
            and path_parts[0] == 'components'
            and path_parts[1] == 'responses'
        ):
            raise SchemaReferenceError(
                ref,
                'Response references should be resolved through the response resolver',
            )

        raise SchemaReferenceError(
            ref,
            'Unsupported reference path. Only #/components/schemas/... is currently supported.',
        )

    @staticmethod
    def _walk_schema_pointer(
        schema: Schema | Reference | bool,
        name: str | None,
        tokens: list[str],
        ref: str,
    ) -> tuple[Schema | Reference | bool, str | None]:
        """Follow the JSON Pointer ``tokens`` from a component schema.

        Each schema keyword (``definitions``, ``properties``, ``allOf``, ...)
        is followed by the key or index it holds. The result is named after the
        component plus the keys and indices passed through
        (``Order/definitions/lineItem`` -> ``OrderLineItem``), so it can't
        collide with another component's nested schema.
        """
        from otterapi.codegen.utils import capitalize

        def fail(reason: str) -> SchemaReferenceError:
            return SchemaReferenceError(ref, f'Cannot resolve reference: {reason}')

        current: Any = schema
        name_parts = [name or '']
        it = iter(_unescape_pointer_token(token) for token in tokens)
        for keyword in it:
            if not isinstance(current, Schema):
                raise fail(f'{keyword!r} is not inside a schema object')
            field = _schema_keyword_fields(type(current)).get(keyword)
            if field is None:
                raise fail(f'{keyword!r} is not a supported schema keyword')
            current = getattr(current, field)
            if isinstance(current, dict):
                key = next(it, None)
                if key is None or key not in current:
                    raise fail(f'{keyword!r} has no entry {key!r}')
                current = current[key]
                if keyword not in ('definitions', '$defs', 'properties'):
                    name_parts.append(capitalize(keyword))
                name_parts.append(capitalize(key))
            elif isinstance(current, list):
                index = next(it, None)
                if (
                    index is None
                    or not _ARRAY_INDEX.fullmatch(index)
                    or int(index) >= len(current)
                ):
                    raise fail(f'{keyword!r} has no item {index!r}')
                current = current[int(index)]
                name_parts.extend((capitalize(keyword), index))
            elif current is None:
                raise fail(f'the schema has no {keyword!r}')
            else:
                name_parts.append(capitalize(keyword))
        return current, SchemaResolver._sanitize_name(''.join(name_parts))

    def _get_component_schema(
        self, schema_name: str, ref: str
    ) -> tuple[Schema | Reference | bool, str | None]:
        """Get a schema from the components/schemas section.

        Args:
            schema_name: The name of the schema in components/schemas.
            ref: The original reference string (for error messages).

        Returns:
            Tuple of (Schema, sanitized schema name).

        Raises:
            SchemaReferenceError: If the schema doesn't exist.
        """
        if not self.openapi.components:
            raise SchemaReferenceError(
                ref,
                'Document has no components section',
            )

        if not self.openapi.components.schemas:
            raise SchemaReferenceError(
                ref,
                'Document has no schemas in components',
            )

        schemas = self.openapi.components.schemas

        if schema_name not in schemas:
            available = ', '.join(sorted(schemas.keys())[:10])
            if len(schemas) > 10:
                available += f', ... ({len(schemas)} total)'
            raise SchemaReferenceError(
                ref,
                f"Schema '{schema_name}' not found. Available schemas: {available}",
            )

        return schemas[schema_name], self._sanitize_name(schema_name)

    def get_all_schemas(self) -> dict[str, Schema | Reference | bool]:
        """Get all schemas defined in the components/schemas section.

        Returns:
            Dictionary mapping schema names to Schema (or Reference) objects.
            Returns an empty dict if no schemas are defined.
        """
        if not self.openapi.components or not self.openapi.components.schemas:
            return {}
        return dict(self.openapi.components.schemas)

    @staticmethod
    def _sanitize_name(name: str | None) -> str | None:
        """Sanitize a name to be a valid Python identifier.

        Args:
            name: The name to sanitize.

        Returns:
            Sanitized name, or None if input is None.
        """
        if name is None:
            return None

        # Import here to avoid circular imports
        from otterapi.codegen.utils import sanitize_identifier

        return sanitize_identifier(name)
