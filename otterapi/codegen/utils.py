import ast
import keyword
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from upath import UPath

from otterapi.codegen.ast_utils import (
    HTTP_MODULE,
    IMPORT_SECTION_SEPARATOR,
    find_unresolved_names,
    prune_unused_imports,
    sort_import_blocks,
)
from otterapi.exceptions import (
    CodeGenerationError,
    OutputError,
    SchemaReferenceError,
)
from otterapi.openapi.v3_2 import OpenAPI, Reference, Schema

__all__ = ('is_url', 'sanitize_identifier', 'to_snake_case')

# Names that conflict with Pydantic/typing imports used in the generated
# models.py.  Schemas whose sanitized name would collide get a trailing ``_``
# (e.g. a schema named "Field" becomes the class ``Field_``).
# Error classes every generated client defines in ``_client.py`` and
# re-exports from the package (``from my_pkg import NotFoundError``).
EXPORTED_ERROR_NAMES: tuple[str, ...] = (
    'BaseAPIError',
    'ClientError',
    'ServerError',
    'BadRequestError',
    'UnauthorizedError',
    'ForbiddenError',
    'NotFoundError',
    'ConflictError',
    'UnprocessableEntityError',
    'RateLimitError',
    'InternalServerError',
    'BadGatewayError',
    'ServiceUnavailableError',
    'GatewayTimeoutError',
)

_RESERVED_GENERATED_CLASS_NAMES: frozenset[str] = frozenset(
    {
        # Names imported into models.py.
        'Field',
        'BaseModel',
        'Annotated',
        'Any',
        'Union',
        'Optional',
        'Literal',
        'Enum',
        'StrEnum',
        # Classes the generated package defines and imports next to the models:
        # a schema of the same name would shadow them -- ``client or Client()``
        # in endpoints.py would build the model, ``from pkg import Client``
        # would return it, and ``except pkg.NotFoundError`` would raise.
        'Client',
        'AsyncClient',
        'Query',
        'AsyncQuery',
        *EXPORTED_ERROR_NAMES,
    }
)


def capitalize(input_string):
    if not input_string:
        return ''
    return input_string[0].upper() + input_string[1:]


def is_url(text):
    try:
        result = urlparse(text)
        return all([result.scheme, result.netloc])
    except ValueError:
        return False


def remove_accents(input_str):
    nfkd_form = unicodedata.normalize('NFKD', input_str)
    return ''.join(c for c in nfkd_form if not unicodedata.combining(c))


def sanitize_name_python_keywords(name: str) -> str:
    if keyword.iskeyword(name):
        return f'{name}_'
    return name


def _snake_case_core(name: str) -> str:
    """Convert ``name`` to ASCII ``lower_snake_case`` without keyword escaping."""
    if not name:
        return ''
    ascii_name = remove_accents(name)
    # Split camelCase / PascalCase boundaries and acronyms (HTTPResponse -> HTTP_Response)
    result = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', ascii_name)
    result = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', result)
    result = result.lower()
    result = re.sub(r'[^a-z0-9]+', '_', result)
    return re.sub(r'_+', '_', result).strip('_')


def sanitize_parameter_field_name(name: str) -> str:
    """Sanitize parameter or field names to be valid Python identifiers.

    - Strip accents and replace spaces/hyphens with underscores
    - Remove non-ASCII/invalid identifier characters
    - Ensure it doesn't start with a digit (prefix ``field_``)
    - Escape Python keywords after normalization
    """
    if not name:
        raise ValueError('Name cannot be empty')

    sanitized = re.sub(r'[-\s]+', '_', remove_accents(name))
    # re.ASCII keeps \W equivalent to [^A-Za-z0-9_] (no Unicode letters)
    sanitized = re.sub(r'\W', '', sanitized, flags=re.ASCII)

    if not sanitized:
        return 'field'
    if sanitized[0].isdigit():
        sanitized = 'field_' + sanitized
    return sanitize_name_python_keywords(sanitized)


def to_snake_case(name: str) -> str:
    """Convert a camelCase or PascalCase string to a keyword-safe snake_case identifier.

    Args:
        name: The string to convert (e.g., 'getUserById', 'HTTPResponse').

    Returns:
        The snake_case version (e.g., 'get_user_by_id', 'http_response').
    """
    if not name:
        return name
    return sanitize_name_python_keywords(_snake_case_core(name))


def to_attribute_name(name: str) -> str:
    """Convert ``name`` into a snake_case Python attribute name.

    Like :func:`to_snake_case` (which already escapes keywords: ``import`` ->
    ``import_``), but also guarantees a valid identifier when the name starts
    with a digit: ``2fa`` -> ``n2fa``. Returns ``''`` when nothing usable
    remains, so callers can drop the name. Idempotent.
    """
    result = to_snake_case(name)
    if result and result[0].isdigit():
        result = 'n' + result
    return result


def to_module_name(name: str, *, default: str = 'module') -> str:
    """Convert ``name`` into a valid lowercase Python module identifier."""
    sanitized = to_snake_case(name)
    if not sanitized:
        return default
    if sanitized[0].isdigit():
        sanitized = '_' + sanitized
    return sanitized


def to_env_var_name(name: str, *, default: str = '') -> str:
    """Convert ``name`` into an ``UPPER_SNAKE_CASE`` environment-variable stem."""
    cleaned = _snake_case_core(name).upper()
    return cleaned or default


def sanitize_identifier(name: str, *, escape_keywords: bool = True) -> str:
    """Convert a string into a valid Python identifier.

    - Replace spaces and hyphens with underscores
    - Remove other invalid characters
    - Ensure it doesn't start with a digit
    - Convert to PascalCase for class names
    - Escape Python keywords and reserved generated class names

    Pass ``escape_keywords=False`` when the result is only a fragment of the
    final name (a prefix, or an upper-cased enum member): escaping there would
    leak a trailing ``_`` into names that can never be keywords.
    """
    if not name:
        return 'UnnamedType'

    # Replace spaces and hyphens with underscores, then split
    parts = re.sub(r'[^A-Za-z0-9]+', '_', remove_accents(name)).split('_')

    # Capitalize each part and join (PascalCase)
    if len(parts) == 1:
        sanitized = parts[0]
    else:
        sanitized = ''.join(capitalize(part) for part in parts if part)

    # Remove any remaining invalid characters (re.ASCII keeps \W == [^A-Za-z0-9_])
    sanitized = re.sub(r'\W', '', sanitized, flags=re.ASCII)

    # Ensure it doesn't start with a digit
    if sanitized and sanitized[0].isdigit():
        sanitized = '_' + sanitized

    # If empty after sanitization, return a default
    if not sanitized:
        return 'UnnamedType'

    if escape_keywords:
        sanitized = sanitize_name_python_keywords(sanitized)

    # Avoid clashing with Pydantic/typing names imported into the generated file
    if sanitized in _RESERVED_GENERATED_CLASS_NAMES:
        sanitized += '_'

    return sanitized


def validate_python_syntax(content: str) -> None:
    """Validate that the content is valid Python code.

    Args:
        content: Python source code as a string.

    Raises:
        SyntaxError: If the code is not valid Python.
    """
    compile(content, '<generated>', 'exec')


def validate_name_resolution(body: list[ast.stmt], filename: str) -> None:
    """Fail if *body* references names it never binds.

    Args:
        body: The module body about to be written.
        filename: Name of the file being generated, for the error message.

    Raises:
        CodeGenerationError: If any referenced name is unresolvable.
    """
    unresolved = find_unresolved_names(body)
    if unresolved:
        names = ', '.join(sorted(unresolved))
        raise CodeGenerationError(
            f'{filename} references undefined names: {names}. '
            'This means a codegen builder emitted a reference without '
            'registering the matching import.',
            context=filename,
        )


def _apply_import_separators(source: str) -> str:
    """Turn the section markers left by ``sort_import_blocks`` into blank lines."""
    marker = ast.unparse(ast.Expr(value=ast.Constant(value=IMPORT_SECTION_SEPARATOR)))
    return '\n'.join(
        '' if line.strip() == marker else line for line in source.splitlines()
    ) + ('\n' if source.endswith('\n') else '')


def _add_blank_lines(source: str) -> str:
    """Add blank lines after certain blocks for better readability.

    Adds a blank line after TYPE_CHECKING blocks before __all__.

    Args:
        source: The source code to process.

    Returns:
        Source code with blank lines added where needed.
    """
    import re

    # Add blank line after TYPE_CHECKING block before __all__
    source = re.sub(
        r'(if TYPE_CHECKING:\n(?: {4}[^\n]+\n)+)(__all__)',
        r'\1\n\2',
        source,
    )

    return source


def format_source(source: str) -> str:
    """Format Python source code using ruff or black if available.

    Args:
        source: The source code to format.

    Returns:
        Formatted source code, or original if formatters unavailable.
    """
    # Try ruff first
    try:
        import subprocess

        result = subprocess.run(
            ['ruff', 'format', '-'],
            input=source,
            capture_output=True,
            text=True,
            # ruff reads and writes UTF-8; the locale default (cp1252 on
            # Windows) made it reject any non-ASCII source, silently
            # skipping formatting.
            encoding='utf-8',
        )
        if result.returncode == 0:
            return _add_blank_lines(result.stdout)
    except (FileNotFoundError, subprocess.SubprocessError):
        pass

    # Try black
    try:
        import black

        return _add_blank_lines(black.format_str(source, mode=black.Mode()))
    except ImportError:
        pass
    except Exception:
        pass

    # Return original if no formatter available
    return _add_blank_lines(source)


_HTTP_MODULE_WORD = re.compile(rf'\b{re.escape(HTTP_MODULE)}\b')


def _retarget_module_name(name: str, module: str) -> str:
    if name == HTTP_MODULE or name.startswith(f'{HTTP_MODULE}.'):
        return module + name[len(HTTP_MODULE) :]
    return name


def retarget_http_module(body: list[ast.stmt], module: str) -> None:
    """Point generated code at *module* instead of :data:`HTTP_MODULE`.

    httpx2 is a renamed fork of httpx with the same public API, so switching
    between them only touches import statements -- plus the docstrings that
    name the library, so the generated documentation stays accurate.
    """
    if module == HTTP_MODULE:
        return
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            node.module = _retarget_module_name(node.module, module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                alias.name = _retarget_module_name(alias.name, module)
        elif isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            docstring = node.body[0] if node.body else None
            if (
                isinstance(docstring, ast.Expr)
                and isinstance(docstring.value, ast.Constant)
                and isinstance(docstring.value.value, str)
            ):
                docstring.value.value = _HTTP_MODULE_WORD.sub(
                    module, docstring.value.value
                )


def write_mod(
    body: list[ast.stmt],
    path: UPath | Path | str,
    format_code: bool = True,
    validate_code: bool = True,
    prune_imports: bool = True,
    http_module: str = HTTP_MODULE,
) -> None:
    """Write a list of AST statements to a Python file.

    This method:
    1. Optionally drops imports the module body never references, then orders
       every import run the way isort would
    2. Creates an AST Module from the statements
    3. Fixes missing locations in the AST
    4. Unparses the AST to Python source code
    5. Optionally validates the code by compiling it and resolving its names
    6. Optionally formats the code with ruff/black
    7. Writes the code to the specified file

    Import collection during codegen is deliberately optimistic (see
    ``prune_unused_imports``), so the pruning step in 1. is what makes the
    emitted import block exact.  It is part of generation, not formatting:
    the output is identical whether or not ruff/black are installed.

    Pruning only ever removes, so step 5. covers the opposite failure -- a
    builder that forgot to register an import, which would otherwise surface
    as a ``NameError`` in the user's client.

    Args:
        body: List of AST statement nodes to write.
        path: Path where the file should be written.
        format_code: Whether to format the code with ruff/black. Defaults to True.
        validate_code: Whether to validate the generated code. Defaults to True.
        prune_imports: Whether to drop unreferenced imports. Defaults to True.
        http_module: HTTP library the generated code imports (``httpx2`` or
            ``httpx``). Defaults to :data:`HTTP_MODULE`.

    Raises:
        SyntaxError: If the generated code is not valid Python (when validate_code=True).
        CodeGenerationError: If the generated code references names it never
            binds (when validate_code=True).
        OutputError: If the file cannot be written (the ``OSError`` is its
            ``__cause__``).
    """
    # Convert path to string for consistency
    path = UPath(path)

    if prune_imports:
        body = prune_unused_imports(body)

    retarget_http_module(body, http_module)

    # Ordering is part of generation, not formatting: the generated package is
    # linted by the user's ruff, not this repo's, and an import block in
    # discovery order is an I001 finding in their tree.
    body = sort_import_blocks(body)

    if validate_code:
        validate_name_resolution(body, path.name)

    # Create and prepare the AST module
    mod = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(mod)

    # Convert AST to Python source code
    file_content = _apply_import_separators(ast.unparse(mod))

    # Validate the generated code by compiling it
    if validate_code:
        validate_python_syntax(file_content)

    # Format code if requested
    if format_code:
        file_content = format_source(file_content)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(path), 'w', encoding='utf-8') as f:
            f.write(file_content)
    except OSError as e:
        raise OutputError(str(path), cause=e) from e


@dataclass(frozen=True)
class ModuleWriter:
    """Configured module writer that binds format, validation, and HTTP-library options."""

    format_code: bool = True
    validate_code: bool = True
    prune_imports: bool = True
    http_module: str = HTTP_MODULE

    def write(
        self,
        body: list[ast.stmt],
        path: UPath | Path | str,
        *,
        prune_imports: bool | None = None,
    ) -> None:
        """Write an AST module body to ``path`` using the bound options."""
        write_mod(
            body,
            path,
            format_code=self.format_code,
            validate_code=self.validate_code,
            prune_imports=(
                self.prune_imports if prune_imports is None else prune_imports
            ),
            http_module=self.http_module,
        )


@dataclass
class OpenAPIProcessor:
    openapi: OpenAPI | None = None

    def _schema_resolver(self) -> Any:
        from otterapi.codegen.schema import SchemaResolver

        if self.openapi is None:
            raise SchemaReferenceError('#', 'OpenAPI document is not loaded')
        cached = getattr(self, '_cached_resolver', None)
        if cached is not None and cached.openapi is self.openapi:
            return cached
        resolver = SchemaResolver(self.openapi)
        self._cached_resolver = resolver
        return resolver

    def _resolve_reference(
        self, reference: Reference | Schema | bool
    ) -> tuple[Schema | bool, str | None]:
        if isinstance(reference, bool):
            return reference, None
        if isinstance(reference, Schema):
            name = (
                reference.title
                if hasattr(reference, 'title') and reference.title
                else None
            )
            return reference, sanitize_identifier(name) if name else None
        return self._schema_resolver().resolve_reference(reference)
