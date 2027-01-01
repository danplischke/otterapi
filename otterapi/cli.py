"""Command-line interface for OtterAPI.

This module provides the CLI commands for generating Python client code
from OpenAPI specifications.
"""

import json
import logging
import re
import traceback
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.syntax import Syntax
from rich.table import Table

from otterapi.codegen.codegen import Codegen
from otterapi.codegen.schema import SchemaLoader
from otterapi.config import (
    CodegenConfig,
    DocumentConfig,
    create_default_config,
    get_config,
)
from otterapi.exceptions import OtterAPIError, SchemaLoadError, SchemaValidationError

console = Console()
error_console = Console(stderr=True)


def _commented_optional_sections() -> str:
    """Return a YAML block of commented-out optional config sections.

    Appended to ``otter.yml`` by ``otter init`` so users discover the
    pagination / dataframe / export / module_split / response_unwrap
    knobs by editing rather than by hunting through the README.
    """
    return """
# ----------------------------------------------------------------------
# Optional sections -- uncomment to enable. See the README for details:
#   https://github.com/danplischke/otterapi
# ----------------------------------------------------------------------

# documents:
#   - source: ...
#     output: ...
#
#     # Oldest Python the generated code must run on. From "3.12" on, the
#     # runtime helpers use PEP 695 type parameters instead of TypeVars.
#     target_python: "3.11"
#
#     # Pagination: emit *_iter() helpers that stream paginated endpoints.
#     # auto_detect=true picks up offset/limit, cursor/limit, page/per_page
#     # parameters automatically.
#     pagination:
#       enabled: true
#       auto_detect: true
#       default_page_size: 100
#
#     # File export: emit *_export() helpers that stream rows to CSV /
#     # TSV / JSONL / Parquet. Parquet support requires `pip install
#     # otterapi[parquet]`.
#     export:
#       enabled: true
#       formats: [csv, jsonl]   # csv | tsv | jsonl | parquet
#       batch_size: 1000
#
#     # DataFrame conversion: emit *_df() (pandas) / *_pl() (polars)
#     # helpers for list-returning endpoints.
#     dataframe:
#       enabled: true
#       pandas: true
#       polars: false
#
#     # Module splitting: shard a giant API into per-tag / per-path
#     # subpackages. Strategies: none | path | tag | hybrid | custom.
#     module_split:
#       enabled: false
#       strategy: hybrid
#
#     # Response unwrapping: when responses use an envelope wrapper
#     # ({"data": [...], "meta": {...}}), generated endpoints can return
#     # just the inner data.
#     response_unwrap:
#       enabled: false
#       data_path: data
"""


def _print_version() -> None:
    """Print the installed OtterAPI version."""
    from otterapi import __version__

    if __version__ == 'unknown':
        console.print('otterapi version: [dim]unknown (development)[/dim]')
    else:
        console.print(f'otterapi version: [bold]{__version__}[/bold]')


def _version_callback(value: bool) -> None:
    """Print version and exit if --version flag is passed."""
    if value:
        _print_version()
        raise typer.Exit()


app = typer.Typer(
    name='otterapi',
    help='Generate Python client code from OpenAPI specifications',
    no_args_is_help=True,
)


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            '--version',
            '-V',
            help='Show version and exit',
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Generate Python client code from OpenAPI specifications."""
    pass


def setup_logging(verbose: bool = False, debug: bool = False) -> None:
    """Configure logging based on verbosity settings."""
    if debug:
        level = logging.DEBUG
    elif verbose:
        level = logging.INFO
    else:
        level = logging.WARNING

    logging.basicConfig(
        level=level,
        format='%(message)s',
        datefmt='[%X]',
        handlers=[RichHandler(console=error_console, rich_tracebacks=True)],
    )


def _document_path(directory: Path, value: str) -> str:
    """Anchor local paths without passing URLs or storage URIs through Path."""
    if '://' in value or Path(value).is_absolute():
        return value
    return str(directory / value)


def _resolve_codegen_config(
    config: str | None,
    source: str | None,
    output: str | None,
    base_url: str | None = None,
) -> CodegenConfig:
    """Build a CodegenConfig from --source/--output or a config file.

    ``--base-url`` applies either way: with a config file it overrides the
    base URL of every document, which is what bakes an absolute base into a
    spec whose servers are relative without editing the file.
    """
    if source and output:
        return CodegenConfig(
            documents=[DocumentConfig(source=source, output=output, base_url=base_url)]
        )

    if source or output:
        error_console.print(
            '[red]Error:[/red] Both --source and --output must be provided together'
        )
        raise typer.Exit(1)

    try:
        resolved = get_config(config)
    except FileNotFoundError as e:
        error_console.print(f'[red]Error:[/red] {escape(str(e))}')
        error_console.print(
            '\n[dim]Hint: Run [bold]otter init[/bold] to create a configuration file,[/dim]'
        )
        error_console.print(
            '[dim]or use [bold]--source[/bold] and [bold]--output[/bold] options.[/dim]'
        )
        raise typer.Exit(1)

    if not config and not base_url:
        return resolved

    directory = Path(config).absolute().parent if config else None
    documents = []
    for document in resolved.documents:
        updates = {}
        if directory is not None:
            updates['source'] = _document_path(directory, document.source)
            updates['output'] = _document_path(directory, document.output)
        if base_url:
            updates['base_url'] = base_url
        documents.append(document.model_copy(update=updates))
    return resolved.model_copy(update={'documents': documents})


def _generate_document(
    document_config: DocumentConfig,
    *,
    format_output: bool = True,
    validate_output: bool = True,
    generate_endpoints: bool = True,
    create_py_typed: bool = True,
    lenient: bool = False,
) -> None:
    """Run code generation for a single document, with a progress spinner."""
    with Progress(
        SpinnerColumn(),
        TextColumn('[progress.description]{task.description}'),
        console=console,
    ) as progress:
        task = progress.add_task(
            f'Generating code for {document_config.source}...',
            total=None,
        )

        codegen = Codegen(
            document_config,
            format_output=format_output,
            validate_output=validate_output,
            generate_endpoints=generate_endpoints,
            create_py_typed=create_py_typed,
            lenient=lenient,
        )
        generated_files = codegen.generate()
        progress.update(
            task,
            description=f'Code generation completed for {escape(document_config.source)}!',
        )

        console.print('[dim]Generated files:[/dim]')
        for file_path in generated_files:
            console.print(f'  - {escape(str(file_path))}')


@app.command()
def generate(
    config: Annotated[
        str | None,
        typer.Option(
            '--config', '-c', help='Path to configuration file (YAML, JSON, or TOML)'
        ),
    ] = None,
    source: Annotated[
        str | None,
        typer.Option(
            '--source', '-s', help='Direct path or URL to OpenAPI specification'
        ),
    ] = None,
    output: Annotated[
        str | None,
        typer.Option('--output', '-o', help='Output directory for generated code'),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option(
            '--base-url',
            '-b',
            help=(
                'Override the base URL from the spec. Use it when a '
                'file-loaded spec only declares relative server URLs'
            ),
        ),
    ] = None,
    verbose: Annotated[
        bool, typer.Option('--verbose', '-v', help='Enable verbose output')
    ] = False,
    debug: Annotated[bool, typer.Option('--debug', help='Enable debug output')] = False,
    lenient: Annotated[
        bool,
        typer.Option(
            '--lenient',
            help=(
                'Drop unrecognized, structurally-invalid fields from the spec '
                'instead of failing validation (with a warning)'
            ),
        ),
    ] = False,
) -> None:
    """Generate Python client code from OpenAPI specifications.

    You can either use a configuration file or specify the source and output
    directly via command-line options.

    Examples:
        otter generate
        otter generate --config my-config.yaml
        otter generate -c config.json
        otter generate --source https://api.example.com/openapi.json --output ./client
        otter generate -s ./api.yaml -o ./generated
        otter generate -s ./api.yaml -o ./generated --lenient
        otter generate -s ./api.yaml -o ./gen -b https://api.example.com
    """
    setup_logging(verbose, debug)

    try:
        codegen_config = _resolve_codegen_config(config, source, output, base_url)

        for document_config in codegen_config.documents:
            _generate_document(
                document_config,
                format_output=codegen_config.format_output,
                validate_output=codegen_config.validate_output,
                generate_endpoints=codegen_config.generate_endpoints,
                create_py_typed=codegen_config.create_py_typed,
                lenient=lenient or codegen_config.lenient,
            )

        console.print('\n[green]✓[/green] Code generation completed!')

    except typer.Exit:
        # Raised after a message was already printed (e.g. --source without
        # --output); the generic handler below would print "Error: 1".
        raise
    except OtterAPIError as e:
        error_console.print(f'[red]Error:[/red] {escape(e.message)}')
        if debug:
            traceback.print_exc()
        raise typer.Exit(1)
    except Exception as e:
        error_console.print(f'[red]Error:[/red] {escape(str(e))}')
        if debug:
            traceback.print_exc()
        raise typer.Exit(1)


_TOML_BARE_KEY = re.compile(r'[A-Za-z0-9_-]+')


def _toml_key(key: Any) -> str:
    """Render a TOML key, quoting it unless it is a valid bare key."""
    key = str(key)
    return key if _TOML_BARE_KEY.fullmatch(key) else _toml_string(key)


def _toml_string(value: str) -> str:
    """Render ``value`` as a TOML basic string.

    JSON string escapes are not a subset of TOML's: ASCII-only JSON spells a
    non-BMP character as a surrogate pair, which TOML rejects.  With
    ``ensure_ascii=False`` JSON escapes only quotes, backslashes and
    U+0000-U+001F, all in forms TOML accepts, but leaves DEL raw, which TOML
    forbids in a basic string, so DEL is escaped by hand.
    """
    return json.dumps(value, ensure_ascii=False).replace('\x7f', '\\u007f')


def _without_none(value: list[Any] | tuple[Any, ...]) -> list[Any]:
    """Drop ``None`` items: TOML has no null, as for ``None`` table values."""
    return [item for item in value if item is not None]


def _format_toml_value(value: Any) -> str:
    """Format a value as an inline TOML literal (arrays and inline tables too)."""
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        items = ', '.join(
            f'{_toml_key(k)} = {_format_toml_value(v)}'
            for k, v in value.items()
            if v is not None
        )
        return f'{{ {items} }}' if items else '{}'
    if isinstance(value, (list, tuple)):
        return (
            '[' + ', '.join(_format_toml_value(v) for v in _without_none(value)) + ']'
        )
    return _toml_string(str(value))


def _is_table_array(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, dict) for item in value)
    )


def _render_toml_table(header: str, data: dict[str, Any], lines: list[str]) -> None:
    """Append ``data`` as the TOML table ``header`` (and its sub-tables)."""
    # TOML has no null; an unset value is simply left out.
    data = {
        k: _without_none(v) if isinstance(v, (list, tuple)) else v
        for k, v in data.items()
        if v is not None
    }
    # Plain key/values must precede any sub-table header, or they would be
    # parsed as members of that sub-table.
    for key, value in data.items():
        if not (isinstance(value, dict) and value) and not _is_table_array(value):
            lines.append(f'{_toml_key(key)} = {_format_toml_value(value)}')
    for key, value in data.items():
        child = f'{header}.{_toml_key(key)}'
        if isinstance(value, dict) and value:
            lines.extend(('', f'[{child}]'))
            _render_toml_table(child, value, lines)
        elif _is_table_array(value):
            for item in value:
                lines.extend(('', f'[[{child}]]'))
                _render_toml_table(child, item, lines)


def _render_toml_config(config_data: dict[str, Any]) -> str:
    """Render a config dict as a ``[tool.otterapi]`` TOML document."""
    lines = ['[tool.otterapi]']
    _render_toml_table('tool.otterapi', config_data, lines)
    return '\n'.join(lines) + '\n'


@app.command()
def init(
    path: Annotated[
        str, typer.Argument(help='Path for the configuration file')
    ] = 'otter.yml',
    force: Annotated[
        bool, typer.Option('--force', '-f', help='Overwrite existing file')
    ] = False,
) -> None:
    """Create a new configuration file interactively.

    This command guides you through creating an OtterAPI configuration file
    with all the necessary settings.

    Examples:
        otter init
        otter init otter.yaml
        otter init config.json --force
        otter init otter.toml
    """
    config_path = Path(path)

    # Check if file exists
    if config_path.exists() and not force:
        error_console.print(
            f'[red]Error:[/red] File {config_path} already exists. Use --force to overwrite.'
        )
        raise typer.Exit(1)

    console.print(Panel('[bold]OtterAPI Configuration Setup[/bold]'))

    defaults = create_default_config()
    default_doc = defaults['documents'][0]

    # Get source
    source = typer.prompt(
        '\nOpenAPI specification source (URL or file path)',
        default=default_doc['source'],
    )

    # Get output directory
    output = typer.prompt(
        'Output directory for generated code', default=default_doc['output']
    )

    # Get models file name
    models_file = typer.prompt('Models file name', default=default_doc['models_file'])

    # Get endpoints file name
    endpoints_file = typer.prompt(
        'Endpoints file name', default=default_doc['endpoints_file']
    )

    # Build config
    config_data: dict[str, Any] = {
        'documents': [
            {
                'source': source,
                'output': output,
                'models_file': models_file,
                'endpoints_file': endpoints_file,
            }
        ]
    }

    # Ask if they want to add more documents
    while typer.confirm('\nAdd another document?', default=False):
        source = typer.prompt('OpenAPI specification source')
        output = typer.prompt('Output directory')
        config_data['documents'].append({'source': source, 'output': output})

    # Write config file
    config_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = config_path.suffix.lower()

    if suffix == '.json':
        content = json.dumps(config_data, indent=2)
        lexer = 'json'
    elif suffix == '.toml':
        content = _render_toml_config(config_data)
        lexer = 'toml'
    else:
        content = yaml.dump(config_data, default_flow_style=False, sort_keys=False)
        # Append commented-out scaffolds for the optional sections so users can
        # discover them by editing instead of cross-referencing the README.
        content += _commented_optional_sections()
        lexer = 'yaml'

    config_path.write_text(content, encoding='utf-8')

    console.print(
        f'\n[green]✓[/green] Configuration saved to {escape(str(config_path))}'
    )
    console.print('\n[dim]Preview:[/dim]')
    syntax = Syntax(content, lexer)
    console.print(syntax)

    console.print(
        f'\n[dim]Run [bold]otter generate -c {path}[/bold] to generate code.[/dim]'
    )


_WARNABLE_METHODS = ('get', 'post', 'put', 'patch', 'delete')


def _count_operations(paths) -> int:
    """Count HTTP operations defined across all paths in a schema."""
    operations = 0
    for path_item in paths.root.values():
        operations += sum(1 for _ in path_item.operations())
    return operations


def _summarize_schema(schema) -> dict[str, Any]:
    """Collect descriptive info (title, counts, ...) about a loaded schema."""
    info: dict[str, Any] = {}

    if schema.info:
        info['title'] = schema.info.title
        info['version'] = schema.info.version
        if schema.info.description:
            info['description'] = (
                schema.info.description[:200] + '...'
                if len(schema.info.description or '') > 200
                else schema.info.description
            )

    if schema.paths:
        info['paths'] = len(schema.paths.root)
        info['operations'] = _count_operations(schema.paths)

    if schema.components:
        if schema.components.schemas:
            info['schemas'] = len(schema.components.schemas)
        if schema.components.securitySchemes:
            info['security_schemes'] = len(schema.components.securitySchemes)

    return info


def _find_missing_operation_ids(paths) -> list[str]:
    """Return warnings for operations that are missing an operationId."""
    warnings: list[str] = []
    for path, path_item in paths.root.items():
        for method, operation in path_item.operations():
            if method in _WARNABLE_METHODS and not operation.operationId:
                warnings.append(f'{method.upper()} {path}: Missing operationId')
    return warnings


def _load_schema_for_validation(source: str, progress, task):
    """Load and validate a schema, exiting the CLI with a message on failure."""
    try:
        loader = SchemaLoader()
        schema = loader.load(source)
        progress.update(task, description='Validating schema...')
        return schema
    except SchemaLoadError as e:
        progress.stop()
        error_console.print(f'[red]✗ Failed to load schema:[/red] {escape(e.message)}')
        raise typer.Exit(1)
    except SchemaValidationError as e:
        progress.stop()
        error_console.print(
            f'[red]✗ Schema validation failed:[/red] {escape(e.message)}'
        )
        raise typer.Exit(1)
    except Exception as e:
        progress.stop()
        error_console.print(f'[red]✗ Error:[/red] {escape(str(e))}')
        raise typer.Exit(1)


def _print_validation_report(
    source: str, info: dict[str, Any], warnings: list[str], verbose: bool
) -> None:
    """Print the schema summary table and any operationId warnings."""
    console.print(f'\n[green]✓[/green] Schema is valid: {escape(source)}\n')

    if verbose or info:
        table = Table(title='Schema Information')
        table.add_column('Property', style='cyan')
        table.add_column('Value')

        for key, value in info.items():
            table.add_row(key.replace('_', ' ').title(), str(value))

        console.print(table)

    if warnings:
        console.print(f'\n[yellow]⚠ {len(warnings)} warning(s):[/yellow]')
        for warning in warnings[:10]:  # Show first 10
            console.print(f'  - {escape(warning)}')
        if len(warnings) > 10:
            console.print(f'  ... and {len(warnings) - 10} more')


@app.command()
def validate(
    source: Annotated[str, typer.Argument(help='Path or URL to OpenAPI specification')],
    verbose: Annotated[
        bool, typer.Option('--verbose', '-v', help='Show detailed schema information')
    ] = False,
) -> None:
    """Validate an OpenAPI specification.

    This command loads and validates an OpenAPI specification without
    generating any code, reporting any errors or warnings found.

    Examples:
        otter validate ./api.yaml
        otter validate https://api.example.com/openapi.json
        otter validate ./api.yaml --verbose
    """
    with Progress(
        SpinnerColumn(),
        TextColumn('[progress.description]{task.description}'),
        console=console,
    ) as progress:
        task = progress.add_task(f'Loading {escape(source)}...', total=None)

        schema = _load_schema_for_validation(source, progress, task)

        info = _summarize_schema(schema)
        warnings = _find_missing_operation_ids(schema.paths) if schema.paths else []

        progress.update(task, description='Validation complete!')

    _print_validation_report(source, info, warnings, verbose)


@app.command()
def version() -> None:
    """Show the version of OtterAPI."""
    _print_version()


if __name__ == '__main__':
    app()
