"""Configuration file loading, environment expansion, and validation errors."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from otterapi.exceptions import ConfigurationError

if TYPE_CHECKING:
    from otterapi.config import CodegenConfig

DEFAULT_FILENAMES = ['otter.yaml', 'otter.yml', 'otter.json']

# Default generated file names, also used as field descriptions/defaults below
DEFAULT_MODELS_FILENAME = 'models.py'
DEFAULT_ENDPOINTS_FILENAME = 'endpoints.py'


def _expand_env_vars(value: str) -> str:
    """Expand environment variables in a string.

    Supports both ${VAR} and ${VAR:-default} syntax.

    Args:
        value: String potentially containing environment variables.

    Returns:
        String with environment variables expanded.
    """
    # Pattern matches ${VAR} or ${VAR:-default}
    pattern = r'\$\{([^}:]+)(?::-([^}]*))?\}'

    def replacer(match: re.Match) -> str:
        var_name = match.group(1)
        default = match.group(2)
        return os.environ.get(var_name, default if default is not None else '')

    return re.sub(pattern, replacer, value)


def _expand_env_vars_recursive(obj: Any) -> Any:
    """Recursively expand environment variables in a data structure.

    Args:
        obj: Data structure (dict, list, or scalar).

    Returns:
        Data structure with all string values having env vars expanded.
    """
    if isinstance(obj, dict):
        return {k: _expand_env_vars_recursive(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_expand_env_vars_recursive(item) for item in obj]
    elif isinstance(obj, str):
        return _expand_env_vars(obj)
    else:
        return obj


def _syntax_error(label: str, path: Path, exc: Exception) -> ConfigurationError:
    """A parse failure of the config file at ``path``, as a ConfigurationError."""
    return ConfigurationError(f'Invalid {label} syntax: {exc}', config_path=str(path))


def load_yaml(path: str | Path) -> dict:
    """Load configuration from a YAML file.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ConfigurationError: If the file is not valid YAML (the
            ``yaml.YAMLError`` is its ``__cause__``).
    """
    import yaml

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Configuration file not found: {path}')

    content = path.read_text(encoding='utf-8')
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError as e:
        raise _syntax_error('YAML', path, e) from e

    # Expand environment variables
    return _expand_env_vars_recursive(data)


def load_json(path: str | Path) -> dict:
    """Load configuration from a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ConfigurationError: If the file is not valid JSON (the
            ``json.JSONDecodeError`` is its ``__cause__``).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Configuration file not found: {path}')

    content = path.read_text(encoding='utf-8')
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise _syntax_error('JSON', path, e) from e

    # Expand environment variables
    return _expand_env_vars_recursive(data)


def load_toml(path: str | Path) -> dict:
    """Load configuration from a TOML file (pyproject.toml).

    Args:
        path: Path to the TOML file.

    Returns:
        Parsed configuration dictionary for the otterapi tool section.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ConfigurationError: If the file is not valid TOML (the
            ``tomllib.TOMLDecodeError`` is its ``__cause__``).
        MissingConfigSectionError: If the file has no ``[tool.otterapi]``
            section (also a ``KeyError``).
    """
    import tomllib

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Configuration file not found: {path}')

    content = path.read_text(encoding='utf-8')
    try:
        data = tomllib.loads(content)
    except tomllib.TOMLDecodeError as e:
        raise _syntax_error('TOML', path, e) from e

    # Extract tool.otterapi section
    tools = data.get('tool', {})
    if 'otterapi' not in tools:
        raise MissingConfigSectionError(
            'No [tool.otterapi] section found', config_path=str(path)
        )

    # Expand environment variables
    return _expand_env_vars_recursive(tools['otterapi'])


def load_config_file(path: str | Path) -> dict:
    """Load configuration from a file, auto-detecting the format.

    Args:
        path: Path to the configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ConfigurationError: If the file is not valid YAML, JSON or TOML.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f'Configuration file not found: {path}')

    suffix = path.suffix.lower()

    if suffix in ('.yaml', '.yml'):
        return load_yaml(path)
    elif suffix == '.json':
        return load_json(path)
    elif suffix == '.toml':
        return load_toml(path)
    else:
        # Try to auto-detect based on content
        content = path.read_text(encoding='utf-8').strip()
        if content.startswith('{'):
            return load_json(path)
        elif content.startswith('['):
            return load_toml(path)
        else:
            return load_yaml(path)


class ConfigValidationError(ConfigurationError, ValueError):
    """Raised when a config file loads but is semantically invalid.

    Wraps :class:`pydantic.ValidationError` with a friendlier multi-line
    message that includes the source file path and, when known, the
    field path so users do not have to dig through Pydantic's raw
    ``ValidationError.errors()`` output to find the typo.
    """

    def __init__(self, message: str, *, source: str | Path | None, errors: list):
        self.source = source
        self.errors = errors
        ConfigurationError.__init__(self, message)
        # Set after __init__: the message already names the file, and passing
        # config_path to ConfigurationError would append it a second time.
        self.config_path = str(source) if source is not None else None


class MissingConfigSectionError(ConfigurationError, KeyError):
    """Raised when a TOML config file has no ``[tool.otterapi]`` section.

    Also a :class:`KeyError`, which :func:`load_toml` raised before.
    """

    def __str__(self) -> str:
        # KeyError.__str__ would repr() the message, wrapping it in quotes.
        return self.message


def _format_pydantic_error(
    source: str | Path | None,
    exc: Exception,
    env_vars: Mapping[str, str] | None = None,
) -> ConfigValidationError:
    """Convert a ``pydantic.ValidationError`` into a friendlier message.

    ``env_vars`` maps dotted field locations to the ``OTTER_*`` variable they
    were read from, so a bad environment value is not blamed on the file.
    """
    from pydantic import ValidationError

    if not isinstance(exc, ValidationError):
        # Re-raise non-ValidationError exceptions unchanged.
        raise exc

    env_vars = env_vars or {}
    errors = exc.errors()
    lines: list[str] = []
    where = f' in {source}' if source else ''
    lines.append(
        f'Invalid OtterAPI configuration{where} '
        f'({len(errors)} error{"s" if len(errors) != 1 else ""}):'
    )
    for err in errors:
        loc = '.'.join(str(part) for part in err.get('loc', ())) or '<root>'
        if loc in env_vars:
            loc = f'{loc} (from {env_vars[loc]})'
        msg = err.get('msg', 'invalid')
        err_type = err.get('type', '')
        suffix = f' [type={err_type}]' if err_type else ''
        lines.append(f'  - {loc}: {msg}{suffix}')
    lines.append(
        'Run `otter init` to scaffold a valid config or check '
        'https://github.com/danplischke/otterapi for the schema.'
    )
    return ConfigValidationError('\n'.join(lines), source=source, errors=errors)


def _env_override_vars() -> dict[str, str]:
    """Return ``{field: variable}`` for every set top-level ``OTTER_<FIELD>``."""
    from otterapi.config import CodegenConfig

    return {
        name: f'OTTER_{name.upper()}'
        for name in CodegenConfig.model_fields
        if name != 'documents' and f'OTTER_{name.upper()}' in os.environ
    }


def _apply_env_overrides(data: Any) -> Any:
    """Overlay ``OTTER_<FIELD>`` environment variables onto a file-loaded config dict."""
    if not isinstance(data, dict):
        return data
    merged = dict(data)
    for field_name, env_key in _env_override_vars().items():
        merged[field_name] = os.environ[env_key]
    return merged


def _validate_config(
    data: dict,
    source: str | Path | None = None,
    env_vars: Mapping[str, str] | None = None,
) -> CodegenConfig:
    """Validate ``data`` into ``CodegenConfig``, applying ``OTTER_`` env overrides.

    ``env_vars`` names the environment variables behind values already in
    ``data`` (the env-only configuration), for error messages.
    """
    from otterapi.config import CodegenConfig

    origins = {**(env_vars or {}), **_env_override_vars()}
    try:
        return CodegenConfig.model_validate(_apply_env_overrides(data))
    except Exception as exc:
        raise _format_pydantic_error(source, exc, origins) from exc


def get_config(path: str | None = None) -> CodegenConfig:
    """Load OtterAPI configuration from a file or environment.

    This function attempts to load configuration in the following order:
    1. From the specified path (if provided)
    2. From default config files in the current directory
    3. From pyproject.toml [tool.otterapi] section
    4. From environment variables

    Args:
        path: Optional path to a configuration file.

    Returns:
        Validated CodegenConfig object.

    Raises:
        FileNotFoundError: If no configuration can be found.
        ConfigurationError: If the configuration file cannot be parsed.
        ConfigValidationError: If the configuration is invalid (wraps
            ``pydantic.ValidationError`` with a friendly multi-line message).
    """
    # If path is specified, use it directly
    if path:
        data = load_config_file(path)
        return _validate_config(data, source=path)

    cwd = Path.cwd()

    # Try default config files
    for filename in DEFAULT_FILENAMES:
        config_path = cwd / filename
        if config_path.exists():
            data = load_config_file(config_path)
            return _validate_config(data, source=config_path)

    # Try pyproject.toml
    pyproject_path = cwd / 'pyproject.toml'
    if pyproject_path.exists():
        try:
            data = load_toml(pyproject_path)
            return _validate_config(data, source=pyproject_path)
        except MissingConfigSectionError:
            pass  # No otterapi section, continue looking

    # Try to build from environment variables
    env_source = os.environ.get('OTTER_SOURCE')
    env_output = os.environ.get('OTTER_OUTPUT')

    if env_source and env_output:
        document: dict[str, Any] = {
            'source': env_source,
            'output': env_output,
            'base_url': os.environ.get('OTTER_BASE_URL'),
            'models_file': os.environ.get('OTTER_MODELS_FILE', DEFAULT_MODELS_FILENAME),
            'endpoints_file': os.environ.get(
                'OTTER_ENDPOINTS_FILE', DEFAULT_ENDPOINTS_FILENAME
            ),
        }
        env_vars = {
            f'documents.0.{key}': f'OTTER_{key.upper()}'
            for key in document
            if f'OTTER_{key.upper()}' in os.environ
        }
        return _validate_config({'documents': [document]}, env_vars=env_vars)

    raise FileNotFoundError(
        'No configuration found. Create an otter.yml file, add [tool.otterapi] '
        'to pyproject.toml, or set OTTER_SOURCE and OTTER_OUTPUT environment variables.'
    )


def create_default_config() -> dict:
    """Create a default configuration dictionary.

    Returns:
        Dictionary with default configuration values.
    """
    return {
        'documents': [
            {
                'source': 'https://petstore3.swagger.io/api/v3/openapi.json',
                'output': './client',
                'models_file': DEFAULT_MODELS_FILENAME,
                'endpoints_file': DEFAULT_ENDPOINTS_FILENAME,
                'generate_async': True,
                'generate_sync': True,
            }
        ],
        'format_output': True,
        'validate_output': True,
        'create_py_typed': True,
    }
