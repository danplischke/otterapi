"""Wire-format serialization for request parameters.

httpx renders query parameters with ``str(value)`` and rejects ``None`` header
values outright.  Neither matches the OpenAPI wire format:

* a ``str``-mixin enum stringifies to ``'PetStatus.AVAILABLE'`` instead of
  ``'available'``;
* a ``datetime`` stringifies with a space separator instead of the ``T`` that
  RFC 3339 (and ``format: date-time``) calls for;
* an unset optional header raises ``TypeError`` instead of being omitted;
* an object-valued query parameter becomes a Python ``repr``;
* a path parameter is interpolated verbatim, so a value containing ``/`` or
  ``?`` escapes its URL segment.

This module centralises the conversion so every generated call site -- query,
header, and path -- puts the same bytes on the wire, including the
``style``/``explode`` rules from the OpenAPI parameter object.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import date, time
from decimal import Decimal
from enum import Enum
from typing import Any
from urllib.parse import quote
from uuid import UUID

__all__ = [
    'NOTSET',
    'NotSet',
    'add_cookie',
    'attach_cookies',
    'build_multipart_body',
    'build_request_body',
    'dump_json_body',
    'format_path_param',
    'serialize_cookies',
    'serialize_headers',
    'serialize_query_params',
    'set_header',
]

# Control characters other than HTAB, which RFC 9110 allows in field values.
# CR/LF would allow header injection; the rest are rejected by h11 at send time
# as a (retried) transport error, so fail fast with a clear message instead.
_COOKIE_FORBIDDEN = re.compile(r'[\x00-\x08\x0a-\x1f\x7f]')

# RFC 6265 cookie-octet: printable US-ASCII except space, DQUOTE, comma,
# semicolon and backslash.
_COOKIE_OCTETS = frozenset(map(chr, range(0x21, 0x7F))) - frozenset('",;\\')
_COOKIE_SAFE = ''.join(sorted(_COOKIE_OCTETS))


class NotSet(Enum):
    """Type of the :data:`NOTSET` sentinel.

    An ``Enum`` with exactly one member, so a type checker treats it as a
    literal: ``x is not NOTSET`` narrows ``int | None | NotSet`` down to
    ``int | None``, which a plain sentinel object would not do.
    """

    NOTSET = 'NOTSET'

    def __repr__(self) -> str:
        return 'NOTSET'

    def __bool__(self) -> bool:
        return False


#: Default for arguments the caller may legitimately want to pass as ``None``.
#:
#: ``None`` cannot mean both "leave this out" and "send an explicit null", so
#: omitted arguments default to this instead and ``None`` keeps its literal
#: meaning.
NOTSET = NotSet.NOTSET

# ``(style, explode)`` exactly as the pair appears on an OpenAPI parameter.
# Callers pass the *resolved* pair; the spec's per-style defaults for
# ``explode`` are applied at generation time, not here.
DEFAULT_QUERY_STYLE = ('form', True)

# Separators for the non-exploded array styles.
_ARRAY_DELIMITERS = {
    'form': ',',
    'simple': ',',
    'spaceDelimited': ' ',
    'pipeDelimited': '|',
}


def _location_styles(styles: Any, location: str) -> Mapping[str, Any]:
    """Return the ``{name: (style, explode)}`` overrides for one location.

    *styles* is nested per location because a wire name is only unique within
    its location: a query and a header parameter may both be called ``id``.
    """
    if not styles:
        return {}
    return styles.get(location) or {}


def _scalar(value: Any) -> str:
    """Render a single scalar in its OpenAPI wire form."""
    # Enum first: a ``class Status(str, Enum)`` member is also a ``str``, and
    # its ``str()`` is the member repr rather than the wire value.
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, bool):
        # OpenAPI booleans are lower-case; ``str(True)`` is not.
        return 'true' if value else 'false'
    if isinstance(value, str):
        return value
    if isinstance(value, (date, time)):
        # Covers datetime too (a date subclass). ``str()`` would use a space
        # separator instead of the RFC 3339 ``T``.
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode()
    if isinstance(value, Decimal):
        return str(value)
    return str(value)


def _quote(value: str) -> str:
    """Percent-encode a path segment so it cannot escape into path or query."""
    return quote(value, safe='')


def _as_mapping(value: Any) -> dict[str, Any] | None:
    """Return a plain dict for anything object-shaped, else ``None``."""
    if isinstance(value, Mapping):
        return dict(value)
    # ``callable()`` narrows to a callable returning ``object`` under pyright,
    # so the dump result goes through an ``Any`` before ``dict()`` sees it.
    dump = getattr(value, 'model_dump', None)
    if callable(dump):
        dumped: Any = dump(mode='json', by_alias=True, exclude_none=True)
        return dict(dumped)
    dump = getattr(value, 'dict', None)  # Pydantic v1
    if callable(dump):
        dumped = dump()
        return dict(dumped)
    return None


def _is_sequence(value: Any) -> bool:
    """True for list-shaped values, excluding the string types."""
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        return False
    return isinstance(value, (Sequence, set, frozenset))


def _object_pairs(
    name: str, obj: Mapping[str, Any], style: str, explode: bool
) -> list[tuple[str, str]]:
    """Expand an object-valued query parameter per ``style``/``explode``."""
    items = [(str(k), v) for k, v in obj.items() if v is not None]
    if style == 'deepObject':
        return [(f'{name}[{k}]', _scalar(v)) for k, v in items]
    if explode:
        # form + explode: each property becomes its own query parameter.
        return [(k, _scalar(v)) for k, v in items]
    flat: list[str] = []
    for key, val in items:
        flat.extend((key, _scalar(val)))
    return [(name, ','.join(flat))]


def _array_pairs(
    name: str, values: Sequence[Any], style: str, explode: bool
) -> list[tuple[str, str]]:
    """Expand an array-valued query parameter per ``style``/``explode``."""
    if explode and style != 'deepObject':
        return [(name, _scalar(v)) for v in values if v is not None]
    delimiter = _ARRAY_DELIMITERS.get(style, ',')
    return [(name, delimiter.join(_scalar(v) for v in values if v is not None))]


def _query_pairs(
    name: str, value: Any, style: str, explode: bool
) -> list[tuple[str, str]]:
    """Expand one query parameter into the pairs that go on the wire."""
    if style == 'json':
        mapping = _as_mapping(value)
        payload = mapping if mapping is not None else value
        return [(name, json.dumps(payload, default=_json_default))]
    if isinstance(value, (Enum, str, bytes, bytearray)):
        return [(name, _scalar(value))]
    mapping = _as_mapping(value)
    if mapping is not None:
        return _object_pairs(name, mapping, style, explode)
    if _is_sequence(value):
        return _array_pairs(name, list(value), style, explode)
    return [(name, _scalar(value))]


def serialize_query_params(
    params: Any,
    styles: Any = None,
) -> list[tuple[str, str]] | None:
    """Flatten query parameters into httpx-ready ``(key, value)`` pairs.

    ``None`` and :data:`NOTSET` values are dropped (an unset optional
    parameter is an absent parameter, not an empty one).  A list of pairs
    rather than a dict is returned so that exploded arrays and objects can
    repeat a key.

    Args:
        params: Raw parameter mapping from the endpoint call site, or None.
            Typed loosely because it arrives as a value out of the
            heterogeneous request dict that ``_before_request`` may rewrite.
        styles: Optional ``{location: {name: (style, explode)}}`` overrides;
            only the ``'query'`` entry is read.  Parameters absent from it use
            the OpenAPI default of ``('form', True)``.

    Returns:
        The pairs to hand to httpx, or ``None`` when nothing is left to send.
    """
    if not params:
        return None
    query_styles = _location_styles(styles, 'query')
    pairs: list[tuple[str, str]] = []
    for name, value in params.items():
        if value is None or value is NOTSET:
            continue
        style, explode = query_styles.get(name, DEFAULT_QUERY_STYLE)
        pairs.extend(_query_pairs(name, value, style, explode))
    return pairs or None


def serialize_headers(headers: Any, styles: Any = None) -> dict[str, str]:
    """Drop unset headers and render the rest as wire strings.

    httpx requires ``str``/``bytes`` header values, so an unset optional header
    parameter would otherwise raise ``TypeError`` on the default call path.

    Args:
        headers: Raw header mapping, or None.  Typed loosely for the same
            reason as :func:`serialize_query_params`.
        styles: Optional ``{location: {name: (style, explode)}}`` overrides;
            only the ``'header'`` entry is read.
    """
    if not headers:
        return {}
    header_styles = _location_styles(styles, 'header')
    rendered: dict[str, str] = {}
    for name, value in headers.items():
        if value is None or value is NOTSET:
            continue
        style, explode = header_styles.get(name, ('simple', False))
        if style == 'json':
            mapping = _as_mapping(value)
            payload = mapping if mapping is not None else value
            rendered[name] = json.dumps(payload, default=_json_default)
        elif _is_sequence(value):
            rendered[name] = ','.join(_scalar(v) for v in value if v is not None)
        else:
            mapping = _as_mapping(value)
            if mapping is not None:
                items = [(str(k), v) for k, v in mapping.items() if v is not None]
                if explode:
                    rendered[name] = ','.join(f'{k}={_scalar(v)}' for k, v in items)
                else:
                    flat: list[str] = []
                    for key, val in items:
                        flat.extend((key, _scalar(val)))
                    rendered[name] = ','.join(flat)
            else:
                rendered[name] = _scalar(value)
    return rendered


def serialize_cookies(cookies: Any, styles: Any = None) -> str | None:
    """Render cookie parameters as a ``Cookie`` header value.

    Returns ``None`` when there is nothing to send. The value is appended to
    the *built* request by :func:`attach_cookies` instead of being passed as
    per-request ``cookies=`` (deprecated by httpx) or set as an explicit
    ``Cookie`` header up front, which would make httpx skip the client's
    cookie jar.
    """
    if not cookies:
        return None
    cookie_styles = _location_styles(styles, 'cookie')
    pairs: list[str] = []
    for name, value in cookies.items():
        if value is None or value is NOTSET:
            continue
        style = cookie_styles.get(name, ('form', True))[0]
        # ``items`` are joined with literal commas (the form-style delimiter
        # for arrays and objects); each item is encoded on its own.
        if style == 'json':
            mapping = _as_mapping(value)
            payload = mapping if mapping is not None else value
            items = [json.dumps(payload, default=_json_default)]
        elif _is_sequence(value):
            items = [_scalar(v) for v in value if v is not None]
        else:
            mapping = _as_mapping(value)
            if mapping is not None:
                items = []
                for key, val in mapping.items():
                    if val is not None:
                        items.extend((str(key), _scalar(val)))
            else:
                items = [_scalar(value)]
        if any(_COOKIE_FORBIDDEN.search(item) for item in items):
            raise ValueError(
                f'Cookie parameter {name!r} must not contain CR/LF or other '
                'control characters'
            )
        pairs.append(f'{name}=' + ','.join(map(_encode_cookie_value, items)))
    return '; '.join(pairs) if pairs else None


def _encode_cookie_value(value: str) -> str:
    """Percent-encode the bytes RFC 6265 does not allow in a cookie value.

    Space, ``"``, ``,``, ``;``, backslash and non-ASCII would otherwise split
    the value or inject extra cookies (``theme='dark; admin=1'``). Values made
    only of cookie-octets -- tokens, base64, JWTs -- are sent unchanged.
    """
    if _COOKIE_OCTETS.issuperset(value):
        return value
    return quote(value, safe=_COOKIE_SAFE)


def attach_cookies(request: Any, cookie_header: str | None) -> Any:
    """Append serialized cookie parameters to a built request's ``Cookie`` header.

    Runs after ``client.build_request()``, which has already added the
    client's cookie-jar cookies (or kept an explicit ``Cookie`` header set via
    default headers, auth or ``_before_request``), so those are preserved.
    Header names are case-insensitive, so ``cookie`` and ``Cookie`` entries
    are folded into the single ``Cookie`` line RFC 6265 allows, joined with
    ``; `` (``Headers.get`` would join them with a comma).
    """
    existing = [value for value in request.headers.get_list('Cookie') if value]
    if cookie_header:
        existing.append(cookie_header)
    if len(existing) > 1 or cookie_header:
        request.headers['Cookie'] = '; '.join(existing)
    return request


def _pop_header(headers: dict[str, Any], name: str) -> list[Any]:
    """Remove every spelling of ``name`` from ``headers``; return their values."""
    lowered = name.lower()
    keys = [key for key in headers if key.lower() == lowered]
    return [headers.pop(key) for key in keys]


def set_header(headers: dict[str, Any], name: str, value: str) -> None:
    """Set a header, replacing it under whatever case it is already spelt in.

    A plain ``headers[name] = value`` would leave an ``x-key`` default beside
    a new ``X-Key``, and both would go on the wire.
    """
    _pop_header(headers, name)
    headers[name] = value


def add_cookie(headers: dict[str, Any], cookie: str) -> None:
    """Append ``name=value`` to the ``Cookie`` header, whatever its case."""
    existing = [value for value in _pop_header(headers, 'Cookie') if value]
    headers['Cookie'] = '; '.join([*existing, cookie])


def build_request_body(
    model: Any,
    fields: Mapping[str, Any],
    *,
    exclude_unset: bool = True,
    optional: bool = False,
) -> Any:
    """Assemble a JSON body from individually-passed field values.

    Used by endpoints whose request body was flattened into parameters.  The
    arguments the caller left alone arrive as :data:`NOTSET` and are dropped,
    so the validated model marks exactly the supplied fields as set -- which is
    what keeps ``exclude_unset`` meaning the same thing it does for an
    unflattened body.  An explicit ``None`` is a value like any other and goes
    out as a JSON null.

    Args:
        model: The Pydantic model the body validates against.
        fields: Field values keyed by wire name (a field's alias when it has
            one, since generated models do not set ``populate_by_name``).
        exclude_unset: Passed through to ``model_dump``.
        optional: When the body is optional, returning None for an empty
            payload sends no body at all, as the unflattened form does.

    Returns:
        The JSON-ready dict, or None when an optional body has no fields.
    """
    supplied = {key: value for key, value in fields.items() if value is not NOTSET}
    if optional and not supplied:
        return None
    return model.model_validate(supplied).model_dump(
        mode='json', by_alias=True, exclude_unset=exclude_unset
    )


def dump_json_body(value: Any, *, exclude_unset: bool = True) -> Any:
    """Render a JSON request body that is not a single model as JSON data.

    A ``oneOf``/``anyOf`` body is annotated as a union of models and an array
    body as a list of them; neither has a ``model_dump`` of its own, and
    ``json=`` cannot encode a model instance. Models anywhere in the value are
    dumped the way a single-model body is, and the scalars ``json`` rejects
    (datetimes, enums, UUIDs, decimals) get their wire form.
    """
    dump = getattr(value, 'model_dump', None)
    if callable(dump):
        return dump(mode='json', by_alias=True, exclude_unset=exclude_unset)
    if isinstance(value, Mapping):
        return {
            key: dump_json_body(item, exclude_unset=exclude_unset)
            for key, item in value.items()
        }
    if _is_sequence(value):
        return [dump_json_body(item, exclude_unset=exclude_unset) for item in value]
    if isinstance(value, (Enum, date, time, Decimal, UUID)):
        return _json_default(value)
    return value


def _json_default(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, (Decimal, UUID)):
        return str(value)
    # Models nested inside a JSON-style parameter, e.g. ``list[Filter]``.
    mapping = _as_mapping(value)
    if mapping is not None:
        return mapping
    raise TypeError(f'{type(value).__name__} is not JSON serializable')


def _is_file(value: Any) -> bool:
    """True for values httpx should send as file content."""
    return isinstance(value, (bytes, bytearray, tuple)) or callable(
        getattr(value, 'read', None)
    )


def _multipart_part(value: Any) -> Any:
    """Render one non-array property value as an httpx ``files=`` entry."""
    if _is_file(value):
        return value
    if isinstance(value, Mapping):
        # Object-valued parts default to ``application/json``.
        return (
            None,
            json.dumps(value, default=_json_default),
            'application/json',
        )
    # A ``None`` file name makes httpx send a plain form field, not an upload.
    return (None, _scalar(value))


def build_multipart_body(
    body: Any, *, exclude_unset: bool = True
) -> list[tuple[str, Any]] | None:
    """Turn a ``multipart/form-data`` body into httpx ``files=`` entries.

    Every property goes through ``files=`` -- text fields with no file name --
    so the request is multipart even when it carries no file.  Array
    properties become one part per item under the same name, as the OpenAPI
    Encoding Object requires.  ``None`` values are omitted: multipart has no
    way to express null.

    Args:
        body: A generated model or a mapping of property name to value.
            Anything else is assumed to be httpx-ready and passed through.
        exclude_unset: Drop model fields the caller never set.

    Returns:
        A list of ``(name, value)`` pairs, or None when *body* is None.
    """
    if body is None:
        return None
    fields: Any
    if isinstance(body, Mapping):
        fields = body
    elif callable(getattr(body, 'model_dump', None)):
        # Python mode keeps ``bytes`` intact for file fields.
        fields = body.model_dump(by_alias=True, exclude_unset=exclude_unset)
    elif callable(getattr(body, 'dict', None)):  # Pydantic v1
        fields = body.dict(by_alias=True, exclude_unset=exclude_unset)
    else:
        return body
    parts: list[tuple[str, Any]] = []
    for name, value in fields.items():
        if value is None:
            continue
        items = value if _is_sequence(value) and not _is_file(value) else [value]
        parts.extend(
            (name, _multipart_part(item)) for item in items if item is not None
        )
    return parts


def format_path_param(
    value: Any,
    style: str = 'simple',
    explode: bool = False,
    name: str | None = None,
) -> str:
    """Render one path parameter, percent-encoded so it stays in its segment.

    Args:
        value: The caller-supplied parameter value.
        style: OpenAPI path style -- ``simple`` (default), ``label``, or
            ``matrix``.
        explode: The resolved ``explode`` flag for the parameter.
        name: The parameter's wire name.  Only ``matrix`` style needs it.

    Returns:
        The encoded string to interpolate into the request path.
    """
    if style == 'json':
        mapping = _as_mapping(value)
        payload = mapping if mapping is not None else value
        return _quote(json.dumps(payload, default=_json_default))

    # Exploded label/matrix values repeat the style's own separator per item
    # (``.a.b`` / ``;id=a;id=b``) instead of joining with commas.
    sep = ','
    if explode and style == 'label':
        sep = '.'
    elif explode and style == 'matrix':
        sep = ';'
    prefix = f'{name}=' if style == 'matrix' and name else ''

    if isinstance(value, (Enum, str, bytes, bytearray)):
        rendered = prefix + _quote(_scalar(value))
    else:
        mapping = _as_mapping(value)
        if mapping is not None:
            items = [(str(k), v) for k, v in mapping.items() if v is not None]
            if explode:
                # Exploded objects name each key, so the parameter name is dropped.
                rendered = sep.join(
                    f'{_quote(k)}={_quote(_scalar(v))}' for k, v in items
                )
            else:
                flat: list[str] = []
                for key, val in items:
                    flat.extend((_quote(key), _quote(_scalar(val))))
                rendered = prefix + ','.join(flat)
        elif _is_sequence(value):
            parts = [_quote(_scalar(v)) for v in value if v is not None]
            if explode and style == 'matrix':
                rendered = sep.join(prefix + p for p in parts)
            else:
                rendered = prefix + sep.join(parts)
        else:
            rendered = prefix + _quote(_scalar(value))

    if style == 'label':
        result = f'.{rendered}'
    elif style == 'matrix':
        result = f';{rendered}'
    else:
        result = rendered
    # quote() leaves '.' alone (it is unreserved), so these would be resolved as
    # dot-segments and silently retarget the request
    # (DELETE /users/1/sessions/.. -> DELETE /users/1).
    if result in ('.', '..'):
        label = f' {name!r}' if name else ''
        raise ValueError(f"Path parameter{label} must not be '.' or '..'")
    return result
