"""Streaming file export utilities for OtterAPI generated clients.

These helpers accept any iterable (or async iterable) of Pydantic models or
dicts and write them to a file path in the chosen format. Schemas are
derived from the provided Pydantic model class so that Parquet column
types stay correct even with empty or null-heavy batches.

``model`` is one Pydantic model class, or a tuple of them for an endpoint whose
items are a union (``Dog | Cat``): the output then has the union of the
members' fields -- a row leaves the others empty -- and dict rows are
validated against the union.

Paths may be local strings / ``pathlib.Path`` / ``upath.UPath`` -- cloud
URIs like ``s3://bucket/key.parquet`` work out of the box when the
matching fsspec backend is installed.

CSV / TSV / JSONL only require the Python standard library. Parquet
requires ``pyarrow`` (install via ``pip install otterapi[parquet]``).
"""

from __future__ import annotations

import csv
import functools
import json
import types
from collections.abc import AsyncIterable, Awaitable, Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    TypeAlias,
    Union,
    get_args,
    get_origin,
)
from uuid import UUID

from pydantic import BaseModel, TypeAdapter
from upath import UPath

if TYPE_CHECKING:
    import pyarrow as pa

# Explicit ``TypeAlias`` annotations: without them these read as plain module
# variables, and every signature below that mentions them fails to type-check
# in the user's project ("Variable ... is not valid as a type").
Row: TypeAlias = BaseModel | dict
PathLike: TypeAlias = str | Path | UPath
#: The row model: one class, or the member classes of a union item type.
ModelSpec: TypeAlias = type[BaseModel] | tuple[type[BaseModel], ...]


# -----------------------------------------------------------------------------
# Shared helpers
# -----------------------------------------------------------------------------


def _as_path(path: PathLike) -> UPath:
    return UPath(path)


def _members(model: ModelSpec) -> tuple[type[BaseModel], ...]:
    """The model classes a :data:`ModelSpec` stands for."""
    return model if isinstance(model, tuple) else (model,)


def _model_fields(model: ModelSpec) -> list[str]:
    """Return field names in declaration order (a union's, member by member)."""
    names: dict[str, None] = {}
    for member in _members(model):
        for name in member.model_fields:
            names.setdefault(name)
    return list(names)


@functools.cache
def _union_adapter(members: tuple[type[BaseModel], ...]) -> TypeAdapter[Any]:
    """Validator for a dict row of a union item type (built once per union)."""
    union: Any = members[0]
    for member in members[1:]:
        union = union | member
    return TypeAdapter(union)


def _as_model_instance(row: Row, model: ModelSpec) -> BaseModel:
    members = _members(model)
    if isinstance(row, members):
        return row
    if len(members) == 1:
        return members[0].model_validate(row)
    return _union_adapter(members).validate_python(row)


def _row_to_dict(row: Row, model: ModelSpec) -> dict[str, Any]:
    """Normalize a row to a JSON-ready dict via the given Pydantic model.

    Datetimes / UUIDs / enums are rendered in their JSON-safe form,
    suitable for CSV / TSV / JSONL output.
    """
    return _as_model_instance(row, model).model_dump(mode='json')


def _arrow_sanitize(value: Any) -> Any:
    """Convert a Python-mode Pydantic value into a pyarrow-native value.

    ``model_dump(mode='python')`` keeps datetimes, Decimals, etc. as native
    types (which pyarrow handles) but leaves Enum instances and UUIDs as
    objects pyarrow doesn't know how to encode. This walker normalizes
    them without touching datetimes / Decimals / bytes.
    """
    if value is None:
        return None
    if isinstance(value, Enum):
        return _arrow_sanitize(value.value)
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, dict):
        return {k: _arrow_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_arrow_sanitize(v) for v in value]
    return value


def _json_scalar(value: Any) -> Any:
    """``json.dumps`` fallback for the native values a Python-mode dump keeps."""
    if isinstance(value, (date, time)):
        return value.isoformat()
    return str(value)


def _fit_to_arrow(value: Any, arrow_type: Any, pa) -> Any:
    """Shape a sanitized value to match ``arrow_type``.

    Where the schema fell back to ``pa.string()`` -- an opaque union, a
    ``dict``, or a recursive model reference -- the value may not be a
    ``str``: containers are JSON-encoded and anything else goes through
    ``str()``. Structs and lists are walked so the fallback applies at any
    depth.
    """
    if value is None:
        return None
    if pa.types.is_string(arrow_type):
        if isinstance(value, str):
            return value
        if isinstance(value, (dict, list)):
            return json.dumps(value, default=_json_scalar)
        return str(value)
    if pa.types.is_struct(arrow_type) and isinstance(value, dict):
        return {
            child.name: _fit_to_arrow(value.get(child.name), child.type, pa)
            for child in (arrow_type.field(i) for i in range(arrow_type.num_fields))
        }
    if pa.types.is_list(arrow_type) and isinstance(value, list):
        return [_fit_to_arrow(item, arrow_type.value_type, pa) for item in value]
    return value


def _row_to_arrow_dict(row: Row, model: ModelSpec, schema: pa.Schema) -> dict[str, Any]:
    """Normalize a row to a pyarrow-native dict matching ``schema``."""
    pa, _pq = _require_pyarrow()
    raw = _as_model_instance(row, model).model_dump(mode='python')
    result = {key: _arrow_sanitize(value) for key, value in raw.items()}
    for field in schema:
        if field.name in result:
            result[field.name] = _fit_to_arrow(result[field.name], field.type, pa)
    return result


def _chunks(iterable: Iterable[Row], size: int) -> Iterator[list[Row]]:
    batch: list[Row] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


async def _achunks(iterable: AsyncIterable[Row], size: int) -> AsyncIterable[list[Row]]:
    batch: list[Row] = []
    async for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


# -----------------------------------------------------------------------------
# CSV / TSV
# -----------------------------------------------------------------------------


def _stringify_cell(value: Any) -> Any:
    """CSV cells must be scalar; nested containers are JSON-encoded."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, default=str, separators=(',', ':'))
    return str(value)


@contextmanager
def _open_csv_writer(
    path: PathLike,
    *,
    model: ModelSpec,
    delimiter: str,
    header: bool,
) -> Iterator[Callable[[list[Row]], int]]:
    """Open a CSV/TSV file and yield a batch-writing callback returning rows written."""
    fieldnames = _model_fields(model)
    target = _as_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
            delimiter=delimiter,
            extrasaction='ignore',
        )
        if header:
            writer.writeheader()

        def write_batch(batch: list[Row]) -> int:
            for row in batch:
                record = _row_to_dict(row, model)
                writer.writerow(
                    {key: _stringify_cell(record.get(key)) for key in fieldnames}
                )
            return len(batch)

        yield write_batch


def to_csv(
    rows: Iterable[Row],
    path: PathLike,
    *,
    model: ModelSpec,
    delimiter: str = ',',
    header: bool = True,
    batch_size: int = 1000,
) -> int:
    """Stream ``rows`` to a CSV file using the model's field order.

    Returns the number of rows written.
    """
    written = 0
    with _open_csv_writer(
        path, model=model, delimiter=delimiter, header=header
    ) as write_batch:
        for batch in _chunks(rows, batch_size):
            written += write_batch(batch)
    return written


def to_tsv(
    rows: Iterable[Row],
    path: PathLike,
    *,
    model: ModelSpec,
    header: bool = True,
    batch_size: int = 1000,
) -> int:
    """Stream ``rows`` to a TSV file (CSV with a tab delimiter)."""
    return to_csv(
        rows,
        path,
        model=model,
        delimiter='\t',
        header=header,
        batch_size=batch_size,
    )


async def to_csv_async(
    rows: AsyncIterable[Row],
    path: PathLike,
    *,
    model: ModelSpec,
    delimiter: str = ',',
    header: bool = True,
    batch_size: int = 1000,
) -> int:
    """Async variant of :func:`to_csv`. Disk I/O remains synchronous."""
    written = 0
    with _open_csv_writer(
        path, model=model, delimiter=delimiter, header=header
    ) as write_batch:
        async for batch in _achunks(rows, batch_size):
            written += write_batch(batch)
    return written


async def to_tsv_async(
    rows: AsyncIterable[Row],
    path: PathLike,
    *,
    model: ModelSpec,
    header: bool = True,
    batch_size: int = 1000,
) -> int:
    """Async variant of :func:`to_tsv`."""
    return await to_csv_async(
        rows,
        path,
        model=model,
        delimiter='\t',
        header=header,
        batch_size=batch_size,
    )


# -----------------------------------------------------------------------------
# JSONL
# -----------------------------------------------------------------------------


@contextmanager
def _open_jsonl_writer(
    path: PathLike, *, model: ModelSpec
) -> Iterator[Callable[[list[Row]], int]]:
    """Open a JSONL file and yield a batch-writing callback returning rows written."""
    target = _as_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8') as fh:

        def write_batch(batch: list[Row]) -> int:
            for row in batch:
                fh.write(_as_model_instance(row, model).model_dump_json())
                fh.write('\n')
            return len(batch)

        yield write_batch


def to_jsonl(
    rows: Iterable[Row],
    path: PathLike,
    *,
    model: ModelSpec,
    batch_size: int = 1000,
) -> int:
    """Stream ``rows`` to a JSON Lines file.

    Returns the number of rows written.
    """
    written = 0
    with _open_jsonl_writer(path, model=model) as write_batch:
        for batch in _chunks(rows, batch_size):
            written += write_batch(batch)
    return written


async def to_jsonl_async(
    rows: AsyncIterable[Row],
    path: PathLike,
    *,
    model: ModelSpec,
    batch_size: int = 1000,
) -> int:
    """Async variant of :func:`to_jsonl`."""
    written = 0
    with _open_jsonl_writer(path, model=model) as write_batch:
        async for batch in _achunks(rows, batch_size):
            written += write_batch(batch)
    return written


# -----------------------------------------------------------------------------
# Parquet (pyarrow, lazy import)
# -----------------------------------------------------------------------------

# Mapping from Pydantic sentinel types (AwareDatetime, NaiveDatetime, etc.) to a
# simple kind string used in _python_type_to_arrow.  These are plain classes, not
# Annotated[...] wrappers, so _strip_annotated cannot unwrap them.
_PYDANTIC_SENTINELS: dict[type, str] = {}
try:
    import pydantic.types as _pydantic_types

    for _attr, _kind in (
        ('AwareDatetime', 'timestamp_tz'),
        ('NaiveDatetime', 'timestamp'),
        ('PastDatetime', 'timestamp'),
        ('FutureDatetime', 'timestamp'),
        ('PastDate', 'date'),
        ('FutureDate', 'date'),
    ):
        _t = getattr(_pydantic_types, _attr, None)
        if _t is not None:
            _PYDANTIC_SENTINELS[_t] = _kind
except ImportError:
    pass


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - exercised via tests
        raise ImportError(
            'pyarrow is required for Parquet export. '
            "Install with: pip install 'otterapi[parquet]'"
        ) from exc
    return pa, pq


def _strip_annotated(annotation: Any) -> Any:
    """Unwrap ``Annotated[T, ...]`` to its base type ``T``.

    Handles constrained Pydantic types like ``PositiveInt``, ``StrictStr``, etc.
    that are expressed as ``Annotated[base, ...]``.  Plain sentinel classes such
    as ``AwareDatetime`` are handled separately via ``_PYDANTIC_SENTINELS``.
    """
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    return annotation


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    """Return ``(inner, nullable)`` for Optional / ``T | None`` annotations."""
    annotation = _strip_annotated(annotation)
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        args = [a for a in get_args(annotation) if a is not type(None)]
        nullable = type(None) in get_args(annotation)
        if len(args) == 1:
            return args[0], nullable
        # Multi-type union -- opaque, fall back to string.
        return str, nullable
    return annotation, False


def _enum_arrow_type(inner: Any, pa) -> Any:
    """Map an Enum class to an Arrow type based on its member value types."""
    members = [m.value for m in inner]
    if members and all(isinstance(m, int) for m in members):
        return pa.int64()
    if members and all(isinstance(m, float) for m in members):
        return pa.float64()
    return pa.string()


def _collection_arrow_type(
    origin: Any, inner: Any, pa, seen: frozenset[type] = frozenset()
) -> Any:
    """Map a list/tuple/set/dict origin to an Arrow type, or ``None`` if not one."""
    if origin in (list, tuple, set, frozenset):
        args = get_args(inner)
        if not args:
            return pa.list_(pa.string())
        # Bind the first element while the non-empty guard above still applies
        # (the ``len(args) > 1`` checks below otherwise confuse a type checker
        # into thinking ``args`` could be empty at the final index).
        first = args[0]
        if origin is tuple:
            if len(args) == 2 and args[1] is Ellipsis:
                # tuple[T, ...] - homogeneous variable-length
                return pa.list_(_python_type_to_arrow(first, pa, seen))
            if len(args) > 1:
                # tuple[A, B, ...] - heterogeneous, no native Parquet type
                return pa.string()
        return pa.list_(_python_type_to_arrow(first, pa, seen))

    if origin is dict:
        return pa.string()  # JSON-encoded fallback (keeps schema simple).

    return None


def _scalar_arrow_type(inner: Any, pa) -> Any:
    """Map a leaf Python type to an Arrow type, or ``None`` if not a known scalar."""
    if inner is str or inner is UUID:
        return pa.string()
    if inner is bytes:
        return pa.binary()
    if inner is bool:
        return pa.bool_()
    if inner is int:
        return pa.int64()
    if inner is float:
        return pa.float64()
    if inner is Decimal:
        return pa.decimal128(38, 18)
    if inner is datetime:
        # Use no-tz timestamp so both naive and aware datetimes write without error.
        return pa.timestamp('us')
    if inner is date:
        return pa.date32()
    if inner is time:
        return pa.time64('us')

    # Pydantic sentinel types (AwareDatetime, NaiveDatetime, PastDate, etc.) are
    # plain classes, not Annotated wrappers, so _strip_annotated can't resolve them.
    _kind = _PYDANTIC_SENTINELS.get(inner)
    if _kind == 'timestamp_tz':
        return pa.timestamp('us', tz='UTC')
    if _kind == 'timestamp':
        return pa.timestamp('us')
    if _kind == 'date':
        return pa.date32()

    return None


def _python_type_to_arrow(
    annotation: Any, pa, seen: frozenset[type] = frozenset()
) -> pa.DataType:
    """Map a Python/Pydantic annotation to a pyarrow DataType.

    ``seen`` holds the models being expanded on the way here. A model that
    contains itself (directly or through others) has no finite struct type, so
    a repeat occurrence becomes a JSON string column instead.
    """
    inner, _nullable = _unwrap_optional(annotation)
    # Strip any remaining Annotated wrapper (e.g. inside Optional[AwareDatetime]).
    inner = _strip_annotated(inner)
    origin = get_origin(inner)

    if isinstance(inner, type) and issubclass(inner, BaseModel):
        model_cls: type[BaseModel] = inner
        if model_cls in seen:
            return pa.string()
        nested = seen | {model_cls}
        return pa.struct(
            [
                pa.field(
                    name,
                    _python_type_to_arrow(field.annotation, pa, nested),
                    nullable=_is_nullable(field.annotation),
                )
                for name, field in model_cls.model_fields.items()
            ]
        )

    if isinstance(inner, type) and issubclass(inner, Enum):
        return _enum_arrow_type(inner, pa)

    collection = _collection_arrow_type(origin, inner, pa, seen)
    if collection is not None:
        return collection

    scalar = _scalar_arrow_type(inner, pa)
    if scalar is not None:
        return scalar

    return pa.string()


def _is_nullable(annotation: Any) -> bool:
    _, nullable = _unwrap_optional(annotation)
    return nullable


def pydantic_to_arrow_schema(model: ModelSpec) -> pa.Schema:
    """Derive a pyarrow schema from a Pydantic model class (or a union's).

    Field order matches declaration order. Optional fields are marked
    nullable. Unknown/opaque types fall back to string. For a union the
    members' fields are merged: a field some member lacks is nullable, and one
    whose type differs between members falls back to string.
    """
    pa, _pq = _require_pyarrow()
    members = _members(model)
    merged: dict[str, tuple[Any, bool]] = {}
    present_in: dict[str, int] = {}
    for member in members:
        for name, field in member.model_fields.items():
            arrow_type = _python_type_to_arrow(
                field.annotation, pa, frozenset({member})
            )
            nullable = _is_nullable(field.annotation)
            if name in merged:
                seen_type, seen_nullable = merged[name]
                if seen_type != arrow_type:
                    arrow_type = pa.string()
                nullable = nullable or seen_nullable
            merged[name] = (arrow_type, nullable)
            present_in[name] = present_in.get(name, 0) + 1
    return pa.schema(
        [
            pa.field(
                name,
                arrow_type,
                nullable=nullable or present_in[name] < len(members),
            )
            for name, (arrow_type, nullable) in merged.items()
        ]
    )


def _parquet_sink(target: UPath):
    """Choose a sink suitable for ``pq.ParquetWriter``.

    For local filesystem paths we hand pyarrow the path string directly --
    this avoids platform-specific quirks with passing Python file handles
    on Windows. For remote / fsspec-backed paths we open in binary mode
    and let pyarrow write into the resulting handle.

    Returns ``(sink, file_handle_or_none)``; the caller must close the
    handle if it's not ``None`` (the path-string case manages its own
    file lifetime inside pyarrow).
    """
    protocol = getattr(target, 'protocol', '') or ''
    if protocol in ('', 'file'):
        return str(target), None
    fh = target.open('wb')
    return fh, fh


@contextmanager
def _open_parquet_writer(
    path: PathLike,
    *,
    model: ModelSpec,
    compression: str | None,
) -> Iterator[Callable[[list[Row]], int]]:
    """Open a Parquet writer and yield a batch-writing callback.

    Writes an empty typed row group on exit if no rows were written so the
    output is always a valid Parquet file with the expected schema.
    """
    pa, pq = _require_pyarrow()
    schema = pydantic_to_arrow_schema(model)
    target = _as_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    wrote_any = False
    sink, fh = _parquet_sink(target)
    try:
        with pq.ParquetWriter(sink, schema, compression=compression) as writer:

            def write_batch(batch: list[Row]) -> int:
                nonlocal wrote_any
                records = [_row_to_arrow_dict(row, model, schema) for row in batch]
                writer.write_table(pa.Table.from_pylist(records, schema=schema))
                wrote_any = True
                return len(records)

            yield write_batch
            if not wrote_any:
                # Preserve a valid, empty-but-typed Parquet file.
                writer.write_table(pa.Table.from_pylist([], schema=schema))
    finally:
        if fh is not None:
            fh.close()


def to_parquet(
    rows: Iterable[Row],
    path: PathLike,
    *,
    model: ModelSpec,
    compression: str | None = 'snappy',
    batch_size: int = 1000,
) -> int:
    """Stream ``rows`` to a Parquet file using the model's schema.

    The schema is derived once from ``model`` before the first write and
    reused for every row group; rows are never used to infer types.

    Returns the number of rows written.
    """
    written = 0
    with _open_parquet_writer(
        path, model=model, compression=compression
    ) as write_batch:
        for batch in _chunks(rows, batch_size):
            written += write_batch(batch)
    return written


async def to_parquet_async(
    rows: AsyncIterable[Row],
    path: PathLike,
    *,
    model: ModelSpec,
    compression: str | None = 'snappy',
    batch_size: int = 1000,
) -> int:
    """Async variant of :func:`to_parquet`."""
    written = 0
    with _open_parquet_writer(
        path, model=model, compression=compression
    ) as write_batch:
        async for batch in _achunks(rows, batch_size):
            written += write_batch(batch)
    return written


# -----------------------------------------------------------------------------
# Unified entry point
# -----------------------------------------------------------------------------


# Annotated so the dispatchers below call a known callable type rather than
# whatever join mypy infers across four differently-shaped writers.
_WRITERS: dict[str, Callable[..., int]] = {
    'csv': to_csv,
    'tsv': to_tsv,
    'jsonl': to_jsonl,
    'parquet': to_parquet,
}

_ASYNC_WRITERS: dict[str, Callable[..., Awaitable[int]]] = {
    'csv': to_csv_async,
    'tsv': to_tsv_async,
    'jsonl': to_jsonl_async,
    'parquet': to_parquet_async,
}


def export(
    rows: Iterable[Row],
    path: PathLike,
    *,
    model: ModelSpec,
    format: str,
    batch_size: int = 1000,
    **kwargs: Any,
) -> int:
    """Dispatch to the writer for ``format`` (``csv``/``tsv``/``jsonl``/``parquet``)."""
    writer = _WRITERS.get(format)
    if writer is None:
        raise ValueError(
            f'Unsupported export format: {format!r}. '
            f'Expected one of: {sorted(_WRITERS)}'
        )
    return writer(rows, path, model=model, batch_size=batch_size, **kwargs)


async def export_async(
    rows: AsyncIterable[Row],
    path: PathLike,
    *,
    model: ModelSpec,
    format: str,
    batch_size: int = 1000,
    **kwargs: Any,
) -> int:
    """Async dispatch to the writer for ``format``."""
    writer = _ASYNC_WRITERS.get(format)
    if writer is None:
        raise ValueError(
            f'Unsupported export format: {format!r}. '
            f'Expected one of: {sorted(_ASYNC_WRITERS)}'
        )
    return await writer(rows, path, model=model, batch_size=batch_size, **kwargs)
