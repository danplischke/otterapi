# vulture whitelist — symbols that are "used" by framework magic, not by direct call.
# Keep each entry to the narrowest scope and document why it's here.
#
# Format: bare name for module-level symbols, _.name for class members.

_ = lambda *args, **kwargs: None  # noqa: E731

# ---------------------------------------------------------------------------
# CLI entry points  (registered by @app.command() / @<group>.command())
# ---------------------------------------------------------------------------
main  # otterapi/cli.py — click command
init  # otterapi/cli.py — click command
validate  # otterapi/cli.py — click command

# ---------------------------------------------------------------------------
# Pydantic field validators  (called by pydantic, not by application code)
# ---------------------------------------------------------------------------

# config.py
_.normalize_style
_.normalize_default_style
_.normalize_strategy
_.normalize_module_map_before
_.validate_source
_.validate_output
_.validate_filename
_.validate_documents
_._compiles
_.POLARS  # DataFrameLibrary member, looked up by value
_._validate_client_options
_._enforce_known_fields
_._ignore_siblings  # v3.py Reference: drop keys next to $ref (OAS 3.0.3)
_._identifiers
_._has_version_group

# config.py — pydantic Field(...) declarations assigned to class-level names;
# pydantic accesses them via model.__fields__, not direct name lookup.
format_output
validate_output
create_py_typed

# v2.py
_.validate_path_required
_.validate_and_convert_responses
_.validate_and_convert_paths

# v3_2.py — coerces invalid Parameter.style values to None instead of raising
_._coerce_style
# v3_2.py — security scheme type check, callback x-* filter, additionalOperations
_._matches_scheme
_._drop_extensions
_._no_fixed_methods

# ---------------------------------------------------------------------------
# ast.NodeVisitor hooks  (dispatched by node type, never called by name)
# ---------------------------------------------------------------------------

# ast_utils.py — _ReferenceCollector
_.visit_AnnAssign

# ---------------------------------------------------------------------------
# Enum members  (accessed as EnumClass.MEMBER, not by bare name)
# ---------------------------------------------------------------------------

# v2.py — SchemeType
_.HTTPS
_.WS
_.WSS

# v2.py — PrimitiveType
_.STRING
_.NUMBER
_.INTEGER
_.BOOLEAN

# v3.py / v3_1.py / v3_2.py — Type enum
_.boolean
_.integer
_.number

# v3.py / v3_2.py — ParameterLocation enum
_.query
_.querystring
_.cookie

# v3.py / v3_1.py — ParameterStyle enum
_.matrix
_.spaceDelimited
_.pipeDelimited
_.deepObject

# v3_1.py extras
_.prefixItems
_.patternProperties
_.pathItems

# ---------------------------------------------------------------------------
# Pydantic model fields with Literal annotations
# (vulture sees the class-level assignment but not the runtime field access)
# ---------------------------------------------------------------------------

# v2.py OAuth2 security models and Swagger root
_.flow
_.swagger

# v3_2.py (shared by 3.1 and 3.2) — fields declared so strict parsing accepts
# valid documents; codegen does not read them.
_.identifier
_.contains
_.propertyNames
_.contentMediaType
_.contentEncoding
_.if_
_.then
_.else_
_.dependentSchemas
# JSON Schema 2020-12 keywords
_.id_
_.schema_dialect
_.anchor
_.dynamicAnchor
_.dynamicRef
_.vocabulary
_.comment
_.defs
_.maxContains
_.minContains
_.dependentRequired
_.unevaluatedItems
_.contentSchema
# OpenAPI 3.2 additions
_.defaultMapping
_.nodeType
_.dataValue
_.serializedValue
_.deviceAuthorizationUrl
_.oauth2MetadataUrl
_.mediaTypes
_.itemSchema
_.prefixEncoding
_.itemEncoding

# ---------------------------------------------------------------------------
# Runtime template files (otterapi/codegen/runtime/)
# These files are copied verbatim into generated client packages.
# They are not imported by the library itself — their symbols are only used
# in user-generated code at runtime.
# ---------------------------------------------------------------------------
export_async

# _pagination.py — offset/cursor/page paginate_*/iterate_* helpers (sync + async)
# emitted into generated packages; never called by the library itself.
paginate_offset
paginate_offset_async
iterate_offset
iterate_offset_async
paginate_cursor
paginate_cursor_async
iterate_cursor
iterate_cursor_async
paginate_page
paginate_page_async
iterate_page
iterate_page_async
# body pagination and page objects
merge_body_fields
last_item_value

# _logging.py / _raw_response.py — used by generated _client.py and endpoints
configure_from_env
log_request
log_response
RawResponse
AsyncRawResponse

# _concurrency.py — called by generated package consumers
run_sync
run_concurrently
run_concurrently_async
_._repr_html_

# _retry.py — called from generated _client.py via ._retry import
_backoff_sleep
_backoff_sleep_async

# _pagination.py — _progress_context used internally, always called
_.close  # tqdm bar

# ---------------------------------------------------------------------------
# Golden fixture files (otterapi/tests/fixtures/golden/)
# Generated pydantic model fields — accessed as instance attributes, not
# by bare name.
# ---------------------------------------------------------------------------
_.kind
_.bark
_.meow

# ---------------------------------------------------------------------------
# Public API methods on exported classes
# (used by library consumers, not by internal code)
# ---------------------------------------------------------------------------

# SchemaResolver — exported from otterapi.codegen
_.resolve_reference
_.get_all_schemas

# TypeRegistry — exported from otterapi and otterapi.codegen
_.register

# ResponseInfo — exported from otterapi.codegen
# is_text is the complement of is_json/is_binary; included for completeness
_.is_text

# TypeInfo dataclass field — exposed to users who iterate TypeRegistry
_.is_generated

# ---------------------------------------------------------------------------
# Test internals
# ---------------------------------------------------------------------------

# MagicMock.return_value setter — the value is consumed by the code under
# test, not read back in the test body.
_.return_value

# Dataclass / pydantic model fields used in test fixtures
_.created_at

# Context-manager __exit__ / __aexit__ parameters — intentionally unused;
# the signatures are mandated by the protocol.
exc_type
exc_val
exc_tb
