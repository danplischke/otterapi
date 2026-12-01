"""Client class generation module for OtterAPI.

This module provides utilities for generating a client class that wraps
all API endpoints with configurable base URL, timeout, headers, and
HTTP client injection support.
"""

import ast
from importlib.resources import files

from otterapi.codegen.ast_utils import (
    HTTP_MODULE,
    ImportDict,
    _ann_assign,
    _argument,
    _assign,
    _attr,
    _call,
    _class_def,
    _function_def,
    _name,
    _subscript,
    _union_expr,
    merge_imports,
)
from otterapi.codegen.auth import (
    AuthScheme,
    build_apply_auth_method,
    build_auth_init_args,
    build_auth_init_body,
)
from otterapi.codegen.utils import to_env_var_name

_BASE_API_ERROR_SOURCE = '''\
class BaseAPIError(Exception):
    """Exception raised when an API request fails with an error response.

    This exception provides detailed error information from the API response,
    including the HTTP status code, error message, and full response body.

    Attributes:
        status_code: The HTTP status code of the response.
        response: The httpx2 Response object.
        detail: Parsed error detail from the response body (if available).
        body: Raw response body text.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        response: Response,
        detail: Any | None = None,
        body: str = '',
    ) -> None:
        self.status_code = status_code
        self.response = response
        self.detail = detail
        self.body = body
        super().__init__(message)

    @classmethod
    def from_response(cls, response: Response) -> 'BaseAPIError':
        status_code = response.status_code
        body = response.text
        detail = None
        try:
            json_body = response.json()
            if isinstance(json_body, dict):
                detail = json_body.get('detail', json_body)
            else:
                detail = json_body
        except ValueError:
            detail = body if body else None
        message = f'HTTP {status_code} Error'
        if detail:
            if isinstance(detail, list):
                error_msgs = []
                for err in detail:
                    if isinstance(err, dict):
                        loc = err.get('loc', [])
                        msg = err.get('msg', str(err))
                        loc_str = (
                            ' -> '.join([str(x) for x in loc]) if loc else 'unknown'
                        )
                        error_msgs.append(f'  - {loc_str}: {msg}')
                    else:
                        error_msgs.append(f'  - {err}')
                if error_msgs:
                    message = (
                        f'HTTP {status_code} Validation Error:\\n'
                        + '\\n'.join(error_msgs)
                    )
            else:
                message = f'HTTP {status_code} Error: {detail}'
        error_cls = _resolve_error_class(status_code, cls)
        return error_cls(
            message,
            status_code=status_code,
            response=response,
            detail=detail,
            body=body,
        )

    def __reduce__(self) -> tuple[Any, ...]:
        # The default reduce re-calls ``__init__`` with ``self.args`` only,
        # which the keyword-only arguments reject; rebuild without ``__init__``
        # and restore the attributes from ``__dict__`` instead.
        return (type(self).__new__, (type(self), *self.args), self.__dict__)

    def __str__(self) -> str:
        return self.args[0]

    def __repr__(self) -> str:
        return f'BaseAPIError(status_code={self.status_code}, detail={self.detail!r})'
'''


def generate_api_error_class() -> ast.ClassDef:
    """Generate the BaseAPIError exception class for detailed error handling.

    This generates a base class that can be subclassed by users in client.py
    to customize error handling behavior (e.g., different detail keys).

    Returns:
        AST ClassDef for the BaseAPIError class.
    """
    node = ast.parse(_BASE_API_ERROR_SOURCE).body[0]
    assert isinstance(node, ast.ClassDef)
    return node


# Per-status-code exception hierarchy emitted alongside ``BaseAPIError`` so
# users can ``except NotFoundError`` instead of always inspecting
# ``e.status_code``. Two tier parents (``ClientError`` / ``ServerError``)
# let users catch every 4xx or every 5xx in one ``except``.
_API_ERROR_HIERARCHY_SOURCE = '''\
class ClientError(BaseAPIError):
    """Base class for 4xx HTTP errors."""


class ServerError(BaseAPIError):
    """Base class for 5xx HTTP errors."""


class BadRequestError(ClientError):
    """Raised on HTTP 400."""


class UnauthorizedError(ClientError):
    """Raised on HTTP 401."""


class ForbiddenError(ClientError):
    """Raised on HTTP 403."""


class NotFoundError(ClientError):
    """Raised on HTTP 404."""


class ConflictError(ClientError):
    """Raised on HTTP 409."""


class UnprocessableEntityError(ClientError):
    """Raised on HTTP 422."""


class RateLimitError(ClientError):
    """Raised on HTTP 429."""


class InternalServerError(ServerError):
    """Raised on HTTP 500."""


class BadGatewayError(ServerError):
    """Raised on HTTP 502."""


class ServiceUnavailableError(ServerError):
    """Raised on HTTP 503."""


class GatewayTimeoutError(ServerError):
    """Raised on HTTP 504."""


_STATUS_ERROR_MAP: dict[int, type[BaseAPIError]] = {
    400: BadRequestError,
    401: UnauthorizedError,
    403: ForbiddenError,
    404: NotFoundError,
    409: ConflictError,
    422: UnprocessableEntityError,
    429: RateLimitError,
    500: InternalServerError,
    502: BadGatewayError,
    503: ServiceUnavailableError,
    504: GatewayTimeoutError,
}


def _resolve_error_class(status_code: int, default: type[BaseAPIError]) -> type[BaseAPIError]:
    """Pick the most specific ``BaseAPIError`` subclass for a status code.

    Falls through ``_STATUS_ERROR_MAP`` -> ``ClientError`` (4xx) ->
    ``ServerError`` (5xx) -> ``default`` (typically ``BaseAPIError``).
    """
    explicit = _STATUS_ERROR_MAP.get(status_code)
    if explicit is not None:
        return explicit
    if 400 <= status_code < 500:
        return ClientError
    if 500 <= status_code < 600:
        return ServerError
    return default
'''


def generate_api_error_hierarchy() -> list[ast.stmt]:
    """Emit ``BaseAPIError`` plus the per-status-code subclass hierarchy.

    Returns the full list of statements ready to splice into the generated
    ``_client.py``: BaseAPIError ClassDef, tier parents, specific
    subclasses, the status -> class registry, and the resolver helper used
    by ``BaseAPIError.from_response``.
    """
    return [
        generate_api_error_class(),
        *ast.parse(_API_ERROR_HIERARCHY_SOURCE).body,
    ]


_TYPE_ADAPTER_CACHE_SOURCE = """
_TYPE_ADAPTERS: dict[Any, TypeAdapter[Any]] = {}


def _type_adapter(response_type: Any) -> TypeAdapter[Any]:
    \"\"\"The validator for ``response_type``, built once and then reused.\"\"\"
    try:
        return _TYPE_ADAPTERS[response_type]
    except KeyError:
        adapter = _TYPE_ADAPTERS[response_type] = TypeAdapter(response_type)
        return adapter
    except TypeError:  # unhashable annotation metadata: build it every time
        return TypeAdapter(response_type)
"""


def generate_type_adapter_cache() -> list[ast.stmt]:
    """Emit the module-level ``TypeAdapter`` cache used by ``_parse_response``.

    Building an adapter compiles a pydantic validator, which costs far more
    than validating a typical response, so each response type is built once.
    """
    return ast.parse(_TYPE_ADAPTER_CACHE_SOURCE).body


def generate_base_client_class(
    class_name: str,
    default_base_url: str,
    default_timeout: float = 30.0,
    pydantic_version: int = 2,
    auth_schemes: list[AuthScheme] | None = None,
) -> tuple[ast.ClassDef, ImportDict]:
    """Generate a BaseClient class with only request infrastructure.

    This class contains only the HTTP request plumbing (__init__, _request,
    _request_async). Endpoint implementations live in the module files.

    Args:
        class_name: Name for the generated class (e.g., 'BasePetStoreClient').
        default_base_url: Default base URL from the OpenAPI spec.
        default_timeout: Default request timeout in seconds.
        pydantic_version: Target Pydantic version (1 or 2).  Affects which
            response-unwrapping pattern is emitted in ``_parse_response``.
        auth_schemes: Security schemes from the document, exposed as
            keyword-only constructor parameters and applied by ``_apply_auth``.

    Returns:
        Tuple of (class AST node, required imports).
    """
    auth_schemes = auth_schemes or []
    if pydantic_version == 1:
        imports: ImportDict = {
            HTTP_MODULE: {'Client', 'AsyncClient', 'Response', 'TransportError'},
            'typing': {'Any'},
            'types': {'UnionType', 'TracebackType'},
            'pydantic': {'TypeAdapter'},
            '._retry': {'_backoff_sleep', '_backoff_sleep_async'},
            '._logging': {'log_request', 'log_response'},
            '._serialization': {
                'attach_cookies',
                'serialize_cookies',
                'serialize_headers',
                'serialize_query_params',
            },
        }
    else:
        imports = {
            HTTP_MODULE: {'Client', 'AsyncClient', 'Response', 'TransportError'},
            'typing': {'Any'},
            'types': {'UnionType', 'TracebackType'},
            'pydantic': {'TypeAdapter', 'RootModel'},
            '._retry': {'_backoff_sleep', '_backoff_sleep_async'},
            '._logging': {'log_request', 'log_response'},
            '._serialization': {
                'attach_cookies',
                'serialize_cookies',
                'serialize_headers',
                'serialize_query_params',
            },
        }

    # Build __init__ method
    init_method = _build_init_method(default_base_url, default_timeout, auth_schemes)

    # Build _apply_auth method (None when the document declares no schemes)
    apply_auth_method, auth_imports = build_apply_auth_method(auth_schemes)
    _, auth_init_imports = build_auth_init_body(auth_schemes)
    merge_imports(imports, auth_imports)
    merge_imports(imports, auth_init_imports)

    # Build lifecycle methods
    lifecycle_methods = _build_lifecycle_methods()

    # Build _before_request hook method (pre-send request customization)
    before_request_method = _build_before_request_method()

    # Build _async_before_request hook method (async pre-send customization)
    async_before_request_method = _build_async_before_request_method()

    # Build _request method (sync)
    request_method = _build_request_method(
        is_async=False, has_auth=apply_auth_method is not None
    )

    # Build _request_async method (async)
    async_request_method = _build_request_method(
        is_async=True, has_auth=apply_auth_method is not None
    )

    # Build _request_json method (sync) - request + json parsing
    request_json_method = _build_request_json_method(is_async=False)

    # Build _request_json_async method (async) - request + json parsing
    async_request_json_method = _build_request_json_method(is_async=True)

    # Build _validate_response hook method
    validate_response_method = _build_validate_response_method()

    # Build _parse_response method (sync)
    parse_response_method = _build_parse_response_method(
        is_async=False, pydantic_version=pydantic_version
    )

    # Build _parse_response_async method (async)
    async_parse_response_method = _build_parse_response_method(
        is_async=True, pydantic_version=pydantic_version
    )

    # Build class body
    class_body: list[ast.stmt] = [
        ast.Expr(
            value=ast.Constant(
                value=f"""Base HTTP client with request infrastructure.

This class is regenerated on each code generation run.
To customize, subclass this in client.py.

Endpoint implementations are in the module files (e.g., pet.py, store.py).

Args:
    base_url: Base URL for API requests. Default: {default_base_url}
    timeout: Request timeout in seconds. Default: {default_timeout}
    headers: Default headers to include in all requests.
    http_client: Custom httpx2.Client for sync requests (persisted and reused).
    async_http_client: Custom httpx2.AsyncClient for async requests.
    max_retries: Retry attempts for transient failures (429/5xx/network errors).
        Set to 0 to disable retries. Default: 3.
    retry_statuses: HTTP status codes that trigger a retry.
    backoff_factor: Multiplier for exponential backoff between retries. Default: 0.5.
"""
            )
        ),
        init_method,
        *lifecycle_methods,
        *([apply_auth_method] if apply_auth_method else []),
        before_request_method,
        async_before_request_method,
        request_method,
        async_request_method,
        request_json_method,
        async_request_json_method,
        validate_response_method,
        parse_response_method,
        async_parse_response_method,
    ]

    class_def = _class_def(name=class_name, bases=[], body=class_body)

    return class_def, imports


def _build_init_method(
    default_base_url: str,
    default_timeout: float,
    auth_schemes: list[AuthScheme] | None = None,
) -> ast.FunctionDef:
    """Build the __init__ method for the client class.

    Args:
        default_base_url: Default base URL baked into the signature.
        default_timeout: Default request timeout in seconds.
        auth_schemes: Security schemes to expose as keyword-only credential
            parameters, or None for an API that declares none.
    """
    auth_schemes = auth_schemes or []
    # frozenset({429, 500, 502, 503, 504}) literal
    default_retry_statuses = ast.Call(
        func=_name('frozenset'),
        args=[
            ast.Set(
                elts=[
                    ast.Constant(value=429),
                    ast.Constant(value=500),
                    ast.Constant(value=502),
                    ast.Constant(value=503),
                    ast.Constant(value=504),
                ]
            )
        ],
        keywords=[],
    )

    init_body: list[ast.stmt] = [
        # self.base_url = base_url.rstrip('/')
        _assign(
            _attr('self', 'base_url'),
            _call(_attr(_name('base_url'), 'rstrip'), [ast.Constant(value='/')]),
        ),
        # self.timeout = timeout
        _assign(_attr('self', 'timeout'), _name('timeout')),
        # self.headers = headers or {}
        _assign(
            _attr('self', 'headers'),
            ast.BoolOp(
                op=ast.Or(), values=[_name('headers'), ast.Dict(keys=[], values=[])]
            ),
        ),
        # self.max_retries = max_retries
        _assign(_attr('self', 'max_retries'), _name('max_retries')),
        # self.retry_statuses = retry_statuses
        _assign(_attr('self', 'retry_statuses'), _name('retry_statuses')),
        # self.backoff_factor = backoff_factor
        _assign(_attr('self', 'backoff_factor'), _name('backoff_factor')),
        # self._owns_sync_client = http_client is None
        _assign(
            _attr('self', '_owns_sync_client'),
            ast.Compare(
                left=_name('http_client'),
                ops=[ast.Is()],
                comparators=[ast.Constant(value=None)],
            ),
        ),
        # self._sync_client = http_client or Client()
        _assign(
            _attr('self', '_sync_client'),
            ast.BoolOp(
                op=ast.Or(), values=[_name('http_client'), _call(_name('Client'))]
            ),
        ),
        # self._async_client = async_http_client
        _assign(_attr('self', '_async_client'), _name('async_http_client')),
    ]

    auth_args, auth_defaults = build_auth_init_args(auth_schemes)
    auth_body, _ = build_auth_init_body(auth_schemes)
    init_body.extend(auth_body)

    return _function_def(
        name='__init__',
        args=ast.arguments(
            posonlyargs=[],
            args=[
                _argument('self'),
                _argument('base_url', _name('str')),
                _argument('timeout', _name('float')),
                _argument(
                    'headers',
                    _union_expr(
                        [
                            _subscript(
                                'dict', ast.Tuple(elts=[_name('str'), _name('str')])
                            ),
                            ast.Constant(value=None),
                        ]
                    ),
                ),
                _argument(
                    'http_client',
                    _union_expr([_name('Client'), ast.Constant(value=None)]),
                ),
                _argument(
                    'async_http_client',
                    _union_expr([_name('AsyncClient'), ast.Constant(value=None)]),
                ),
                _argument('max_retries', _name('int')),
                _argument(
                    'retry_statuses',
                    _subscript('frozenset', _name('int')),
                ),
                _argument('backoff_factor', _name('float')),
            ],
            # Credentials are keyword-only: they are optional, and positional
            # order would be dictated by the spec's scheme names.
            kwonlyargs=auth_args,
            kw_defaults=auth_defaults,
            kwarg=None,
            defaults=[
                ast.Constant(value=default_base_url),
                ast.Constant(value=default_timeout),
                ast.Constant(value=None),
                ast.Constant(value=None),
                ast.Constant(value=None),
                ast.Constant(value=3),
                default_retry_statuses,
                ast.Constant(value=0.5),
            ],
        ),
        body=init_body,
        returns=ast.Constant(value=None),
    )


def _context_manager_exit_args() -> list[ast.arg]:
    """Arguments for ``__exit__`` / ``__aexit__``, typed the way typeshed does.

    ``exc_type: Any`` would trip flake8-pyi's PYI036 in downstream projects
    that lint the generated package; the rule wants the exact protocol types
    (or bare ``object``).  The annotations evaluate at runtime -- generated
    modules have no ``from __future__ import annotations`` -- so everything
    used here has to exist on Python 3.11, which ``type[...] | None`` and
    ``TracebackType`` do.
    """
    return [
        _argument(
            'exc_type',
            _union_expr(
                [
                    _subscript('type', _name('BaseException')),
                    ast.Constant(value=None),
                ]
            ),
        ),
        _argument(
            'exc_val',
            _union_expr([_name('BaseException'), ast.Constant(value=None)]),
        ),
        _argument(
            'exc_tb',
            _union_expr([_name('TracebackType'), ast.Constant(value=None)]),
        ),
    ]


def _build_lifecycle_methods() -> list[ast.stmt]:
    """Build close/aclose/__enter__/__exit__/__aenter__/__aexit__ methods."""

    def _simple_method(
        name: str, body: list[ast.stmt], is_async: bool = False
    ) -> ast.stmt:
        return _function_def(
            name=name,
            args=ast.arguments(
                posonlyargs=[],
                args=[_argument('self')],
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=[],
            ),
            body=body,
            returns=ast.Constant(value=None),
            is_async=is_async,
        )

    def _ctx_method(
        name: str,
        body: list[ast.stmt],
        extra_args: list | None = None,
        is_async: bool = False,
    ) -> ast.FunctionDef | ast.AsyncFunctionDef:
        args_list = [_argument('self')] + (extra_args or [])
        return _function_def(
            name=name,
            args=ast.arguments(
                posonlyargs=[],
                args=args_list,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=[],
            ),
            body=body,
            returns=ast.Constant(value=None),
            is_async=is_async,
        )

    # close(self): if self._owns_sync_client: self._sync_client.close()
    close_method = _simple_method(
        'close',
        [
            ast.If(
                test=_attr('self', '_owns_sync_client'),
                body=[ast.Expr(_call(_attr(_attr('self', '_sync_client'), 'close')))],
                orelse=[],
            )
        ],
    )

    # aclose(self): if self._async_client is not None: await self._async_client.aclose()
    aclose_method = _simple_method(
        'aclose',
        [
            ast.If(
                test=ast.Compare(
                    left=_attr('self', '_async_client'),
                    ops=[ast.IsNot()],
                    comparators=[ast.Constant(value=None)],
                ),
                body=[
                    ast.Expr(
                        ast.Await(
                            _call(_attr(_attr('self', '_async_client'), 'aclose'))
                        )
                    )
                ],
                orelse=[],
            )
        ],
        is_async=True,
    )

    # __enter__(self): return self  (no return annotation — inferred from body)
    enter_method = _ctx_method('__enter__', [ast.Return(_name('self'))])
    enter_method.returns = None

    # __exit__(self, exc_type, exc_val, exc_tb): self.close()
    exit_method = _ctx_method(
        '__exit__',
        [ast.Expr(_call(_attr('self', 'close')))],
        extra_args=_context_manager_exit_args(),
    )

    # __aenter__(self): return self  (no return annotation — inferred from body)
    aenter_method = _ctx_method(
        '__aenter__', [ast.Return(_name('self'))], is_async=True
    )
    aenter_method.returns = None

    # __aexit__(self, exc_type, exc_val, exc_tb): await self.aclose()
    aexit_method = _ctx_method(
        '__aexit__',
        [ast.Expr(ast.Await(_call(_attr('self', 'aclose'))))],
        extra_args=_context_manager_exit_args(),
        is_async=True,
    )

    return [
        close_method,
        aclose_method,
        enter_method,
        exit_method,
        aenter_method,
        aexit_method,
    ]


def _build_validate_response_method() -> ast.FunctionDef:
    """Build the _validate_response hook method.

    This method is called after parsing but before returning the response.
    Users can override this in their client.py to add custom validation,
    such as checking for API-level errors in wrapper objects.
    """
    args = ast.arguments(
        posonlyargs=[],
        args=[
            _argument('self'),
            _argument('response', _name('Response')),
            _argument('validated', _name('Any')),
        ],
        kwonlyargs=[],
        kw_defaults=[],
        kwarg=None,
        defaults=[],
    )

    # Build docstring
    docstring = """Validate the parsed response before returning.

        Override this method to add custom validation logic, such as
        checking for API-level errors in wrapper objects.

        This hook is called after Pydantic validation but before unwrapping
        RootModel responses.

        Args:
            response: The raw httpx2 Response object.
            validated: The parsed and validated Pydantic model.

        Raises:
            APIError: If validation fails (or any other exception).

        Example:
            def _validate_response(self, response, validated):
                # Check for API-level errors in wrapper objects
                if hasattr(validated, 'error') and validated.error is not None:
                    raise APIError(
                        status_code=response.status_code,
                        response=response,
                        detail=validated.error,
                    )
        """

    # The docstring is the whole body: a trailing ``pass`` next to it is
    # PIE790 in the user's tree.
    body: list[ast.stmt] = [ast.Expr(value=ast.Constant(value=docstring))]

    return _function_def(
        name='_validate_response',
        args=args,
        body=body,
        returns=ast.Constant(value=None),
    )


def _build_before_request_method() -> ast.FunctionDef:
    """Build the ``_before_request`` hook method.

    Called just before each HTTP request is sent (sync and async), on every
    attempt including retries. Subclasses override it to modify the outgoing
    request or perform side effects.
    """
    args = ast.arguments(
        posonlyargs=[],
        args=[
            _argument('self'),
            _argument('request', _name('dict')),
        ],
        kwonlyargs=[],
        kw_defaults=[],
        kwarg=None,
        defaults=[],
    )

    docstring = """Hook called just before each HTTP request is sent.

        Override this method to modify the outgoing request (add headers,
        tweak params, refresh an auth token, rewrite the URL) or to perform
        side effects (logging, metrics, tracing). It runs on every attempt,
        including retries.

        The ``request`` mapping holds the keyword arguments passed to
        ``httpx2.Client.build_request`` / ``httpx2.AsyncClient.build_request``:
        ``method``, ``url``, ``params``, ``headers``, ``json``, ``data``,
        ``files``, ``content`` and ``timeout``, plus ``cookies`` (the
        operation's cookie parameters, appended to the ``Cookie`` header after
        the client's cookie jar).

        Mutate ``request`` in place and/or return the mapping to use. Returning
        ``None`` keeps the (possibly mutated) original. To override the HTTP
        client itself, reassign ``self._sync_client`` / ``self._async_client``
        here.

        Args:
            request: Mutable mapping of httpx2 request keyword arguments.

        Returns:
            The request mapping to send (or None to use the original).

        Set headers with ``set_header`` rather than ``request['headers'][name]``:
        it replaces the header under whatever case it is already spelt in, so a
        default ``authorization`` header is not sent alongside the new one.

        Example:
            from ._serialization import set_header

            def _before_request(self, request):
                set_header(request['headers'], 'Authorization', f'Bearer {self.token()}')
                return request
        """

    body: list[ast.stmt] = [
        ast.Expr(value=ast.Constant(value=docstring)),
        ast.Return(value=_name('request')),
    ]

    return _function_def(
        name='_before_request', args=args, body=body, returns=_name('dict')
    )


def _build_async_before_request_method() -> ast.AsyncFunctionDef:
    """Build the ``_async_before_request`` hook method.

    Awaited just before each async HTTP request is sent, on every attempt
    including retries. Defaults to delegating to the synchronous
    ``_before_request`` hook so a single sync override applies to both sync and
    async requests. Subclasses override this when the hook needs to ``await``
    (e.g. refresh an OAuth token) or mutate the async client.
    """
    args = ast.arguments(
        posonlyargs=[],
        args=[
            _argument('self'),
            _argument('request', _name('dict')),
        ],
        kwonlyargs=[],
        kw_defaults=[],
        kwarg=None,
        defaults=[],
    )

    docstring = """Async hook called just before each async HTTP request is sent.

        This is the asynchronous counterpart of ``_before_request``. It is
        awaited on every async attempt, including retries. By default it
        delegates to ``_before_request``, so overriding only the synchronous
        hook customizes both sync and async requests.

        Override this method (instead of ``_before_request``) when the hook must
        ``await`` something — for example refreshing an OAuth token, reading
        from an async cache, or awaiting a rate limiter. To override the HTTP
        client itself, reassign ``self._async_client`` here.

        The ``request`` mapping holds the keyword arguments passed to
        ``httpx2.AsyncClient.build_request``: ``method``, ``url``, ``params``,
        ``headers``, ``json``, ``data``, ``files``, ``content`` and ``timeout``,
        plus ``cookies`` (the operation's cookie parameters).

        Mutate ``request`` in place and/or return the mapping to use. Returning
        ``None`` keeps the (possibly mutated) original.

        Args:
            request: Mutable mapping of httpx2 request keyword arguments.

        Returns:
            The request mapping to send (or None to use the original).

        Example:
            from ._serialization import set_header

            async def _async_before_request(self, request):
                token = await self.refresh_token()
                set_header(request['headers'], 'Authorization', f'Bearer {token}')
                return request
        """

    body: list[ast.stmt] = [
        ast.Expr(value=ast.Constant(value=docstring)),
        ast.Return(
            value=_call(_attr('self', '_before_request'), args=[_name('request')])
        ),
    ]

    return _function_def(
        name='_async_before_request',
        args=args,
        body=body,
        returns=_name('dict'),
        is_async=True,
    )


def _build_parse_response_method(
    is_async: bool,
    pydantic_version: int = 2,
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Build the _parse_response or _parse_response_async method.

    This method handles JSON parsing and Pydantic validation of responses.

    Args:
        is_async: Whether to generate the async variant.
        pydantic_version: Target Pydantic version (1 or 2).  For v2, the method
            emits an ``isinstance(validated, RootModel)`` check and returns
            ``validated.root``.  For v1, RootModel does not exist; instead the
            method checks ``hasattr(validated, '__root__')`` and returns
            ``validated.__root__``.
    """
    method_name = '_parse_response_async' if is_async else '_parse_response'

    # T = TypeVar('T') is module-level, we reference it here
    args = ast.arguments(
        posonlyargs=[],
        args=[
            _argument('self'),
            _argument('response', _name('Response')),
            _argument(
                'response_type',
                _union_expr([_name('type'), _name('UnionType')]),
            ),
        ],
        kwonlyargs=[],
        kw_defaults=[],
        kwarg=None,
        defaults=[],
    )

    # Common statements: validate the raw JSON bytes with a cached adapter,
    # then call the hook.
    common: list[ast.stmt] = [
        # validated: Any = _type_adapter(response_type).validate_json(
        #     response.content
        # )
        #
        # Annotated because ``response_type`` is only known at runtime, so
        # pydantic's mypy plugin cannot infer what the adapter produces and
        # asks the user's own type-check for an annotation here.
        _ann_assign(
            _name('validated'),
            _name('Any'),
            _call(
                func=_attr(
                    _call(
                        func=_name('_type_adapter'),
                        args=[_name('response_type')],
                    ),
                    'validate_json',
                ),
                args=[_attr('response', 'content')],
            ),
        ),
        # self._validate_response(response, validated)
        ast.Expr(
            value=_call(
                func=_attr('self', '_validate_response'),
                args=[_name('response'), _name('validated')],
            )
        ),
    ]

    if pydantic_version == 1:
        # Pydantic v1: RootModel does not exist; use hasattr(validated, '__root__')
        # if hasattr(validated, '__root__'): return validated.__root__
        unwrap_stmt = ast.If(
            test=_call(
                func=_name('hasattr'),
                args=[_name('validated'), ast.Constant(value='__root__')],
            ),
            body=[ast.Return(value=_attr('validated', '__root__'))],
            orelse=[],
        )
    else:
        # Pydantic v2: if isinstance(validated, RootModel): return validated.root
        unwrap_stmt = ast.If(
            test=_call(
                func=_name('isinstance'),
                args=[_name('validated'), _name('RootModel')],
            ),
            body=[ast.Return(value=_attr('validated', 'root'))],
            orelse=[],
        )

    body: list[ast.stmt] = [
        *common,
        unwrap_stmt,
        # return validated
        ast.Return(value=_name('validated')),
    ]

    if is_async:
        return _function_def(
            name=method_name, args=args, body=body, returns=_name('Any'), is_async=True
        )
    else:
        return _function_def(
            name=method_name, args=args, body=body, returns=_name('Any')
        )


def _request_method_args() -> ast.arguments:
    """Shared ``(self, method, path, *, params, headers, cookies, ...)`` signature."""
    kwonlyargs = [
        _argument('params', _union_expr([_name('dict'), ast.Constant(value=None)])),
        _argument('headers', _union_expr([_name('dict'), ast.Constant(value=None)])),
        _argument('cookies', _union_expr([_name('dict'), ast.Constant(value=None)])),
        _argument('json', _union_expr([_name('Any'), ast.Constant(value=None)])),
        _argument('data', _union_expr([_name('Any'), ast.Constant(value=None)])),
        _argument('files', _union_expr([_name('Any'), ast.Constant(value=None)])),
        _argument('content', _union_expr([_name('Any'), ast.Constant(value=None)])),
        _argument('timeout', _union_expr([_name('float'), ast.Constant(value=None)])),
        _argument(
            'param_styles', _union_expr([_name('dict'), ast.Constant(value=None)])
        ),
    ]
    return ast.arguments(
        posonlyargs=[],
        args=[
            _argument('self'),
            _argument('method', _name('str')),
            _argument('path', _name('str')),
        ],
        kwonlyargs=kwonlyargs,
        kw_defaults=[ast.Constant(value=None) for _ in kwonlyargs],
        kwarg=None,
        defaults=[],
    )


def _build_request_json_method(
    is_async: bool,
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Build the _request_json or _request_json_async method.

    This method combines _request and .json() parsing for convenience.
    """
    method_name = '_request_json_async' if is_async else '_request_json'
    request_method = '_request_async' if is_async else '_request'
    args = _request_method_args()

    # Build the request call with all parameters
    request_call: ast.expr = _call(
        func=_attr('self', request_method),
        args=[_name('method'), _name('path')],
        keywords=[
            ast.keyword(arg=kw.arg, value=_name(kw.arg)) for kw in args.kwonlyargs
        ],
    )

    if is_async:
        request_call = ast.Await(value=request_call)

    # response = self._request(...) or await self._request_async(...)
    # return response.json()
    body: list[ast.stmt] = [
        _assign(_name('response'), request_call),
        ast.Return(value=_call(func=_attr('response', 'json'))),
    ]

    if is_async:
        return _function_def(
            name=method_name, args=args, body=body, returns=_name('Any'), is_async=True
        )
    return _function_def(name=method_name, args=args, body=body, returns=_name('Any'))


def _build_request_method(
    is_async: bool, has_auth: bool = False
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    """Build the internal _request or _request_async method.

    Args:
        is_async: Whether to build the async variant.
        has_auth: Whether the client has an ``_apply_auth`` method to call.
    """
    method_name = '_request_async' if is_async else '_request'
    args = _request_method_args()

    # Build URL: f"{self.base_url}{path}"
    url_expr = ast.JoinedStr(
        values=[
            ast.FormattedValue(value=_attr('self', 'base_url'), conversion=-1),
            ast.FormattedValue(value=_name('path'), conversion=-1),
        ]
    )

    # merged_headers = {**self.headers, **(headers or {})}
    merged_headers = ast.Dict(
        keys=[None, None],
        values=[
            _attr('self', 'headers'),
            ast.BoolOp(
                op=ast.Or(),
                values=[_name('headers'), ast.Dict(keys=[], values=[])],
            ),
        ],
    )

    # actual_timeout = timeout if timeout is not None else self.timeout
    timeout_expr = ast.IfExp(
        test=ast.Compare(
            left=_name('timeout'),
            ops=[ast.IsNot()],
            comparators=[ast.Constant(value=None)],
        ),
        body=_name('timeout'),
        orelse=_attr('self', 'timeout'),
    )

    body = _build_request_body(
        url_expr,
        merged_headers,
        timeout_expr,
        is_async=is_async,
        has_auth=has_auth,
    )
    if is_async:
        return _function_def(
            name=method_name,
            args=args,
            body=body,
            returns=_name('Response'),
            is_async=True,
        )
    return _function_def(
        name=method_name, args=args, body=body, returns=_name('Response')
    )


def _build_apply_auth_call(has_auth: bool) -> list[ast.stmt]:
    """Build ``self._apply_auth(request)``, or nothing when there is no auth.

    Runs before ``_before_request`` so a user hook can still override or
    refresh the credential the generated method just set.
    """
    if not has_auth:
        return []
    return [ast.Expr(_call(_attr('self', '_apply_auth'), args=[_name('request')]))]


def _build_wire_format_stmts() -> list[ast.stmt]:
    """Build the statements that render ``request`` into its wire form.

    Generates::

        request['params'] = serialize_query_params(request.get('params'), param_styles)
        request['headers'] = serialize_headers(request.get('headers'), param_styles)
        _cookie_header = serialize_cookies(request.pop('cookies', None), param_styles)

    These run *after* ``_before_request`` so the hook still sees (and can
    mutate) plain dicts, while anything it adds is serialized too. The cookie
    header is attached to the built request (see ``_build_send_request_stmt``)
    so httpx still adds the client's cookie-jar cookies.
    """

    def _request_item(key: str) -> ast.expr:
        return ast.Subscript(
            value=_name('request'),
            slice=ast.Constant(value=key),
            ctx=ast.Store(),
        )

    def _request_get(key: str) -> ast.expr:
        return _call(_attr('request', 'get'), args=[ast.Constant(value=key)])

    return [
        _assign(
            _request_item('params'),
            _call(
                _name('serialize_query_params'),
                args=[_request_get('params'), _name('param_styles')],
            ),
        ),
        _assign(
            _request_item('headers'),
            _call(
                _name('serialize_headers'),
                args=[_request_get('headers'), _name('param_styles')],
            ),
        ),
        _assign(
            _name('_cookie_header'),
            _call(
                _name('serialize_cookies'),
                args=[
                    _call(
                        _attr('request', 'pop'),
                        args=[ast.Constant(value='cookies'), ast.Constant(value=None)],
                    ),
                    _name('param_styles'),
                ],
            ),
        ),
    ]


def _build_request_dict(
    url_expr: ast.expr, merged_headers: ast.expr, timeout_expr: ast.expr
) -> ast.Dict:
    """Build the mutable request-kwargs dict passed through ``_before_request``.

    Keys match ``httpx2.Client.request`` parameters so the dict can be splatted
    with ``**request`` into the send call.  ``cookies`` is popped and merged
    into ``headers['Cookie']`` by ``_build_wire_format_stmts`` after hooks run.
    """
    return ast.Dict(
        keys=[
            ast.Constant(value='method'),
            ast.Constant(value='url'),
            ast.Constant(value='params'),
            ast.Constant(value='headers'),
            ast.Constant(value='cookies'),
            ast.Constant(value='json'),
            ast.Constant(value='data'),
            ast.Constant(value='files'),
            ast.Constant(value='content'),
            ast.Constant(value='timeout'),
        ],
        values=[
            _name('method'),
            url_expr,
            _name('params'),
            merged_headers,
            _name('cookies'),
            _name('json'),
            _name('data'),
            _name('files'),
            _name('content'),
            timeout_expr,
        ],
    )


def _build_before_request_call(*, is_async: bool) -> ast.stmt:
    """Build ``request = [await] self._[async_]before_request(request) or request``."""
    hook_name = '_async_before_request' if is_async else '_before_request'
    hook_call: ast.expr = _call(_attr('self', hook_name), args=[_name('request')])
    if is_async:
        hook_call = ast.Await(value=hook_call)
    return _assign(
        _name('request'),
        ast.BoolOp(op=ast.Or(), values=[hook_call, _name('request')]),
    )


def _build_retry_check(backoff_fn: str, is_async: bool) -> ast.If:
    """Build: if response.is_error: <retry-or-raise>."""
    backoff_call = _call(
        _name(backoff_fn),
        args=[
            _name('attempt'),
            _attr('self', 'backoff_factor'),
            _name('response'),
        ],
    )
    if is_async:
        backoff_stmt = ast.Expr(ast.Await(backoff_call))
    else:
        backoff_stmt = ast.Expr(backoff_call)

    # attempt < self.max_retries and response.status_code in self.retry_statuses
    should_retry = ast.BoolOp(
        op=ast.And(),
        values=[
            ast.Compare(
                left=_name('attempt'),
                ops=[ast.Lt()],
                comparators=[_attr('self', 'max_retries')],
            ),
            ast.Compare(
                left=_attr('response', 'status_code'),
                ops=[ast.In()],
                comparators=[_attr('self', 'retry_statuses')],
            ),
        ],
    )

    return ast.If(
        test=_attr('response', 'is_error'),
        body=[
            ast.If(
                test=should_retry,
                body=[backoff_stmt, ast.Continue()],
                orelse=[
                    ast.Raise(
                        exc=_call(
                            _attr(_name('APIError'), 'from_response'),
                            args=[_name('response')],
                        )
                    )
                ],
            )
        ],
        orelse=[],
    )


def _build_transport_handler(backoff_fn: str, is_async: bool) -> ast.ExceptHandler:
    """Build: except TransportError: retry or re-raise."""
    backoff_call = _call(
        _name(backoff_fn),
        args=[
            _name('attempt'),
            _attr('self', 'backoff_factor'),
            ast.Constant(value=None),
        ],
    )
    if is_async:
        backoff_stmt = ast.Expr(ast.Await(backoff_call))
    else:
        backoff_stmt = ast.Expr(backoff_call)

    return ast.ExceptHandler(
        type=_name('TransportError'),
        name=None,
        body=[
            ast.If(
                test=ast.Compare(
                    left=_name('attempt'),
                    ops=[ast.Lt()],
                    comparators=[_attr('self', 'max_retries')],
                ),
                body=[backoff_stmt, ast.Continue()],
                orelse=[ast.Raise()],
            )
        ],
    )


#: Module-level name in ``_client.py`` holding the extra header / query names
#: (the auth schemes' own) that request logging redacts.
LOG_REDACT_NAME = '_LOG_REDACT'


def _log_request_stmt() -> ast.stmt:
    """``_started = log_request(request, _LOG_REDACT)``."""
    return _assign(
        _name('_started'),
        _call(_name('log_request'), args=[_name('request'), _name(LOG_REDACT_NAME)]),
    )


def _log_response_stmt() -> ast.stmt:
    """``log_response(response, _started, _LOG_REDACT)``."""
    return ast.Expr(
        _call(
            _name('log_response'),
            args=[_name('response'), _name('_started'), _name(LOG_REDACT_NAME)],
        )
    )


def _unreachable_retry_raise() -> ast.stmt:
    """A ``raise`` after the retry loop that the loop never actually reaches.

    The final attempt always returns or raises, but a type checker cannot prove
    that, so it flags the ``-> Response`` method as possibly falling off the end.
    This makes the exhausted-loop path explicit (and impossible).
    """
    return ast.Raise(
        exc=_call(
            _name('RuntimeError'),
            args=[ast.Constant(value='retry loop exhausted without returning')],
        ),
        cause=None,
    )


def _send_built_request(client_expr: ast.expr) -> ast.expr:
    """``client.send(attach_cookies(client.build_request(**request), _cookie_header))``.

    Equivalent to ``client.request(**request)``, except that cookie
    parameters are appended *after* httpx has added the client's cookie-jar
    cookies; an explicit ``Cookie`` header up front would make httpx skip the
    jar.
    """
    built = _call(
        _attr(client_expr, 'build_request'),
        keywords=[ast.keyword(arg=None, value=_name('request'))],
    )
    return _call(
        _attr(client_expr, 'send'),
        args=[_call(_name('attach_cookies'), args=[built, _name('_cookie_header')])],
    )


def _build_send_request_stmt(*, is_async: bool) -> ast.stmt:
    """Build the sync or async httpx request dispatch statement."""
    if not is_async:
        return _assign(
            _name('response'),
            _send_built_request(_attr('self', '_sync_client')),
        )

    def _async_request_call(client_expr: ast.expr) -> ast.stmt:
        return _assign(
            _name('response'),
            ast.Await(value=_send_built_request(client_expr)),
        )

    # Uses self._async_client when the caller provided one (e.g. a MockTransport
    # in tests), otherwise creates a per-call AsyncClient to avoid event-loop
    # binding issues when coroutines are dispatched via run_sync / run_concurrently.
    async_with_stmt = ast.AsyncWith(
        items=[
            ast.withitem(
                context_expr=_call(_name('AsyncClient')),
                optional_vars=ast.Name(id='_owned_ac', ctx=ast.Store()),
            )
        ],
        body=[_async_request_call(_name('_owned_ac'))],
    )
    return ast.If(
        test=ast.Compare(
            left=_attr('self', '_async_client'),
            ops=[ast.IsNot()],
            comparators=[ast.Constant(value=None)],
        ),
        body=[_async_request_call(_attr('self', '_async_client'))],
        orelse=[async_with_stmt],
    )


def _build_request_body(
    url_expr: ast.expr,
    merged_headers: ast.expr,
    timeout_expr: ast.expr,
    *,
    is_async: bool,
    has_auth: bool = False,
) -> list[ast.stmt]:
    """Build the sync or async ``_request`` retry-loop body."""
    backoff_fn = '_backoff_sleep_async' if is_async else '_backoff_sleep'
    try_body = [
        _assign(
            _name('request'),
            _build_request_dict(url_expr, merged_headers, timeout_expr),
        ),
        *_build_apply_auth_call(has_auth),
        _build_before_request_call(is_async=is_async),
        *_build_wire_format_stmts(),
        _log_request_stmt(),
        _build_send_request_stmt(is_async=is_async),
        _log_response_stmt(),
        _build_retry_check(backoff_fn, is_async=is_async),
        ast.Return(value=_name('response')),
    ]

    for_loop = ast.For(
        target=ast.Name(id='attempt', ctx=ast.Store()),
        iter=_call(
            _name('range'),
            [
                ast.BinOp(
                    left=_attr('self', 'max_retries'),
                    op=ast.Add(),
                    right=ast.Constant(value=1),
                )
            ],
        ),
        body=[
            ast.Try(
                body=try_body,
                handlers=[_build_transport_handler(backoff_fn, is_async=is_async)],
                orelse=[],
                finalbody=[],
            )
        ],
        orelse=[],
    )

    return [for_loop, _unreachable_retry_raise()]


def log_env_var_name(client_name: str) -> str:
    """``PetStoreClient`` -> ``PET_STORE_LOG``: the variable that turns logging on."""
    stem = client_name.removesuffix('Client') or 'API'
    cleaned = to_env_var_name(stem, default='API')
    if cleaned[0].isdigit():
        cleaned = f'API_{cleaned}'
    return f'{cleaned}_LOG'


def build_logging_setup(
    client_name: str, auth_schemes: list[AuthScheme] | None
) -> tuple[list[ast.stmt], ImportDict]:
    """Module-level ``_client.py`` statements for request logging.

    ``_LOG_REDACT`` lists the auth schemes' own header / query / cookie names
    (lower case) so their values never reach the log, and the environment
    variable named after the client turns logging on.
    """
    redact = sorted(
        {scheme.wire_name.lower() for scheme in auth_schemes or [] if scheme.wire_name}
    )
    stmts: list[ast.stmt] = [
        ast.AnnAssign(
            target=_name(LOG_REDACT_NAME),
            annotation=_subscript('frozenset', _name('str')),
            value=_call(
                _name('frozenset'),
                args=[ast.Tuple(elts=[ast.Constant(value=n) for n in redact])]
                if redact
                else [],
            ),
            simple=1,
        ),
        ast.Expr(
            _call(
                _name('configure_from_env'),
                args=[ast.Constant(value=log_env_var_name(client_name))],
            )
        ),
    ]
    return stmts, {'._logging': {'configure_from_env'}}


def generate_client_stub(
    class_name: str,
    base_class_name: str,
    module_name: str = '_client',
) -> str:
    """Generate the user-customizable client.py stub content."""
    template = (
        files('otterapi.codegen.runtime')
        .joinpath('_client_stub.py.tpl')
        .read_text('utf-8')
    )
    all_names = sorted([class_name, 'Client', 'APIError', 'Error'])
    all_repr = '[' + ', '.join(f'"{n}"' for n in all_names) + ']'
    # The base class name is derived from the spec's title, so which of the two
    # imported names sorts first is only known here.  Emitting them in isort
    # order keeps the stub free of I001 in the user's tree.
    stub_imports = ', '.join(sorted([base_class_name, 'BaseAPIError'], key=str.lower))
    return (
        template.replace('__CLASS_NAME__', class_name)
        .replace('__BASE_CLASS_NAME__', base_class_name)
        .replace('__MODULE_NAME__', module_name)
        .replace('__STUB_IMPORTS__', stub_imports)
        .replace('__ALL__', all_repr)
    )
