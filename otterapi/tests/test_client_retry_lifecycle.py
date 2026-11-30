"""Tests for retry loop and lifecycle methods in the generated base client.

Uses the same constraints golden-fixture spec as test_per_status_errors.py
to generate a real client once, then exercises retry and context-manager behaviour.
"""

from __future__ import annotations

import asyncio
from inspect import signature
from pathlib import Path
from types import TracebackType
from typing import Annotated, get_type_hints
from unittest.mock import patch

import httpx2
import pytest

from otterapi.tests.helpers import GOLDEN, generate, import_fresh

SPEC = GOLDEN / 'constraints' / 'spec.yaml'


def _generate(target: Path) -> None:
    generate(SPEC, target, base_url='https://example.test')


@pytest.fixture(scope='module')
def retry_pkg(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('retry_lifecycle')
    pkg = 'retry_lifecycle_pkg'
    _generate(tmp_path / pkg)
    return import_fresh(tmp_path, pkg)


class TestRetryBehavior:
    def test_no_retry_on_max_retries_0(self, retry_pkg):
        Client = retry_pkg.Client
        calls = 0

        def handler(request):
            nonlocal calls
            calls += 1
            return httpx2.Response(503, json={'detail': 'unavailable'})

        with httpx2.Client(transport=httpx2.MockTransport(handler)) as http:
            client = Client(http_client=http, max_retries=0)
            with patch.object(retry_pkg._client, '_backoff_sleep'):
                with pytest.raises(Exception):
                    retry_pkg.list_users(client=client)
        assert calls == 1

    def test_retries_on_retriable_status(self, retry_pkg):
        Client = retry_pkg.Client
        calls = 0

        def handler(request):
            nonlocal calls
            calls += 1
            if calls < 3:
                return httpx2.Response(503, json={'detail': 'unavailable'})
            return httpx2.Response(200, json=[])

        with httpx2.Client(transport=httpx2.MockTransport(handler)) as http:
            client = Client(http_client=http, max_retries=3)
            with patch.object(retry_pkg._client, '_backoff_sleep'):
                retry_pkg.list_users(client=client)
        assert calls == 3

    def test_raises_after_exhausting_retries(self, retry_pkg):
        Client = retry_pkg.Client
        calls = 0

        def handler(request):
            nonlocal calls
            calls += 1
            return httpx2.Response(503, json={'detail': 'always down'})

        with httpx2.Client(transport=httpx2.MockTransport(handler)) as http:
            client = Client(http_client=http, max_retries=2)
            with patch.object(retry_pkg._client, '_backoff_sleep'):
                with pytest.raises(Exception):
                    retry_pkg.list_users(client=client)
        # 1 initial attempt + 2 retries = 3 total
        assert calls == 3

    def test_no_retry_on_non_retriable_status(self, retry_pkg):
        Client = retry_pkg.Client
        calls = 0

        def handler(request):
            nonlocal calls
            calls += 1
            return httpx2.Response(404, json={'detail': 'not found'})

        with httpx2.Client(transport=httpx2.MockTransport(handler)) as http:
            client = Client(http_client=http, max_retries=3)
            with pytest.raises(Exception):
                retry_pkg.list_users(client=client)
        assert calls == 1

    def test_custom_retry_statuses(self, retry_pkg):
        Client = retry_pkg.Client
        calls = 0

        def handler(request):
            nonlocal calls
            calls += 1
            return httpx2.Response(404, json={'detail': 'nope'})

        with httpx2.Client(transport=httpx2.MockTransport(handler)) as http:
            client = Client(
                http_client=http, max_retries=2, retry_statuses=frozenset({404})
            )
            with patch.object(retry_pkg._client, '_backoff_sleep'):
                with pytest.raises(Exception):
                    retry_pkg.list_users(client=client)
        assert calls == 3


class TestLifecycle:
    def test_sync_context_manager_closes_client(self, retry_pkg):
        Client = retry_pkg.Client
        client = Client()
        assert not client._sync_client.is_closed
        with client:
            pass
        assert client._sync_client.is_closed

    def test_close_no_op_for_external_client(self, retry_pkg):
        Client = retry_pkg.Client
        http = httpx2.Client()
        client = Client(http_client=http)
        client.close()
        assert not http.is_closed
        http.close()

    def test_context_manager_returns_self(self, retry_pkg):
        Client = retry_pkg.Client
        client = Client()
        with client as c:
            assert c is client

    @pytest.mark.asyncio
    async def test_async_context_manager(self, retry_pkg):
        Client = retry_pkg.Client
        async with Client() as client:
            assert client is not None

    @pytest.mark.asyncio
    async def test_aclose_closes_external_async_client(self, retry_pkg):
        Client = retry_pkg.Client
        async_http = httpx2.AsyncClient()
        client = Client(async_http_client=async_http)
        await client.aclose()
        assert async_http.is_closed


class TestExitAnnotations:
    """``__exit__``/``__aexit__`` carry the typeshed protocol types.

    ``exc_type: Any`` trips flake8-pyi's PYI036 in projects that lint the
    generated package, and the annotations evaluate at import time (generated
    modules have no ``from __future__ import annotations``), so this doubles
    as a check that everything they name is importable.
    """

    EXPECTED = {
        'exc_type': type[BaseException] | None,
        'exc_val': BaseException | None,
        'exc_tb': TracebackType | None,
        'return': type(None),
    }

    @pytest.mark.parametrize('method', ['__exit__', '__aexit__'])
    def test_annotations(self, retry_pkg, method):
        assert get_type_hints(getattr(retry_pkg.Client, method)) == self.EXPECTED

    @pytest.mark.parametrize('method', ['__exit__', '__aexit__'])
    def test_argument_order(self, retry_pkg, method):
        params = list(signature(getattr(retry_pkg.Client, method)).parameters)
        assert params == ['self', 'exc_type', 'exc_val', 'exc_tb']


class TestBeforeRequestHook:
    def test_default_hook_returns_request_unchanged(self, retry_pkg):
        client = retry_pkg.Client()
        request = {'headers': {}}
        assert client._before_request(request) is request

    def test_override_can_modify_outgoing_request(self, retry_pkg):
        seen = {}

        def handler(request):
            seen['auth'] = request.headers.get('authorization')
            return httpx2.Response(200, json=[])

        class CustomClient(retry_pkg.Client):
            def _before_request(self, request):
                request['headers']['Authorization'] = 'Bearer test-token'
                return request

        with httpx2.Client(transport=httpx2.MockTransport(handler)) as http:
            client = CustomClient(http_client=http, max_retries=0)
            retry_pkg.list_users(client=client)
        assert seen['auth'] == 'Bearer test-token'

    def test_hook_runs_on_every_attempt_including_retries(self, retry_pkg):
        calls = 0

        def handler(request):
            nonlocal calls
            calls += 1
            if calls < 3:
                return httpx2.Response(503, json={'detail': 'unavailable'})
            return httpx2.Response(200, json=[])

        hook_calls = 0

        class CountingClient(retry_pkg.Client):
            def _before_request(self, request):
                nonlocal hook_calls
                hook_calls += 1
                return request

        with httpx2.Client(transport=httpx2.MockTransport(handler)) as http:
            client = CountingClient(http_client=http, max_retries=3)
            with patch.object(retry_pkg._client, '_backoff_sleep'):
                retry_pkg.list_users(client=client)
        assert hook_calls == 3

    def test_returning_none_keeps_mutated_request(self, retry_pkg):
        seen = {}

        def handler(request):
            seen['auth'] = request.headers.get('authorization')
            return httpx2.Response(200, json=[])

        class NoneReturningClient(retry_pkg.Client):
            def _before_request(self, request):
                request['headers']['Authorization'] = 'Bearer via-none'
                # Intentionally return None to exercise the ``or request`` path.

        with httpx2.Client(transport=httpx2.MockTransport(handler)) as http:
            client = NoneReturningClient(http_client=http, max_retries=0)
            retry_pkg.list_users(client=client)
        assert seen['auth'] == 'Bearer via-none'

    def test_default_async_hook_returns_request_unchanged(self, retry_pkg):
        async def run():
            client = retry_pkg.Client()
            request = {'headers': {}}
            return await client._async_before_request(request), request

        result, request = asyncio.run(run())
        assert result is request

    @pytest.mark.asyncio
    async def test_async_default_delegates_to_sync_hook(self, retry_pkg):
        seen = {}

        def handler(request):
            seen['auth'] = request.headers.get('authorization')
            return httpx2.Response(200, json=[])

        class SyncOnlyClient(retry_pkg.Client):
            def _before_request(self, request):
                request['headers']['Authorization'] = 'Bearer sync-hook'
                return request

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
            client = SyncOnlyClient(async_http_client=http, max_retries=0)
            await retry_pkg.async_list_users(client=client)
        assert seen['auth'] == 'Bearer sync-hook'

    @pytest.mark.asyncio
    async def test_async_hook_can_await(self, retry_pkg):
        seen = {}

        def handler(request):
            seen['auth'] = request.headers.get('authorization')
            return httpx2.Response(200, json=[])

        class AsyncHookClient(retry_pkg.Client):
            async def _async_before_request(self, request):
                await asyncio.sleep(0)
                request['headers']['Authorization'] = 'Bearer async-hook'
                return request

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
            client = AsyncHookClient(async_http_client=http, max_retries=0)
            await retry_pkg.async_list_users(client=client)
        assert seen['auth'] == 'Bearer async-hook'

    @pytest.mark.asyncio
    async def test_async_hook_runs_on_every_attempt_including_retries(self, retry_pkg):
        calls = 0

        def handler(request):
            nonlocal calls
            calls += 1
            if calls < 3:
                return httpx2.Response(503, json={'detail': 'unavailable'})
            return httpx2.Response(200, json=[])

        hook_calls = 0

        class CountingAsyncClient(retry_pkg.Client):
            async def _async_before_request(self, request):
                nonlocal hook_calls
                hook_calls += 1
                return request

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
            client = CountingAsyncClient(async_http_client=http, max_retries=3)
            with patch.object(retry_pkg._client, '_backoff_sleep_async'):
                await retry_pkg.async_list_users(client=client)
        assert hook_calls == 3


class TestResponseParsing:
    def test_adapter_is_built_once_per_response_type(self, retry_pkg):
        transport = httpx2.MockTransport(lambda r: httpx2.Response(200, json=[]))
        client = retry_pkg.Client(http_client=httpx2.Client(transport=transport))
        retry_pkg._client._TYPE_ADAPTERS.clear()
        with patch.object(
            retry_pkg._client, 'TypeAdapter', wraps=retry_pkg._client.TypeAdapter
        ) as built:
            retry_pkg.list_users(client=client)
            retry_pkg.list_users(client=client)
        assert built.call_count == 1

    def test_unhashable_response_type_is_still_validated(self, retry_pkg):
        unhashable = Annotated[int, {'not': 'hashable'}]
        assert retry_pkg._client._type_adapter(unhashable).validate_json('3') == 3

    def test_non_json_body_raises_value_error(self, retry_pkg):
        transport = httpx2.MockTransport(
            lambda r: httpx2.Response(200, content=b'<html>')
        )
        client = retry_pkg.Client(http_client=httpx2.Client(transport=transport))
        with pytest.raises(ValueError):
            retry_pkg.list_users(client=client)
