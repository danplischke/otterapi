"""dataframe.default_path only where the response has the field (issue #70)."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import httpx2
import pytest

from otterapi.exceptions import ConfigurationError
from otterapi.tests.fixtures.widgets import generate

pytest.importorskip('pandas')

ROWS = [{'id': 'a'}, {'id': 'b'}]

SPEC = {
    'openapi': '3.1.0',
    'info': {'title': 'Widgets', 'version': '1'},
    'paths': {
        '/widgets': {
            'get': {
                'operationId': 'list_widgets',
                'responses': {
                    '200': {
                        'description': 'ok',
                        'content': {
                            'application/json': {
                                'schema': {
                                    'type': 'array',
                                    'items': {'$ref': '#/components/schemas/Widget'},
                                }
                            }
                        },
                    }
                },
            }
        },
        '/wrapped-widgets': {
            'get': {
                'operationId': 'list_wrapped_widgets',
                'responses': {
                    '200': {
                        'description': 'ok',
                        'content': {
                            'application/json': {
                                'schema': {
                                    '$ref': '#/components/schemas/WidgetEnvelope'
                                }
                            }
                        },
                    }
                },
            }
        },
    },
    'components': {
        'schemas': {
            'Widget': {
                'type': 'object',
                'required': ['id'],
                'properties': {'id': {'type': 'string'}},
            },
            'WidgetEnvelope': {
                'type': 'object',
                'required': ['data'],
                'properties': {
                    'data': {
                        'type': 'array',
                        'items': {'$ref': '#/components/schemas/Widget'},
                    }
                },
            },
        }
    },
}


def _handler(request: httpx2.Request) -> httpx2.Response:
    if request.url.path == '/wrapped-widgets':
        return httpx2.Response(200, json={'data': ROWS})
    return httpx2.Response(200, json=ROWS)


def _client(package: str):
    client_cls = importlib.import_module(f'{package}.client').Client
    return client_cls(
        http_client=httpx2.Client(
            base_url='https://example.test', transport=httpx2.MockTransport(_handler)
        )
    )


class TestDataFrameDefaultPath:
    def test_bare_array_skips_default_path(self, tmp_path: Path) -> None:
        generate(
            tmp_path,
            'df_default_path',
            spec=SPEC,
            response_unwrap={'enabled': True, 'data_path': 'data'},
            dataframe={
                'enabled': True,
                'pandas': True,
                'polars': True,
                'default_path': 'data',
            },
        )
        endpoints = importlib.import_module('df_default_path.endpoints')

        def default(fn):
            return inspect.signature(fn).parameters['path'].default

        assert default(endpoints.list_widgets_df) is None
        assert default(endpoints.list_widgets_pl) is None
        assert default(endpoints.list_wrapped_widgets_df) == 'data'

        client = _client('df_default_path')
        assert endpoints.list_widgets_df(client=client).shape == (2, 1)
        assert endpoints.list_wrapped_widgets_df(client=client).shape == (2, 1)

    def test_explicit_missing_path_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match='does not exist'):
            generate(
                tmp_path,
                'df_bad_path',
                spec=SPEC,
                dataframe={
                    'enabled': True,
                    'endpoints': {'list_widgets': {'path': 'data'}},
                },
            )
