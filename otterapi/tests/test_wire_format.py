"""End-to-end wire-format tests for generated clients.

Every test here generates a real client from a spec, imports it, and drives it
through an ``httpx2.MockTransport`` to assert on the bytes that would go on the
wire.  The AST-level tests elsewhere prove the right *code* is emitted; these
prove the emitted code sends the right *request*, which is the failure mode
that reaches users.

Each case corresponds to a defect where httpx's own defaults disagree with the
OpenAPI wire format -- ``str()`` on an enum or datetime, ``None`` header
values, unencoded path parameters, ``repr()`` on object query parameters, and
Python-mode ``model_dump()`` on request bodies.
"""

from __future__ import annotations

import ast
import asyncio
import datetime
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
import yaml

from otterapi.codegen.codegen import Codegen
from otterapi.config import DocumentConfig
from otterapi.tests.helpers import generate_package

# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def _generate(tmp_path: Path, spec: dict, package: str, **config_kwargs: Any):
    """Generate *spec* into an importable package and return the module."""
    return generate_package(tmp_path, package, spec, **config_kwargs)


class Recorder:
    """Captures the request a generated client actually sends."""

    def __init__(self, payload: Any = None) -> None:
        self.payload = payload if payload is not None else {}
        self.request: httpx2.Request | None = None

    def transport(self) -> httpx2.MockTransport:
        def handler(request: httpx2.Request) -> httpx2.Response:
            self.request = request
            return httpx2.Response(200, json=self.payload)

        return httpx2.MockTransport(handler)

    def bind(self, client: Any) -> Any:
        client._sync_client = httpx2.Client(transport=self.transport())
        return client

    @property
    def url(self) -> httpx2.URL:
        assert self.request is not None, 'no request was sent'
        return self.request.url

    @property
    def query(self) -> str:
        return self.url.query.decode()

    @property
    def body(self) -> str:
        assert self.request is not None, 'no request was sent'
        return self.request.content.decode()


def _sole_enum(mod: Any) -> Any:
    """Return the one enum a single-enum spec generated.

    Looked up by shape rather than by name so the test keeps working if the
    generator's naming for inline parameter enums changes.
    """
    import enum

    found = [
        obj
        for obj in vars(mod.models).values()
        if isinstance(obj, type)
        and issubclass(obj, enum.Enum)
        # Skip the imported `enum.Enum` base itself.
        and obj.__module__ == mod.models.__name__
    ]
    assert len(found) == 1, f'expected exactly one generated enum, got {found}'
    return found[0]


def _spec(paths: dict, schemas: dict | None = None) -> dict:
    spec: dict = {
        'openapi': '3.1.0',
        'info': {'title': 'Wire', 'version': '1.0'},
        'servers': [{'url': 'https://example.test'}],
        'paths': paths,
    }
    if schemas:
        spec['components'] = {'schemas': schemas}
    return spec


_OK = {
    '200': {
        'description': 'ok',
        'content': {'application/json': {'schema': {'type': 'object'}}},
    }
}


# ---------------------------------------------------------------------------
# Query parameters
# ---------------------------------------------------------------------------


class TestQueryParams:
    def test_enum_sends_its_value_not_its_repr(self, tmp_path: Path):
        """A ``str``-mixin enum stringifies to 'Status.ACTIVE'; the wire wants 'active'."""
        mod = _generate(
            tmp_path,
            _spec(
                {
                    '/items': {
                        'get': {
                            'operationId': 'listItems',
                            'parameters': [
                                {
                                    'name': 'status',
                                    'in': 'query',
                                    'required': True,
                                    'schema': {
                                        'type': 'string',
                                        'enum': ['active', 'archived'],
                                    },
                                }
                            ],
                            'responses': _OK,
                        }
                    }
                }
            ),
            'wire_enum',
        )
        rec = Recorder()
        status_enum = _sole_enum(mod)
        mod.list_items(status_enum.ACTIVE, client=rec.bind(mod.Client()))
        assert rec.query == 'status=active'

    def test_datetime_uses_rfc3339_separator(self, tmp_path: Path):
        """``str(datetime)`` uses a space; ``format: date-time`` wants a 'T'."""
        mod = _generate(
            tmp_path,
            _spec(
                {
                    '/items': {
                        'get': {
                            'operationId': 'listItems',
                            'parameters': [
                                {
                                    'name': 'since',
                                    'in': 'query',
                                    'required': True,
                                    'schema': {
                                        'type': 'string',
                                        'format': 'date-time',
                                    },
                                }
                            ],
                            'responses': _OK,
                        }
                    }
                }
            ),
            'wire_dt',
        )
        rec = Recorder()
        mod.list_items(
            datetime.datetime(2024, 1, 2, 3, 4, 5), client=rec.bind(mod.Client())
        )
        assert rec.url.params['since'] == '2024-01-02T03:04:05'

    def test_unset_optional_params_are_omitted(self, tmp_path: Path):
        mod = _generate(
            tmp_path,
            _spec(
                {
                    '/items': {
                        'get': {
                            'operationId': 'listItems',
                            'parameters': [
                                {
                                    'name': 'a',
                                    'in': 'query',
                                    'schema': {'type': 'string'},
                                },
                                {
                                    'name': 'b',
                                    'in': 'query',
                                    'schema': {'type': 'string'},
                                },
                            ],
                            'responses': _OK,
                        }
                    }
                }
            ),
            'wire_optional',
        )
        rec = Recorder()
        mod.list_items(b='set', client=rec.bind(mod.Client()))
        assert rec.query == 'b=set'

    def test_object_param_expands_instead_of_repr(self, tmp_path: Path):
        """The OpenAPI default for an object is form/explode -> 'a=1&b=2'."""
        mod = _generate(
            tmp_path,
            _spec(
                {
                    '/search': {
                        'get': {
                            'operationId': 'search',
                            'parameters': [
                                {
                                    'name': 'filter',
                                    'in': 'query',
                                    'schema': {'type': 'object'},
                                }
                            ],
                            'responses': _OK,
                        }
                    }
                }
            ),
            'wire_object',
        )
        rec = Recorder()
        mod.search(filter={'a': 1, 'b': 2}, client=rec.bind(mod.Client()))
        assert rec.query == 'a=1&b=2'

    @pytest.mark.parametrize(
        ('style', 'explode', 'value', 'expected'),
        [
            ('form', True, ['a', 'b'], 'tag=a&tag=b'),
            ('form', False, ['a', 'b'], 'tag=a%2Cb'),
            ('pipeDelimited', False, ['a', 'b'], 'tag=a%7Cb'),
            ('spaceDelimited', False, ['a', 'b'], 'tag=a+b'),
        ],
    )
    def test_array_styles(
        self, tmp_path: Path, style: str, explode: bool, value: list, expected: str
    ):
        mod = _generate(
            tmp_path,
            _spec(
                {
                    '/items': {
                        'get': {
                            'operationId': 'listItems',
                            'parameters': [
                                {
                                    'name': 'tag',
                                    'in': 'query',
                                    'style': style,
                                    'explode': explode,
                                    'schema': {
                                        'type': 'array',
                                        'items': {'type': 'string'},
                                    },
                                }
                            ],
                            'responses': _OK,
                        }
                    }
                }
            ),
            f'wire_style_{style.lower()}_{int(explode)}',
        )
        rec = Recorder()
        mod.list_items(tag=value, client=rec.bind(mod.Client()))
        assert rec.query == expected

    def test_deep_object_style(self, tmp_path: Path):
        mod = _generate(
            tmp_path,
            _spec(
                {
                    '/search': {
                        'get': {
                            'operationId': 'search',
                            'parameters': [
                                {
                                    'name': 'filter',
                                    'in': 'query',
                                    'style': 'deepObject',
                                    'explode': True,
                                    'schema': {'type': 'object'},
                                }
                            ],
                            'responses': _OK,
                        }
                    }
                }
            ),
            'wire_deepobject',
        )
        rec = Recorder()
        mod.search(filter={'k': 'v'}, client=rec.bind(mod.Client()))
        assert rec.query == 'filter%5Bk%5D=v'

    def test_same_name_in_several_locations_keeps_each_style(self, tmp_path: Path):
        """Styles are looked up per location, so a shared wire name cannot collide."""
        array = {'type': 'array', 'items': {'type': 'string'}}
        mod = _generate(
            tmp_path,
            _spec(
                {
                    '/items/{id}': {
                        'get': {
                            'operationId': 'getItem',
                            'parameters': [
                                {
                                    'name': 'id',
                                    'in': 'path',
                                    'required': True,
                                    'style': 'label',
                                    'explode': False,
                                    'schema': array,
                                },
                                {
                                    'name': 'id',
                                    'in': 'query',
                                    'style': 'form',
                                    'explode': False,
                                    'schema': array,
                                },
                                {
                                    'name': 'id',
                                    'in': 'header',
                                    'style': 'simple',
                                    'explode': True,
                                    'schema': {'type': 'object'},
                                },
                            ],
                            'responses': _OK,
                        }
                    }
                }
            ),
            'wire_style_per_location',
        )
        rec = Recorder()
        # Python names are deduplicated in declaration order: path, query, header.
        mod.get_item(
            ['a', 'b'],
            id_2=['c', 'd'],
            id_3={'k': 'v', 'n': '1'},
            client=rec.bind(mod.Client()),
        )
        assert rec.url.path == '/items/.a,b'
        assert rec.query == 'id=c%2Cd'
        assert rec.request is not None
        assert rec.request.headers['id'] == 'k=v,n=1'


# ---------------------------------------------------------------------------
# Header parameters
# ---------------------------------------------------------------------------


class TestHeaderParams:
    HEADER_SPEC = _spec(
        {
            '/thing': {
                'get': {
                    'operationId': 'getThing',
                    'parameters': [
                        {
                            'name': 'X-Trace',
                            'in': 'header',
                            'schema': {'type': 'string'},
                        }
                    ],
                    'responses': _OK,
                }
            }
        }
    )

    def test_unset_optional_header_does_not_raise(self, tmp_path: Path):
        """Httpx rejects a None header value; an unset header must be dropped."""
        mod = _generate(tmp_path, self.HEADER_SPEC, 'wire_hdr_unset')
        rec = Recorder()
        mod.get_thing(client=rec.bind(mod.Client()))
        assert rec.request is not None
        assert 'x-trace' not in rec.request.headers

    def test_set_header_is_sent(self, tmp_path: Path):
        mod = _generate(tmp_path, self.HEADER_SPEC, 'wire_hdr_set')
        rec = Recorder()
        mod.get_thing(X_Trace='abc', client=rec.bind(mod.Client()))
        assert rec.request is not None
        assert rec.request.headers['X-Trace'] == 'abc'

    def test_non_string_header_is_stringified(self, tmp_path: Path):
        """Httpx requires str/bytes, so an integer header must be rendered."""
        mod = _generate(
            tmp_path,
            _spec(
                {
                    '/thing': {
                        'get': {
                            'operationId': 'getThing',
                            'parameters': [
                                {
                                    'name': 'X-Count',
                                    'in': 'header',
                                    'schema': {'type': 'integer'},
                                }
                            ],
                            'responses': _OK,
                        }
                    }
                }
            ),
            'wire_hdr_int',
        )
        rec = Recorder()
        mod.get_thing(X_Count=7, client=rec.bind(mod.Client()))
        assert rec.request is not None
        assert rec.request.headers['X-Count'] == '7'


# ---------------------------------------------------------------------------
# Path parameters
# ---------------------------------------------------------------------------


class TestPathParams:
    PATH_SPEC = _spec(
        {
            '/items/{name}': {
                'get': {
                    'operationId': 'getItem',
                    'parameters': [
                        {
                            'name': 'name',
                            'in': 'path',
                            'required': True,
                            'schema': {'type': 'string'},
                        }
                    ],
                    'responses': _OK,
                }
            }
        }
    )

    def test_path_param_cannot_escape_its_segment(self, tmp_path: Path):
        """An unencoded value would inject extra path segments and a query string."""
        mod = _generate(tmp_path, self.PATH_SPEC, 'wire_path_escape')
        rec = Recorder()
        mod.get_item('a/b?evil=1', client=rec.bind(mod.Client()))
        # .path decodes; .raw_path is what actually goes on the wire.
        assert rec.url.raw_path == b'/items/a%2Fb%3Fevil%3D1'
        assert rec.query == ''

    @pytest.mark.parametrize('value', ['.', '..'])
    def test_dot_segment_path_param_is_rejected(self, tmp_path: Path, value: str):
        """'.'/'..' stay unencoded and would be resolved as dot-segments."""
        mod = _generate(tmp_path, self.PATH_SPEC, 'wire_path_dots')
        rec = Recorder()
        with pytest.raises(ValueError, match=r"must not be '\.' or '\.\.'"):
            mod.get_item(value, client=rec.bind(mod.Client()))
        assert rec.request is None
        mod.get_item('...', client=rec.bind(mod.Client()))
        assert rec.url.raw_path == b'/items/...'

    def test_ordinary_path_param_is_unchanged(self, tmp_path: Path):
        mod = _generate(tmp_path, self.PATH_SPEC, 'wire_path_plain')
        rec = Recorder()
        mod.get_item('widget', client=rec.bind(mod.Client()))
        assert rec.url.raw_path == b'/items/widget'

    def test_enum_path_param_uses_its_value(self, tmp_path: Path):
        mod = _generate(
            tmp_path,
            _spec(
                {
                    '/items/{status}': {
                        'get': {
                            'operationId': 'getItem',
                            'parameters': [
                                {
                                    'name': 'status',
                                    'in': 'path',
                                    'required': True,
                                    'schema': {
                                        'type': 'string',
                                        'enum': ['active', 'archived'],
                                    },
                                }
                            ],
                            'responses': _OK,
                        }
                    }
                }
            ),
            'wire_path_enum',
        )
        rec = Recorder()
        status_enum = _sole_enum(mod)
        mod.get_item(status_enum.ACTIVE, client=rec.bind(mod.Client()))
        assert rec.url.raw_path == b'/items/active'

    @pytest.mark.parametrize(
        ('style', 'explode', 'expected'),
        [
            ('label', False, b'/items/.a,b'),
            ('label', True, b'/items/.a.b'),
            ('matrix', False, b'/items/;ids=a,b'),
            ('matrix', True, b'/items/;ids=a;ids=b'),
        ],
    )
    def test_array_path_param_styles(
        self, tmp_path: Path, style: str, explode: bool, expected: bytes
    ):
        """Exploded label/matrix arrays repeat the style separator (OAS style table)."""
        spec = _spec(
            {
                '/items/{ids}': {
                    'get': {
                        'operationId': 'getItems',
                        'parameters': [
                            {
                                'name': 'ids',
                                'in': 'path',
                                'required': True,
                                'style': style,
                                'explode': explode,
                                'schema': {
                                    'type': 'array',
                                    'items': {'type': 'string'},
                                },
                            }
                        ],
                        'responses': _OK,
                    }
                }
            }
        )
        mod = _generate(tmp_path, spec, f'wire_path_{style}_{explode}'.lower())
        rec = Recorder()
        mod.get_items(['a', 'b'], client=rec.bind(mod.Client()))
        assert rec.url.raw_path == expected


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


_BODY_SCHEMAS = {
    'Order': {
        'type': 'object',
        'properties': {
            'id': {'type': 'integer'},
            'shipDate': {'type': 'string', 'format': 'date-time'},
            'note': {'type': 'string'},
        },
    }
}


def _body_spec(required: bool) -> dict:
    return _spec(
        {
            '/orders': {
                'post': {
                    'operationId': 'placeOrder',
                    'requestBody': {
                        'required': required,
                        'content': {
                            'application/json': {
                                'schema': {'$ref': '#/components/schemas/Order'}
                            }
                        },
                    },
                    'responses': _OK,
                }
            }
        },
        _BODY_SCHEMAS,
    )


class TestRequestBody:
    def test_datetime_field_is_json_serializable(self, tmp_path: Path):
        """Python-mode model_dump() leaves a datetime object that json= cannot encode."""
        mod = _generate(tmp_path, _body_spec(required=True), 'wire_body_dt')
        rec = Recorder()
        mod.place_order(
            mod.models.Order(id=1, shipDate=datetime.datetime(2024, 1, 2, 3, 4, 5)),
            client=rec.bind(mod.Client()),
        )
        assert rec.body == '{"id":1,"shipDate":"2024-01-02T03:04:05"}'

    def test_unset_fields_are_not_sent_as_null(self, tmp_path: Path):
        mod = _generate(tmp_path, _body_spec(required=True), 'wire_body_unset')
        rec = Recorder()
        mod.place_order(mod.models.Order(id=7), client=rec.bind(mod.Client()))
        assert rec.body == '{"id":7}'

    def test_omitted_optional_body_sends_no_payload(self, tmp_path: Path):
        """An optional body defaults to None, and None has no model_dump()."""
        mod = _generate(tmp_path, _body_spec(required=False), 'wire_body_omitted')
        rec = Recorder()
        mod.place_order(client=rec.bind(mod.Client()))
        assert rec.body == ''

    def test_optional_body_still_sends_when_given(self, tmp_path: Path):
        mod = _generate(tmp_path, _body_spec(required=False), 'wire_body_present')
        rec = Recorder()
        mod.place_order(body=mod.models.Order(id=3), client=rec.bind(mod.Client()))
        assert rec.body == '{"id":3}'

    @pytest.mark.parametrize('keyword', ['oneOf', 'anyOf'])
    def test_union_body_sends_the_model(self, tmp_path: Path, keyword: str):
        """A oneOf/anyOf body is a union annotation, not a model with model_dump()."""
        pet = {
            'type': 'object',
            'properties': {
                'name': {'type': 'string'},
                'born': {'type': 'string', 'format': 'date-time'},
            },
        }
        spec = _spec(
            {
                '/pets': {
                    'post': {
                        'operationId': 'addPet',
                        'requestBody': {
                            'required': True,
                            'content': {
                                'application/json': {
                                    'schema': {
                                        keyword: [
                                            {'$ref': '#/components/schemas/Cat'},
                                            {'$ref': '#/components/schemas/Dog'},
                                        ]
                                    }
                                }
                            },
                        },
                        'responses': _OK,
                    }
                }
            },
            {'Cat': pet, 'Dog': {**pet, 'required': ['name']}},
        )
        mod = _generate(tmp_path, spec, f'wire_body_{keyword.lower()}')
        rec = Recorder()
        mod.add_pet(
            mod.models.Dog(name='Rex', born=datetime.datetime(2024, 1, 2)),
            client=rec.bind(mod.Client()),
        )
        assert json.loads(rec.body) == {'name': 'Rex', 'born': '2024-01-02T00:00:00'}


def _multipart_spec() -> dict:
    return _spec(
        {
            '/uploads': {
                'post': {
                    'operationId': 'upload',
                    'requestBody': {
                        'required': True,
                        'content': {
                            'multipart/form-data': {
                                'schema': {'$ref': '#/components/schemas/Upload'}
                            }
                        },
                    },
                    'responses': _OK,
                }
            }
        },
        {
            'Upload': {
                'type': 'object',
                'properties': {
                    'name': {'type': 'string'},
                    'tags': {'type': 'array', 'items': {'type': 'string'}},
                    'meta': {
                        'type': 'object',
                        'properties': {'n': {'type': 'integer'}},
                    },
                    'file': {'type': 'string', 'format': 'binary'},
                },
            }
        },
    )


def _multipart_parts(request: httpx2.Request) -> list[tuple[str, str]]:
    """``(Content-Disposition + Content-Type headers, payload)`` per part."""
    content_type = request.headers['content-type']
    assert content_type.startswith('multipart/form-data; boundary=')
    boundary = content_type.split('boundary=', 1)[1]
    raw = request.content.decode()
    parts = []
    for chunk in raw.split(f'--{boundary}')[1:-1]:
        headers, _, payload = chunk.strip('\r\n').partition('\r\n\r\n')
        parts.append((headers, payload))
    return parts


class TestMultipartBody:
    def test_model_is_encoded_per_property(self, tmp_path: Path):
        """Arrays send one part per item; objects are JSON; text has no filename."""
        mod = _generate(tmp_path, _multipart_spec(), 'wire_multipart')
        rec = Recorder()
        mod.upload(
            mod.models.Upload(
                name='a', tags=['x', 'y'], meta={'n': 1}, file=b'payload'
            ),
            client=rec.bind(mod.Client()),
        )
        # The harness's yaml.safe_dump sorts keys, so fields are alphabetical.
        assert _multipart_parts(rec.request) == [
            (
                'Content-Disposition: form-data; name="file"; filename="upload"\r\n'
                'Content-Type: application/octet-stream',
                'payload',
            ),
            (
                'Content-Disposition: form-data; name="meta"\r\n'
                'Content-Type: application/json',
                '{"n": 1}',
            ),
            ('Content-Disposition: form-data; name="name"', 'a'),
            ('Content-Disposition: form-data; name="tags"', 'x'),
            ('Content-Disposition: form-data; name="tags"', 'y'),
        ]

    def test_text_only_body_is_still_multipart(self, tmp_path: Path):
        """Unset fields are dropped, and no file must not fall back to urlencoded."""
        mod = _generate(tmp_path, _multipart_spec(), 'wire_multipart_text')
        rec = Recorder()
        mod.upload(mod.models.Upload(name='a'), client=rec.bind(mod.Client()))
        assert _multipart_parts(rec.request) == [
            ('Content-Disposition: form-data; name="name"', 'a'),
        ]


# ---------------------------------------------------------------------------
# Model annotations
# ---------------------------------------------------------------------------


def test_optional_fields_are_annotated_optional(tmp_path: Path):
    """A field defaulting to None must not claim a non-optional type."""
    mod = _generate(tmp_path, _body_spec(required=True), 'wire_annotations')
    fields = mod.models.Order.model_fields
    for name in ('id', 'shipDate', 'note'):
        assert not fields[name].is_required()
    source = (tmp_path / 'wire_annotations' / 'models.py').read_text(encoding='utf-8')
    assert 'id: int | None' in source


# ---------------------------------------------------------------------------
# Raw (unparsed) response types
# ---------------------------------------------------------------------------


def _scalar_body_spec(content_type: str) -> dict:
    return _spec(
        {
            '/blob': {
                'get': {
                    'operationId': 'getBlob',
                    'responses': {
                        '200': {
                            'description': 'ok',
                            'content': {content_type: {'schema': {'type': 'string'}}},
                        }
                    },
                }
            }
        }
    )


class TestRawResponseTypes:
    def test_string_response_returns_the_text_not_the_response(self, tmp_path: Path):
        """A function annotated ``-> str`` used to hand back an httpx Response.

        The Petstore's ``/user/login`` is exactly this shape: a JSON body whose
        schema is a bare ``type: string``.
        """
        mod = _generate(tmp_path, _scalar_body_spec('application/json'), 'wire_raw_str')
        client = mod.Client()
        client._sync_client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda request: httpx2.Response(200, text='hello')
            )
        )
        assert mod.get_blob(client=client) == 'hello'

    @pytest.mark.parametrize('content_type', ['text/plain', 'application/octet-stream'])
    def test_unparsed_content_still_yields_the_response(
        self, tmp_path: Path, content_type: str
    ):
        """Content types with no model are typed ``-> Response`` and stay raw."""
        package = 'wire_raw_' + content_type.split('/')[1].replace('-', '_')
        mod = _generate(tmp_path, _scalar_body_spec(content_type), package)
        client = mod.Client()
        client._sync_client = httpx2.Client(
            transport=httpx2.MockTransport(
                lambda request: httpx2.Response(200, text='hello')
            )
        )
        result = mod.get_blob(client=client)
        assert isinstance(result, httpx2.Response)
        assert result.text == 'hello'


# ---------------------------------------------------------------------------
# request_body.exclude_unset
# ---------------------------------------------------------------------------


class TestExcludeUnsetConfig:
    """Whether an untouched optional field goes out as an explicit null.

    Most APIs read a null as "clear this field", so omitting unset fields is
    the safer default -- but a PUT that replaces a whole resource may need
    them, which is what turning this off is for.
    """

    def test_default_omits_unset_fields(self, tmp_path: Path):
        mod = _generate(tmp_path, _body_spec(required=True), 'wire_unset_default')
        rec = Recorder()
        mod.place_order(mod.models.Order(id=7), client=rec.bind(mod.Client()))
        assert rec.body == '{"id":7}'

    def test_disabled_sends_explicit_nulls(self, tmp_path: Path):
        from otterapi.config import RequestBodyConfig

        mod = _generate(
            tmp_path,
            _body_spec(required=True),
            'wire_unset_off',
            request_body=RequestBodyConfig(exclude_unset=False),
        )
        rec = Recorder()
        mod.place_order(mod.models.Order(id=7), client=rec.bind(mod.Client()))
        # Parsed rather than compared as text: field order follows the model,
        # which is not what this test is about.
        assert json.loads(rec.body) == {'id': 7, 'shipDate': None, 'note': None}

    def test_disabled_still_serializes_json_types(self, tmp_path: Path):
        """Turning off exclude_unset must not undo the mode='json' fix."""
        from otterapi.config import RequestBodyConfig

        mod = _generate(
            tmp_path,
            _body_spec(required=True),
            'wire_unset_off_dt',
            request_body=RequestBodyConfig(exclude_unset=False),
        )
        rec = Recorder()
        mod.place_order(
            mod.models.Order(id=1, shipDate=datetime.datetime(2024, 1, 2, 3, 4, 5)),
            client=rec.bind(mod.Client()),
        )
        assert '"shipDate":"2024-01-02T03:04:05"' in rec.body


# ---------------------------------------------------------------------------
# HTTP library
# ---------------------------------------------------------------------------


def _imported_modules(package_dir: Path) -> set[str]:
    modules: set[str] = set()
    for path in package_dir.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules.add(node.module.split('.')[0])
            elif isinstance(node, ast.Import):
                modules.update(alias.name.split('.')[0] for alias in node.names)
    return modules


class TestHttpLibrary:
    @pytest.mark.parametrize('split', [False, True], ids=['single', 'split'])
    def test_httpx_replaces_every_httpx2_import(self, tmp_path: Path, split: bool):
        from otterapi.config import ModuleSplitConfig

        # Generate without importing: httpx itself may not be installed.
        spec_file = tmp_path / 'openapi.yaml'
        spec_file.write_text(yaml.safe_dump(_body_spec(required=True)), 'utf-8')
        Codegen(
            DocumentConfig(
                source=str(spec_file),
                output=str(tmp_path / 'wire_httpx_imports'),
                http_library='httpx',
                module_split=ModuleSplitConfig(enabled=split),
            )
        ).generate()
        imported = _imported_modules(tmp_path / 'wire_httpx_imports')
        assert 'httpx' in imported
        assert 'httpx2' not in imported

    def test_httpx_client_sends_requests(self, tmp_path: Path):
        httpx = pytest.importorskip('httpx')
        mod = _generate(
            tmp_path, _body_spec(required=True), 'wire_httpx', http_library='httpx'
        )
        sent: list[Any] = []

        def handler(request: Any) -> Any:
            sent.append(request)
            return httpx.Response(200, json={})

        client = mod.Client()
        client._sync_client = httpx.Client(transport=httpx.MockTransport(handler))
        mod.place_order(mod.models.Order(id=7), client=client)
        assert sent[0].content == b'{"id":7}'


# ---------------------------------------------------------------------------
# Cookie parameters & content-based parameters
# ---------------------------------------------------------------------------


class TestCookieAndContentParameters:
    def test_cookie_parameters_are_sent_in_cookie_header(self, tmp_path: Path):
        spec = {
            'openapi': '3.1.0',
            'info': {'title': 'Cookies', 'version': '1.0'},
            'servers': [{'url': 'https://api.example.com'}],
            'paths': {
                '/profile': {
                    'get': {
                        'operationId': 'getProfile',
                        'parameters': [
                            {
                                'name': 'session_id',
                                'in': 'cookie',
                                'required': True,
                                'schema': {'type': 'string'},
                            },
                            {
                                'name': 'theme',
                                'in': 'cookie',
                                'required': False,
                                'schema': {'type': 'string'},
                            },
                        ],
                        'responses': {'200': {'description': 'ok'}},
                    }
                }
            },
        }
        mod = _generate(tmp_path, spec, 'wire_cookies')
        rec = Recorder()
        client = rec.bind(mod.Client())
        mod.get_profile('abc123', theme='dark', client=client)
        assert rec.request is not None
        assert rec.request.headers.get('cookie') == 'session_id=abc123; theme=dark'

        # Bytes outside the RFC 6265 cookie-octet set are percent-encoded, so a
        # ';' cannot inject another cookie; token/base64 values stay verbatim.
        mod.get_profile('aGk=+/', theme='dark; admin=1', client=client)
        assert rec.request.headers.get('cookie') == (
            'session_id=aGk=+/; theme=dark%3B%20admin=1'
        )

        # Optional unset cookie is omitted, and existing Cookie header is preserved.
        rec2 = Recorder()
        client_with_cookie = rec2.bind(mod.Client(headers={'Cookie': 'existing=1'}))
        mod.get_profile('xyz', client=client_with_cookie)
        assert rec2.request is not None
        assert rec2.request.headers.get('cookie') == 'existing=1; session_id=xyz'

        # Cookie headers spelt in different cases (a default plus a per-call
        # one) fold into the single ``; ``-joined line RFC 6265 allows.
        rec_case = Recorder()
        mixed = rec_case.bind(mod.Client(headers={'cookie': 'a=1'}))
        mod.get_profile('xyz', client=mixed, headers={'Cookie': 'b=2'})
        assert rec_case.request is not None
        assert rec_case.request.headers.get_list('cookie') == [
            'a=1; b=2; session_id=xyz'
        ]

        # Cookies in the caller's httpx cookie jar still go out alongside the
        # cookie parameters (an explicit Cookie header would make httpx skip
        # the jar), on both the sync and the async path.
        rec3 = Recorder()
        jar_client = mod.Client(
            http_client=httpx2.Client(cookies={'jar': 'J'}, transport=rec3.transport()),
            async_http_client=httpx2.AsyncClient(
                cookies={'jar': 'J'}, transport=rec3.transport()
            ),
        )
        mod.get_profile('abc', client=jar_client)
        assert rec3.request is not None
        assert rec3.request.headers.get('cookie') == 'jar=J; session_id=abc'
        asyncio.run(mod.async_get_profile('def', client=jar_client))
        assert rec3.request.headers.get('cookie') == 'jar=J; session_id=def'

    def test_content_based_json_parameters_are_typed_and_serialized(
        self, tmp_path: Path
    ):
        spec = {
            'openapi': '3.1.0',
            'info': {'title': 'ContentParams', 'version': '1.0'},
            'servers': [{'url': 'https://api.example.com'}],
            'components': {
                'schemas': {
                    'Filter': {
                        'type': 'object',
                        'properties': {
                            'color': {'type': 'string'},
                            'min_size': {'type': 'integer'},
                        },
                        'required': ['color'],
                    }
                }
            },
            'paths': {
                '/items': {
                    'get': {
                        'operationId': 'listItems',
                        'parameters': [
                            {
                                'name': 'filter',
                                'in': 'query',
                                'required': True,
                                'content': {
                                    'application/json': {
                                        'schema': {
                                            '$ref': '#/components/schemas/Filter'
                                        }
                                    }
                                },
                            },
                            {
                                'name': 'filters',
                                'in': 'query',
                                'required': False,
                                'content': {
                                    'application/json': {
                                        'schema': {
                                            'type': 'array',
                                            'items': {
                                                '$ref': '#/components/schemas/Filter'
                                            },
                                        }
                                    }
                                },
                            },
                            {
                                'name': 'X-Meta',
                                'in': 'header',
                                'required': False,
                                'content': {
                                    'application/json': {
                                        'schema': {
                                            '$ref': '#/components/schemas/Filter'
                                        }
                                    }
                                },
                            },
                        ],
                        'responses': {'200': {'description': 'ok'}},
                    }
                }
            },
        }
        mod = _generate(tmp_path, spec, 'wire_content_params')
        rec = Recorder()
        client = rec.bind(mod.Client())
        flt = mod.models.Filter(color='red', min_size=3)
        mod.list_items(
            flt, filters=[mod.models.Filter(color='blue')], X_Meta=flt, client=client
        )
        assert rec.request is not None
        assert rec.request.url.params['filter'] == '{"color": "red", "min_size": 3}'
        assert rec.request.url.params['filters'] == '[{"color": "blue"}]'
        assert rec.request.headers.get('x-meta') == '{"color": "red", "min_size": 3}'

    def test_content_based_path_cookie_and_array_header_json_params(
        self, tmp_path: Path
    ):
        spec = {
            'openapi': '3.1.0',
            'info': {'title': 'ContentAll', 'version': '1.0'},
            'servers': [{'url': 'https://api.example.com'}],
            'paths': {
                '/items/{coord}': {
                    'get': {
                        'operationId': 'getByCoord',
                        'parameters': [
                            {
                                'name': 'coord',
                                'in': 'path',
                                'required': True,
                                'content': {
                                    'application/json': {
                                        'schema': {
                                            'type': 'object',
                                            'properties': {'x': {'type': 'integer'}},
                                        }
                                    }
                                },
                            },
                            {
                                'name': 'X-Tags',
                                'in': 'header',
                                'required': False,
                                'content': {
                                    'application/json': {
                                        'schema': {
                                            'type': 'array',
                                            'items': {'type': 'string'},
                                        }
                                    }
                                },
                            },
                            {
                                'name': 'prefs',
                                'in': 'cookie',
                                'required': False,
                                'content': {
                                    'application/json': {
                                        'schema': {
                                            'type': 'array',
                                            'items': {'type': 'string'},
                                        }
                                    }
                                },
                            },
                        ],
                        'responses': {'200': {'description': 'ok'}},
                    }
                }
            },
        }
        mod = _generate(tmp_path, spec, 'wire_content_all')
        rec = Recorder()
        client = rec.bind(mod.Client())
        mod.get_by_coord({'x': 5}, X_Tags=['a', 'b'], prefs=['p1'], client=client)
        assert rec.request is not None
        assert rec.request.url.raw_path == b'/items/%7B%22x%22%3A%205%7D'
        assert rec.request.headers.get('x-tags') == '["a", "b"]'
        # Quotes are not RFC 6265 cookie-octets, so they are percent-encoded.
        assert rec.request.headers.get('cookie') == 'prefs=[%22p1%22]'

    def test_before_request_can_mutate_cookies_and_crlf_is_rejected(
        self, tmp_path: Path
    ):
        spec = {
            'openapi': '3.1.0',
            'info': {'title': 'CookieHook', 'version': '1.0'},
            'servers': [{'url': 'https://api.example.com'}],
            'paths': {
                '/me': {
                    'get': {
                        'operationId': 'getMe',
                        'parameters': [
                            {
                                'name': 'sid',
                                'in': 'cookie',
                                'required': True,
                                'schema': {'type': 'string'},
                            }
                        ],
                        'responses': {'200': {'description': 'ok'}},
                    }
                }
            },
        }
        mod = _generate(tmp_path, spec, 'wire_cookie_hook')

        class HookClient(mod.Client):
            def _before_request(self, request: dict) -> dict:
                request['cookies'] = {**(request.get('cookies') or {}), 'extra': 'yes'}
                return request

        rec = Recorder()
        client = rec.bind(HookClient())
        mod.get_me('tok', client=client)
        assert rec.request is not None
        assert rec.request.headers.get('cookie') == 'sid=tok; extra=yes'

        with pytest.raises(ValueError, match='CR/LF'):
            mod.get_me('bad\r\nX-Injected: 1', client=client)
        with pytest.raises(ValueError, match='control characters'):
            mod.get_me('bad\x00value', client=client)
