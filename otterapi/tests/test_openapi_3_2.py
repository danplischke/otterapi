"""OpenAPI 3.1/3.2 object models and the 3.2 features codegen supports.

3.1 and 3.2 share one set of object models. These tests pin that set to the
official 3.2 meta-schema, check that valid 3.1/3.2 documents parse in strict
mode, and check that 3.2-only operations (``query``, ``additionalOperations``,
``in: querystring``) reach the wire from a generated client.
"""

import json
import logging
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from otterapi.openapi import UniversalOpenAPI
from otterapi.openapi.v3_1 import OpenAPI as OpenAPI31
from otterapi.openapi.v3_2 import v3_2
from otterapi.tests.helpers import generate_package

META_SCHEMA = json.loads(
    (Path(v3_2.__file__).parent / 'spec.json').read_text(encoding='utf-8')
)

#: Meta-schema ``$defs`` entry -> the model that parses it.
MODELS: dict[str, type[BaseModel]] = {
    'info': v3_2.Info,
    'contact': v3_2.Contact,
    'license': v3_2.License,
    'server': v3_2.Server,
    'server-variable': v3_2.ServerVariable,
    'components': v3_2.Components,
    'path-item': v3_2.PathItem,
    'operation': v3_2.Operation,
    'external-documentation': v3_2.ExternalDocumentation,
    'parameter': v3_2.Parameter,
    'request-body': v3_2.RequestBody,
    'media-type': v3_2.MediaType,
    'encoding': v3_2.Encoding,
    'response': v3_2.Response,
    'example': v3_2.Example,
    'link': v3_2.Link,
    'header': v3_2.Header,
    'tag': v3_2.Tag,
    'reference': v3_2.Reference,
    'oauth-flows': v3_2.OAuthFlows,
    'oauth-flows/implicit': v3_2.ImplicitOAuthFlow,
    'oauth-flows/password': v3_2.PasswordOAuthFlow,
    'oauth-flows/client-credentials': v3_2.ClientCredentialsFlow,
    'oauth-flows/authorization-code': v3_2.AuthorizationCodeOAuthFlow,
    'oauth-flows/device-authorization': v3_2.DeviceAuthorizationOAuthFlow,
}

_SECURITY_SCHEMES = (
    v3_2.APIKeySecurityScheme,
    v3_2.HTTPSecurityScheme,
    v3_2.MutualTLSSecurityScheme,
    v3_2.OAuth2SecurityScheme,
    v3_2.OpenIdConnectSecurityScheme,
)


def _resolve(pointer: str) -> dict[str, Any]:
    node: Any = META_SCHEMA
    for part in pointer.removeprefix('#/').split('/'):
        node = node[part]
    return node


def _properties(definition: dict[str, Any]) -> set[str]:
    """Property names a meta-schema definition allows, through its mixins.

    Follows the applicators that add properties (``allOf``, ``if``/``then``,
    ``dependentSchemas``, ...) and local ``$ref``s to definitions that have no
    model of their own (``examples``, ``styles-for-form``, ...).
    """
    found = set(definition.get('properties', {}))
    children: list[Any] = [
        definition.get(key) for key in ('if', 'then', 'else', '$ref')
    ]
    for key in ('allOf', 'anyOf', 'oneOf'):
        children.extend(definition.get(key, []))
    children.extend(definition.get('dependentSchemas', {}).values())
    for child in children:
        if isinstance(child, str):
            target = child.removeprefix('#/$defs/')
            if child.startswith('#/$defs/') and target not in MODELS:
                found |= _properties(_resolve(child))
        elif isinstance(child, dict):
            found |= _properties(child)
    return found


def _declared(model: type[BaseModel]) -> set[str]:
    return {field.alias or name for name, field in model.model_fields.items()}


class TestModelsMatchTheMetaSchema:
    @pytest.mark.parametrize('name', sorted(MODELS))
    def test_object_declares_every_property(self, name):
        definition = _resolve('#/$defs/' + name.replace('/', '/$defs/'))
        missing = _properties(definition) - _declared(MODELS[name])
        assert not missing

    def test_root_declares_every_property(self):
        assert not set(META_SCHEMA['properties']) - _declared(v3_2.OpenAPI)

    def test_security_schemes_declare_every_property(self):
        declared = set().union(*(_declared(m) for m in _SECURITY_SCHEMES))
        missing = _properties(_resolve('#/$defs/security-scheme')) - declared
        assert not missing

    def test_parameter_locations_match(self):
        locations = _resolve('#/$defs/parameter/properties/in')['enum']
        assert set(locations) == {location.value for location in v3_2.ParameterLocation}


def _parse(document: dict[str, Any]):
    return TypeAdapter(UniversalOpenAPI).validate_python(document).root


def _doc(version: str, **fields: Any) -> dict[str, Any]:
    return {'openapi': version, 'info': {'title': 't', 'version': '1'}, **fields}


_OK = {'responses': {'200': {'description': 'ok'}}}


class TestStrictParsing:
    """Valid documents that strict mode used to reject."""

    @pytest.mark.parametrize('version', ['3.1.0', '3.2.0'])
    def test_json_schema_2020_12_keywords(self, version):
        schema = {
            '$id': 'https://example.test/pet',
            '$schema': 'https://json-schema.org/draft/2020-12/schema',
            '$comment': 'kept',
            '$defs': {'Name': {'type': 'string'}},
            'type': 'object',
            'properties': {'kind': {'const': 'pet'}},
            'if': {'required': ['kind']},
            'then': {'required': ['name']},
            'dependentRequired': {'name': ['kind']},
            'unevaluatedProperties': False,
        }
        parsed = _parse(_doc(version, components={'schemas': {'Pet': schema}}))
        pet = parsed.components.schemas['Pet']
        assert pet.properties['kind'].const == 'pet'
        assert pet.unevaluatedProperties is False

    @pytest.mark.parametrize('version', ['3.1.0', '3.2.0'])
    def test_callback_keyed_by_runtime_expression(self, version):
        callback = {'{$request.body#/url}': {'post': _OK}, 'x-note': 'dropped'}
        operation = {**_OK, 'callbacks': {'onEvent': callback}}
        parsed = _parse(_doc(version, paths={'/hooks': {'post': operation}}))
        parsed_callback = parsed.paths.root['/hooks'].post.callbacks['onEvent']
        assert list(parsed_callback.root) == ['{$request.body#/url}']

    def test_security_schemes(self):
        schemes = {
            'mtls': {'type': 'mutualTLS'},
            'key': {
                'type': 'apiKey',
                'name': 'k',
                'in': 'header',
                'deprecated': True,
                'x-vendor': 1,
            },
            'device': {
                'type': 'oauth2',
                'oauth2MetadataUrl': 'https://auth.test/.well-known',
                'flows': {
                    'deviceAuthorization': {
                        'deviceAuthorizationUrl': 'https://auth.test/device',
                        'tokenUrl': 'https://auth.test/token',
                        'scopes': {},
                    }
                },
            },
        }
        parsed = _parse(_doc('3.2.0', components={'securitySchemes': schemes}))
        roots = {k: v.root for k, v in parsed.components.securitySchemes.items()}
        assert isinstance(roots['mtls'], v3_2.MutualTLSSecurityScheme)
        assert roots['key'].deprecated is True
        assert roots['key'].model_extra == {'x-vendor': 1}
        assert roots['device'].flows.deviceAuthorization is not None

    def test_security_scheme_type_must_match_its_fields(self):
        scheme = {'type': 'http', 'name': 'k', 'in': 'header'}
        with pytest.raises(ValidationError):
            _parse(_doc('3.2.0', components={'securitySchemes': {'k': scheme}}))

    def test_self_is_3_2_only(self):
        assert _parse(_doc('3.2.0', **{'$self': 'https://x.test/'})).self_
        with pytest.raises(ValidationError):
            _parse(_doc('3.1.0', **{'$self': 'https://x.test/'}))

    def test_additional_operations_cannot_redefine_a_fixed_method(self):
        path_item = {'additionalOperations': {'GET': _OK}}
        with pytest.raises(ValidationError, match='must not redefine GET'):
            _parse(_doc('3.2.0', paths={'/a': path_item}))

    def test_boolean_schemas_parse_and_generate(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        spec = _doc(
            '3.1.0',
            servers=[{'url': 'https://api.example.com'}],
            components={
                'schemas': {
                    'AllowAny': True,
                    'RejectAll': False,
                    'Bag': {
                        'type': 'object',
                        'properties': {
                            'anything': True,
                            'forbidden': False,
                            'empty_list': {'type': 'array', 'items': False},
                            'any_list': {'type': 'array', 'items': True},
                            'ref_any': {'$ref': '#/components/schemas/AllowAny'},
                        },
                    },
                }
            },
            paths={
                '/bag': {
                    'get': {
                        'operationId': 'getBag',
                        'responses': {
                            '200': {
                                'description': 'ok',
                                'content': {
                                    'application/json': {
                                        'schema': {'$ref': '#/components/schemas/Bag'}
                                    }
                                },
                            }
                        },
                    }
                }
            },
        )
        # Strict parsing accepts boolean schemas across properties, items, and components.
        _parse(spec)
        with caplog.at_level(logging.WARNING):
            mod = generate_package(tmp_path, 'bool_schema_pkg', spec)
        bag = mod.models.Bag(anything={'a': 1}, any_list=[1, 'two'])
        assert bag.anything == {'a': 1}
        assert bag.any_list == [1, 'two']
        assert 'Boolean `false` schema' in caplog.text

    @pytest.mark.parametrize('version', ['3.1.0', '3.2.0'])
    def test_draft07_definitions_keyword(self, version):
        """Draft-07 ``definitions`` is accepted alongside ``$defs`` (codat, #61)."""
        doc = _parse(
            _doc(
                version,
                components={
                    'schemas': {
                        'Order': {
                            'type': 'object',
                            'properties': {
                                'line': {
                                    '$ref': '#/components/schemas/Order/definitions/line'
                                }
                            },
                            'definitions': {'line': {'type': 'string'}},
                        }
                    }
                },
            )
        )
        definitions = doc.components.schemas['Order'].definitions
        assert definitions['line'].type.value == 'string'

    def test_false_schema_warns_once_per_component(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        ref = {'$ref': '#/components/schemas/RejectAll'}
        spec = _doc(
            '3.1.0',
            servers=[{'url': 'https://api.example.com'}],
            components={
                'schemas': {
                    'RejectAll': False,
                    'A': {'type': 'object', 'properties': {'x': ref, 'y': ref}},
                    'B': {
                        'type': 'object',
                        'properties': {'z': ref, 'inline': False},
                    },
                }
            },
            paths={
                '/a': {
                    'get': {
                        'operationId': 'getA',
                        'responses': {
                            '200': {
                                'description': 'ok',
                                'content': {
                                    'application/json': {
                                        'schema': {
                                            'anyOf': [
                                                {'$ref': '#/components/schemas/A'},
                                                {'$ref': '#/components/schemas/B'},
                                            ]
                                        }
                                    }
                                },
                            }
                        },
                    }
                }
            },
        )
        with caplog.at_level(logging.WARNING):
            generate_package(tmp_path, 'false_once_pkg', spec)
        warnings = [
            r.getMessage()
            for r in caplog.records
            if 'Boolean `false` schema' in r.getMessage()
        ]
        assert sorted(warnings) == [
            'Boolean `false` schema encountered for B.inline; falling back to Any.',
            'Boolean `false` schema encountered for RejectAll; falling back to Any.',
        ]


class TestUpgradeFrom31:
    def test_parsed_objects_carry_over(self):
        document = OpenAPI31.model_validate(
            _doc('3.1.1-rc', paths={'/a': {'get': _OK}}, **{'x-team': 'api'})
        )
        upgraded, warnings = document.upgrade()
        assert isinstance(upgraded, v3_2.OpenAPI)
        assert upgraded.openapi == '3.2.1-rc'
        assert upgraded.paths is document.paths
        assert upgraded.model_extra == {'x-team': 'api'}
        assert upgraded.jsonSchemaDialect.endswith('/3.2/dialect/base')
        assert warnings == []


def test_path_item_operations_cover_every_method():
    item = v3_2.PathItem.model_validate(
        {'get': _OK, 'query': _OK, 'additionalOperations': {'LINK': _OK}}
    )
    assert [method for method, _ in item.operations()] == ['get', 'query', 'link']


_ITEMS = {
    '200': {
        'description': 'ok',
        'content': {
            'application/json': {
                'schema': {'type': 'array', 'items': {'type': 'string'}}
            }
        },
    }
}

SPEC_3_2 = _doc(
    '3.2.0',
    paths={
        '/search': {
            'query': {
                'operationId': 'searchItems',
                'requestBody': {
                    'content': {
                        'application/json': {
                            'schema': {
                                'type': 'object',
                                'properties': {'q': {'type': 'string'}},
                            }
                        }
                    }
                },
                'responses': _ITEMS,
            },
            'additionalOperations': {
                'LINK': {
                    'operationId': 'linkItems',
                    'responses': {'204': {'description': 'linked'}},
                }
            },
        },
        '/filter': {
            'get': {
                'operationId': 'filterItems',
                'parameters': [
                    {
                        'name': 'filter',
                        'in': 'querystring',
                        'content': {
                            'application/x-www-form-urlencoded': {
                                'schema': {
                                    'type': 'object',
                                    'properties': {
                                        'color': {'type': 'string'},
                                        'size': {'type': 'integer'},
                                    },
                                }
                            }
                        },
                    }
                ],
                'responses': _ITEMS,
            }
        },
        '/raw': {
            'get': {
                'operationId': 'rawQuery',
                'parameters': [
                    {
                        'name': 'q',
                        'in': 'querystring',
                        'content': {'application/json': {'schema': {}}},
                    }
                ],
                'responses': _ITEMS,
            }
        },
    },
)


class TestGeneratedClient:
    @pytest.fixture
    def recorded(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING):
            pkg = generate_package(
                tmp_path, 'oas32', SPEC_3_2, base_url='https://x.test'
            )
        requests: list[httpx2.Request] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            if request.method == 'LINK':
                return httpx2.Response(204)
            return httpx2.Response(200, json=['a'])

        http = httpx2.Client(transport=httpx2.MockTransport(handler))
        yield pkg, pkg.Client(http_client=http), requests, caplog.text
        http.close()

    def test_query_method(self, recorded):
        pkg, client, requests, _ = recorded
        # The querystring parameter's model no longer takes the bare
        # ``UnnamedModel`` slot (it is ``FilterItemsFilterParam``).
        body = pkg.UnnamedModel(q='cats')
        assert pkg.search_items(body=body, client=client) == ['a']
        assert requests[-1].method == 'QUERY'
        assert json.loads(requests[-1].content) == {'q': 'cats'}

    def test_additional_operation(self, recorded):
        pkg, client, requests, _ = recorded
        pkg.link_items(client=client)
        assert (requests[-1].method, requests[-1].url.path) == ('LINK', '/search')

    def test_form_querystring_parameter_becomes_the_query(self, recorded):
        pkg, client, requests, _ = recorded
        pkg.filter_items(filter={'color': 'red', 'size': 3}, client=client)
        assert requests[-1].url.query == b'color=red&size=3'
        assert pkg.FilterItemsFilterParam(color='red').color == 'red'

    def test_other_querystring_content_is_skipped_with_a_warning(self, recorded):
        pkg, client, requests, log = recorded
        assert 'Skipping querystring parameter' in log
        pkg.raw_query(client=client)
        assert requests[-1].url.query == b''
