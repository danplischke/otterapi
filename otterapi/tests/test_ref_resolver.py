"""Tests for unified $ref resolution and cycle protection in SchemaResolver."""

from __future__ import annotations

import logging

import pytest

from otterapi.codegen.schema import SchemaResolver
from otterapi.exceptions import SchemaReferenceError
from otterapi.openapi.v3_2.v3_2 import (
    Components,
    Info,
    OpenAPI,
    Parameter,
    Reference,
    RequestBody,
    Response,
    Schema,
)


def _doc(components: Components) -> OpenAPI:
    return OpenAPI(
        openapi='3.2.0',
        info=Info(title='Refs', version='1.0'),
        components=components,
    )


class TestSchemaResolverChainingAndCycles:
    def test_follows_chained_schema_refs_and_keeps_outer_name(self):
        doc = _doc(
            Components(
                schemas={
                    'Alias': Reference(**{'$ref': '#/components/schemas/Target'}),
                    'Target': Schema(type='string'),
                }
            )
        )
        resolver = SchemaResolver(doc)
        schema, name = resolver.resolve_reference(
            Reference(**{'$ref': '#/components/schemas/Alias'})
        )
        assert schema.type is not None
        assert schema.type.value == 'string'
        assert name == 'Alias'

    def test_cyclic_schema_ref_raises_schema_reference_error(self):
        doc = _doc(
            Components(
                schemas={
                    'A': Reference(**{'$ref': '#/components/schemas/B'}),
                    'B': Reference(**{'$ref': '#/components/schemas/A'}),
                }
            )
        )
        resolver = SchemaResolver(doc)
        with pytest.raises(SchemaReferenceError, match='Circular'):
            resolver.resolve_reference(Reference(**{'$ref': '#/components/schemas/A'}))

    def test_cyclic_parameter_ref_returns_none_with_warning(
        self, caplog: pytest.LogCaptureFixture
    ):
        doc = _doc(
            Components(
                parameters={
                    'P1': Reference(**{'$ref': '#/components/parameters/P2'}),
                    'P2': Reference(**{'$ref': '#/components/parameters/P1'}),
                }
            )
        )
        resolver = SchemaResolver(doc)
        with caplog.at_level(logging.WARNING):
            result = resolver.resolve_parameter(
                Reference(**{'$ref': '#/components/parameters/P1'})
            )
        assert result is None
        assert 'Circular' in caplog.text

    def test_chained_component_refs_resolve(self):
        param = Parameter(name='q', **{'in': 'query'}, schema=Schema(type='string'))
        resp = Response(description='ok')
        body = RequestBody(content={})
        doc = _doc(
            Components(
                parameters={
                    'P1': Reference(**{'$ref': '#/components/parameters/P2'}),
                    'P2': param,
                },
                responses={
                    'R1': Reference(**{'$ref': '#/components/responses/R2'}),
                    'R2': resp,
                },
                requestBodies={
                    'B1': Reference(**{'$ref': '#/components/requestBodies/B2'}),
                    'B2': body,
                },
            )
        )
        resolver = SchemaResolver(doc)
        assert (
            resolver.resolve_parameter(
                Reference(**{'$ref': '#/components/parameters/P1'})
            )
            is param
        )
        assert (
            resolver.resolve_response(
                Reference(**{'$ref': '#/components/responses/R1'})
            )
            is resp
        )
        assert (
            resolver.resolve_request_body(
                Reference(**{'$ref': '#/components/requestBodies/B1'})
            )
            is body
        )

    def test_rejects_deep_subpath_schema_pointer(self):
        doc = _doc(Components(schemas={'Pet': Schema(type='object')}))
        resolver = SchemaResolver(doc)
        with pytest.raises(SchemaReferenceError, match='Unsupported reference path'):
            resolver.resolve_reference(
                Reference(**{'$ref': '#/components/schemas/Pet/properties/id'})
            )

    @pytest.mark.parametrize(
        'ref',
        [
            'other.yaml#/components/schemas/Pet',
            './other.yaml#/components/schemas/Pet',
            '../shared/pet.json',
        ],
    )
    def test_file_references_get_a_bundling_hint(self, ref):
        resolver = SchemaResolver(_doc(Components(schemas={})))
        with pytest.raises(SchemaReferenceError, match='File references are not yet'):
            resolver.resolve_reference(Reference(**{'$ref': ref}))

    def test_type_generator_referenced_type_name_handles_missing_ref(self):
        from otterapi.codegen.types import TypeGenerator

        doc = _doc(Components(schemas={}))
        tg = TypeGenerator(openapi=doc)
        assert (
            tg._referenced_type_name(
                Reference(**{'$ref': '#/components/schemas/Missing'})
            )
            is None
        )

    def test_resolves_boolean_schema_directly_and_via_ref(self):
        from otterapi.codegen.types import TypeGenerator
        from otterapi.openapi.v3_2.v3_2 import Discriminator

        doc = _doc(
            Components(
                schemas={
                    'AllowAny': True,
                    'Tagged': Schema(
                        oneOf=[Reference(**{'$ref': '#/components/schemas/AllowAny'})],
                        discriminator=Discriminator(propertyName='kind'),
                    ),
                }
            )
        )
        resolver = SchemaResolver(doc)
        assert resolver.resolve_reference(True) == (True, None)
        assert resolver.resolve_reference(
            Reference(**{'$ref': '#/components/schemas/AllowAny'})
        ) == (True, 'AllowAny')

        tg = TypeGenerator(openapi=doc)
        assert tg._discriminator_is_literal(doc.components.schemas['Tagged']) is False
        assert tg._collect_discriminator_tags() == {}


def test_schema_alias_chain_reuses_the_target_model(tmp_path):
    """``UserAlias: {$ref: User}`` is ``UserAlias = User``, not a copy (#61)."""
    import ast
    import importlib

    from otterapi.tests.helpers import generate_package

    def ref(name: str) -> dict:
        return {'$ref': f'#/components/schemas/{name}'}

    spec = {
        'openapi': '3.1.0',
        'info': {'title': 'T', 'version': '1'},
        'paths': {
            '/u': {
                'get': {
                    'operationId': 'getUsers',
                    'responses': {
                        '200': {
                            'description': 'ok',
                            'content': {
                                'application/json': {
                                    'schema': {
                                        'type': 'array',
                                        'items': {
                                            'anyOf': [
                                                ref('A'),
                                                ref('Holder'),
                                                ref('User'),
                                            ]
                                        },
                                    }
                                }
                            },
                        }
                    },
                }
            }
        },
        'components': {
            'schemas': {
                'User': {'type': 'object', 'properties': {'id': {'type': 'string'}}},
                'UserAlias': ref('User'),
                'B': ref('UserAlias'),
                'A': ref('B'),
                'Holder': {
                    'type': 'object',
                    'properties': {'u': ref('UserAlias'), 'v': ref('User')},
                },
            }
        },
    }
    pkg = generate_package(tmp_path, 'alias_chain', spec, base_url='https://x.test')
    models = importlib.import_module('alias_chain.models')
    tree = ast.parse(open(models.__file__, encoding='utf-8').read())
    classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    assert 'User' in classes
    assert not {'UserAlias', 'A', 'B'} & set(classes)
    assert models.UserAlias is models.A is models.B is models.User
    assert pkg.UserAlias is models.User
    holder = models.Holder.model_validate({'u': {'id': '1'}, 'v': {'id': '2'}})
    assert type(holder.u) is type(holder.v) is models.User
    endpoints = importlib.import_module('alias_chain.endpoints')
    assert endpoints.get_users.__annotations__['return'] == 'list[User | Holder]'
