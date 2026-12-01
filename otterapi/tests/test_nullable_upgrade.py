"""Tests for the v3.0 ``nullable: true`` upgrade path.

It must reach the same Pydantic annotation shape as v3.1+'s
``type: [..., "null"]``.

The audit flagged these as handled differently; this file verifies they
produce byte-identical output today so the Wave 1.1/1.2 correctness
fixes can't be worked around by staying on a 3.0 spec.
"""

from __future__ import annotations

import ast
import importlib

from pydantic import TypeAdapter

from otterapi.codegen.types import TypeGenerator
from otterapi.openapi import UniversalOpenAPI
from otterapi.openapi.v3_2.v3_2 import OpenAPI
from otterapi.tests.helpers import generate_package


def _typegen_from(spec: dict) -> TypeGenerator:
    openapi = TypeAdapter(UniversalOpenAPI).validate_python(spec)
    doc = openapi.root
    while not isinstance(doc, OpenAPI):
        doc, _ = doc.upgrade()
    return TypeGenerator(doc)


def _emit_user(spec: dict) -> str:
    typegen = _typegen_from(spec)
    assert typegen.openapi is not None and typegen.openapi.components is not None
    schemas = typegen.openapi.components.schemas
    assert schemas is not None
    user_schema = schemas['User']
    user = typegen.schema_to_type(user_schema, 'User')
    assert user.implementation_ast is not None
    return ast.unparse(ast.fix_missing_locations(user.implementation_ast))


V3_0_SPEC = {
    'openapi': '3.0.0',
    'info': {'title': 'v3.0 nullable', 'version': '1.0.0'},
    'paths': {},
    'components': {
        'schemas': {
            'User': {
                'type': 'object',
                'required': ['id'],
                'properties': {
                    'id': {'type': 'integer'},
                    'email': {'type': 'string', 'nullable': True},
                    'nickname': {'type': 'string', 'nullable': True},
                },
            },
        },
    },
}


V3_1_SPEC = {
    'openapi': '3.1.0',
    'info': {'title': 'v3.1 type-array', 'version': '1.0.0'},
    'paths': {},
    'components': {
        'schemas': {
            'User': {
                'type': 'object',
                'required': ['id'],
                'properties': {
                    'id': {'type': 'integer'},
                    'email': {'type': ['string', 'null']},
                    'nickname': {'type': ['string', 'null']},
                },
            },
        },
    },
}


# A Swagger 2.0 spec whose scalar array items carry a JSON-Schema type
# array with a ``null`` member (``["string", "null"]``). Swagger 2.0 has no
# ``type`` array concept, so the v2 -> v3.0 converter must fold the ``null``
# into ``nullable: true`` instead of discarding it. Regression guard for the
# bug where the item type collapsed to the first non-null member and the
# nullability was silently dropped, which would have forced a ``list[Any]``
# workaround instead of the properly-typed ``list[str | None]``.
V2_NULLABLE_ITEM_SPEC = {
    'swagger': '2.0',
    'info': {'title': 'v2 nullable array items', 'version': '1.0.0'},
    'paths': {},
    'definitions': {
        'User': {
            'type': 'object',
            'required': ['id'],
            'properties': {
                'id': {'type': 'integer'},
                'tags': {
                    'type': 'array',
                    'items': {'type': ['string', 'null']},
                },
            },
        },
    },
}


class TestNullableUpgrade:
    def test_v3_0_nullable_emits_optional_annotation(self):
        source = _emit_user(V3_0_SPEC)
        assert 'email: str | None' in source
        assert 'nickname: str | None' in source

    def test_v3_1_type_array_emits_optional_annotation(self):
        source = _emit_user(V3_1_SPEC)
        assert 'email: str | None' in source
        assert 'nickname: str | None' in source

    def test_v3_0_and_v3_1_produce_equivalent_field_shape(self):
        v3_0 = _emit_user(V3_0_SPEC)
        v3_1 = _emit_user(V3_1_SPEC)
        # Strip docstrings / class names so the comparison is structural.
        # Both specs must emit the same nullable annotation for the two
        # fields that differ only in how they spell "nullable".
        for field in ('email', 'nickname'):
            v0_line = next(
                line for line in v3_0.splitlines() if line.strip().startswith(field)
            )
            v1_line = next(
                line for line in v3_1.splitlines() if line.strip().startswith(field)
            )
            assert v0_line == v1_line


class TestNullableWithoutTypeDoesNotCrash:
    """``nullable: true`` without a primitive ``type`` must not crash.

    v3.0 allows it. A bare ``{nullable: true}`` stays type-less (so ``Any``);
    with a composition the upgrader promotes it to ``type: [null]`` and the
    TypeGenerator wraps the composition ``| None``.
    """

    def test_nullable_without_type_upgrades_cleanly(self):
        spec = {
            'openapi': '3.0.0',
            'info': {'title': 'test', 'version': '1.0.0'},
            'paths': {},
            'components': {
                'schemas': {
                    'User': {
                        'type': 'object',
                        'required': ['id'],
                        'properties': {
                            'id': {'type': 'integer'},
                            'maybe': {'nullable': True},
                        },
                    },
                },
            },
        }
        # Must not raise. The generator may rename the inline schema to
        # UnnamedModel when the title isn't set -- we only check that
        # codegen produces a syntactically valid class with the two
        # expected fields.
        source = _emit_user(spec)
        parsed = ast.parse(source)
        class_def = next(node for node in parsed.body if isinstance(node, ast.ClassDef))
        field_names = {
            node.target.id
            for node in class_def.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        assert field_names == {'id', 'maybe'}

    def test_bare_nullable_accepts_any_value(self):
        """``{nullable: true}`` alone allows any value, not only ``null``."""
        spec = {
            'openapi': '3.0.0',
            'info': {'title': 'test', 'version': '1.0.0'},
            'paths': {},
            'components': {
                'schemas': {
                    'User': {
                        'type': 'object',
                        'properties': {'maybe': {'nullable': True}},
                    },
                },
            },
        }
        source = _emit_user(spec)
        assert 'maybe: Any' in source


class TestV2NullableArrayItems:
    """A Swagger 2.0 nullable scalar array survives the upgrade chain.

    Items carrying a ``["string", "null"]`` type array must come out of
    v2 -> v3.0 -> v3.1 as ``list[str | None]``.

    The v2 -> v3.0 converter previously collapsed the item type to the first
    non-null member and discarded ``null`` outright, which meant a
    null-polluted vendor array could only be tolerated by degrading the item
    type to ``Any`` (``list[Any]``). Folding ``null`` into ``nullable: true``
    keeps full typing while remaining null-tolerant.
    """

    def test_v2_nullable_scalar_array_emits_list_optional(self):
        source = _emit_user(V2_NULLABLE_ITEM_SPEC)
        assert 'tags: list[str | None]' in source

    def test_v2_nullable_scalar_array_does_not_degrade_to_any(self):
        source = _emit_user(V2_NULLABLE_ITEM_SPEC)
        assert 'list[Any]' not in source
        # The element type must be preserved, not silently dropped to ``str``.
        assert 'tags: list[str]' not in source


def _composition_spec(version: str, properties: dict) -> dict:
    return {
        'openapi': version,
        'info': {'title': 'nullable composition', 'version': '1.0.0'},
        'paths': {},
        'components': {
            'schemas': {
                'Pet': {'type': 'object', 'properties': {'name': {'type': 'string'}}},
                'User': {'type': 'object', 'properties': properties},
            },
        },
    }


PET_REF = {'$ref': '#/components/schemas/Pet'}


class TestNullableComposition:
    """A nullable ``anyOf``/``oneOf``/``allOf`` keeps its members.

    The 3.0 upgrade folds ``nullable: true`` on a type-less schema into
    ``type: [null]``; the composition must still be typed, plus ``None``.
    """

    def test_v3_0_nullable_composition_keeps_members(self):
        source = _emit_user(
            _composition_spec(
                '3.0.3',
                {
                    'single': {'anyOf': [PET_REF], 'nullable': True},
                    'any': {'anyOf': [PET_REF, {'type': 'string'}], 'nullable': True},
                    'one': {'oneOf': [PET_REF, {'type': 'string'}], 'nullable': True},
                    'all': {'allOf': [PET_REF], 'nullable': True},
                },
            )
        )
        assert 'single: Pet | None' in source
        assert 'any: Pet | str | None' in source
        assert 'one: Pet | str | None' in source
        assert 'all: Pet | None' in source

    def test_v3_1_null_member_composition(self):
        source = _emit_user(
            _composition_spec(
                '3.1.0',
                {
                    'any': {'anyOf': [PET_REF, {'type': 'string'}, {'type': 'null'}]},
                    'typed': {
                        'type': ['object', 'null'],
                        'oneOf': [PET_REF, {'type': 'string'}],
                    },
                },
            )
        )
        assert 'any: Pet | str | None' in source
        assert 'typed: Pet | str | None' in source


class TestAllOfBaseReusesBuiltModel:
    """An ``allOf`` ``$ref`` base must reuse the already-built model.

    Rebuilding it gave a second build whose nullable-union field came out
    differently, so the copy was registered as ``BA`` and ``B`` subclassed it
    instead of ``A`` (seen on Airflow's ``DAGDetail``/``DAG``).
    """

    def test_allof_ref_base_is_the_cached_model(self, tmp_path):
        def op(name: str) -> dict:
            response = {
                '200': {
                    'description': 'ok',
                    'content': {
                        'application/json': {
                            'schema': {'$ref': f'#/components/schemas/{name}'}
                        }
                    },
                }
            }
            return {'get': {'operationId': f'get{name}', 'responses': response}}

        spec = {
            'openapi': '3.0.0',
            'info': {'title': 'allof base', 'version': '1.0.0'},
            'servers': [{'url': 'https://example.com'}],
            'paths': {'/a': op('A'), '/b': op('B')},
            'components': {
                'schemas': {
                    'A': {
                        'type': 'object',
                        'properties': {'s': {'$ref': '#/components/schemas/S'}},
                    },
                    'B': {
                        'allOf': [
                            {'$ref': '#/components/schemas/A'},
                            {
                                'type': 'object',
                                'properties': {'extra': {'type': 'string'}},
                            },
                        ]
                    },
                    'S': {
                        'nullable': True,
                        'anyOf': [
                            {'$ref': '#/components/schemas/N'},
                            {'$ref': '#/components/schemas/M'},
                        ],
                    },
                    'N': {
                        'type': 'object',
                        'nullable': True,
                        'properties': {'n': {'type': 'string'}},
                    },
                    'M': {'type': 'object', 'properties': {'m': {'type': 'string'}}},
                }
            },
        }
        generate_package(tmp_path, 'allof_base_pkg', spec)
        models = importlib.import_module('allof_base_pkg.models')
        assert not hasattr(models, 'BA')
        assert issubclass(models.B, models.A)
