"""Endpoint naming: rename rules, overrides, path-version routing (issue #30)."""

from __future__ import annotations

import pytest

from otterapi.codegen.naming import AssignedName, NamedOperation, assign_names
from otterapi.config import NamingConfig, VersioningConfig
from otterapi.exceptions import ConfigurationError

STRIP_V = NamingConfig(rules=[{'pattern': r'_v\d+(?=_|$)', 'replace': ''}])


def _ops(*specs: tuple[str, str]) -> list[NamedOperation]:
    return [NamedOperation(raw_name=n, method='get', path=p) for n, p in specs]


def test_no_config_keeps_historical_numbering() -> None:
    ops = _ops(('list', '/a'), ('list', '/b'), ('list_2', '/c'), ('List', '/d'))
    names = [a.fn_name for a in assign_names(ops, NamingConfig(), None)]
    assert names == ['list', 'list_2', 'list_2_2', 'list_3']


def test_rules_apply_in_order_and_overrides_win() -> None:
    naming = NamingConfig(
        rules=[
            {'pattern': '^api_', 'replace': ''},
            {'pattern': r'_v(\d+)$', 'replace': r'_version\1'},
        ],
        overrides={'api_special_v9': 'special'},
    )
    ops = _ops(('api_users_v2', '/u'), ('api_special_v9', '/s'))
    names = [a.fn_name for a in assign_names(ops, naming, None)]
    assert names == ['users_version2', 'special']


def test_collision_created_by_a_rename_is_an_error() -> None:
    ops = _ops(('get_x', '/x'), ('get_x_v2', '/x2'))
    with pytest.raises(ConfigurationError, match="function name 'get_x'"):
        assign_names(ops, STRIP_V, None)


def test_collision_without_distinct_versions_is_an_error() -> None:
    ops = _ops(('get_x', '/v1/x'), ('get_x_v2', '/v1/y'))
    with pytest.raises(ConfigurationError, match='naming.overrides'):
        assign_names(ops, STRIP_V, VersioningConfig())


def test_newest_version_keeps_the_name_older_go_to_submodule() -> None:
    ops = _ops(
        ('get_x', '/api/x/v1/by-id'),
        ('get_x_v3', '/api/x/v3/by-id'),
        ('get_x_v2', '/api/x/v2/by-id'),
        ('only_v1', '/api/y/v1/z'),
    )
    assert assign_names(ops, STRIP_V, VersioningConfig()) == [
        AssignedName('get_x', legacy_version=1, config_key='get_x_v1'),
        AssignedName('get_x'),
        AssignedName('get_x', legacy_version=2, config_key='get_x_v2'),
        AssignedName('only'),  # exists in one version only: stays put
    ]


def test_suffix_mode_keeps_older_versions_in_the_module() -> None:
    ops = _ops(('get_x', '/v1/x'), ('get_x_v2', '/v2/x'))
    names = assign_names(ops, STRIP_V, VersioningConfig(legacy='suffix'))
    assert [a.fn_name for a in names] == ['get_x_v1', 'get_x']
    assert all(a.legacy_version is None for a in names)


def test_versioning_without_rules_routes_reused_operation_ids() -> None:
    ops = _ops(('get_x', '/v1/x'), ('get_x', '/v2/x'))
    names = assign_names(ops, NamingConfig(), VersioningConfig())
    assert names[1] == AssignedName('get_x')
    assert names[0].legacy_version == 1


def test_legacy_config_key_clashing_with_a_real_name_is_an_error() -> None:
    ops = _ops(('get_x', '/v1/x'), ('get_x_v2', '/v2/x'), ('get_x_v1_', '/z'))
    naming = NamingConfig(
        rules=[{'pattern': r'_v2$', 'replace': ''}],
        overrides={'get_x_v1_': 'get_x_v1'},
    )
    with pytest.raises(ConfigurationError, match='config key'):
        assign_names(ops, naming, VersioningConfig())


@pytest.mark.parametrize(
    ('pattern', 'message'),
    [('(?P<v>\\d+)', 'P<version>'), ('(', 'invalid regular expression')],
)
def test_path_pattern_is_validated(pattern: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        VersioningConfig(path_pattern=pattern)


@pytest.mark.parametrize('name', ['not-valid', 'class', 'from'])
def test_override_must_be_a_non_keyword_identifier(name: str) -> None:
    with pytest.raises(ValueError, match='not a valid function name'):
        NamingConfig(overrides={'op': name})


def test_operation_id_starting_with_a_digit_becomes_an_identifier() -> None:
    ops = _ops(('2fa', '/2fa'), ('2FA_reset', '/reset'))
    names = [a.fn_name for a in assign_names(ops, NamingConfig(), None)]
    assert names == ['n2fa', 'n2_fa_reset']
    assert all(name.isidentifier() for name in names)


def test_operation_id_without_ascii_falls_back_to_the_path_name() -> None:
    ops = [NamedOperation(raw_name='認証', method='post', path='/auth/{id}/login')]
    names = [a.fn_name for a in assign_names(ops, NamingConfig(), None)]
    assert names == ['post_auth_id_login']


def test_unusable_operation_ids_generate_an_importable_client(tmp_path) -> None:
    from otterapi.tests.helpers import generate_package

    ok = {'200': {'description': 'ok'}}
    spec = {
        'openapi': '3.1.0',
        'info': {'title': 'T', 'version': '1'},
        'paths': {
            '/2fa': {'post': {'operationId': '2fa', 'responses': ok}},
            '/login': {'post': {'operationId': '認証', 'responses': ok}},
        },
    }
    mod = generate_package(
        tmp_path, 'unusable_ids', spec, base_url='https://x.test', format_output=False
    )
    assert callable(mod.n2fa)
    assert callable(mod.post_login)


def _model_classes(tmp_path, package: str, spec: dict) -> set[str]:
    import ast

    from otterapi.tests.helpers import generate

    out = generate(spec, tmp_path / package, base_url='https://x.test')
    tree = ast.parse((out / 'models.py').read_text(encoding='utf-8'))
    return {node.name for node in tree.body if isinstance(node, ast.ClassDef)}


def _object(prop: str) -> dict:
    return {'type': 'object', 'properties': {prop: {'type': 'string'}}}


def test_inline_parameter_models_are_named_after_operation_and_parameter(
    tmp_path,
) -> None:
    ok = {'200': {'description': 'ok'}}
    spec = {
        'openapi': '3.1.0',
        'info': {'title': 'T', 'version': '1'},
        'paths': {
            '/users/{id}': {
                'parameters': [
                    {
                        'name': 'id',
                        'in': 'path',
                        'required': True,
                        'schema': {'type': 'string'},
                    },
                    {'name': 'scope', 'in': 'query', 'schema': _object('s')},
                ],
                'get': {
                    'operationId': 'getUser',
                    'parameters': [
                        {'name': 'filter', 'in': 'query', 'schema': _object('a')},
                        {
                            'name': 'meta-data',
                            'in': 'query',
                            'content': {'application/json': {'schema': _object('b')}},
                        },
                        {'$ref': '#/components/parameters/Paging'},
                    ],
                    'responses': ok,
                },
            }
        },
        'components': {
            'parameters': {
                'Paging': {'name': 'page', 'in': 'query', 'schema': _object('p')}
            }
        },
    }
    first = _model_classes(tmp_path, 'inline_params', spec)
    assert {
        'GetUserFilterParam',
        'GetUserMetaDataParam',
        'PagingParam',
        'UsersIdScopeParam',
    } <= first
    assert not any(name.startswith('UnnamedModel') for name in first)

    # A new inline parameter elsewhere does not rename the existing models.
    spec['paths']['/a'] = {
        'get': {
            'operationId': 'aFirst',
            'parameters': [{'name': 'q', 'in': 'query', 'schema': _object('z')}],
            'responses': ok,
        }
    }
    second = _model_classes(tmp_path, 'inline_params_2', spec)
    assert second == first | {'AFirstQParam'}
