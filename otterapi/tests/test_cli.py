"""Tests for CLI config resolution, init output formats, and version output."""

from __future__ import annotations

import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from otterapi.cli import _render_toml_config, _resolve_codegen_config, app
from otterapi.config import CodegenConfig, DocumentConfig, get_config

runner = CliRunner()


class TestCLIInit:
    @pytest.mark.parametrize('filename', ['otter.yml', 'otter.json', 'otter.toml'])
    def test_init_writes_valid_config_for_format(self, tmp_path: Path, filename: str):
        target = tmp_path / filename
        # Accept all defaults and decline adding a second document.
        result = runner.invoke(
            app,
            ['init', str(target)],
            input='\n\n\n\nn\n',
        )
        assert result.exit_code == 0, result.output
        assert target.exists()

        loaded = get_config(str(target))
        assert len(loaded.documents) == 1
        assert loaded.documents[0].output == './client'
        assert loaded.documents[0].models_file == 'models.py'
        assert loaded.documents[0].endpoints_file == 'endpoints.py'

    def test_toml_render_round_trips_nested_sections(self):
        config = {
            'generate_endpoints': True,
            'documents': [
                {
                    'source': 'https://example.test/openapi.json',
                    'output': './client',
                    'include_paths': ['/pets/*', '/stores/*'],
                    'pagination': {
                        'enabled': True,
                        'endpoints': {
                            'list_pets': {'style': 'offset', 'limit_param': 'n'},
                        },
                    },
                    'headers': {'X-Trace "id"': 'a\\b', 'empty': {}},
                    'servers': [{'url': 'https://a'}, 'https://b'],
                    'split': {'enabled': False, 'groups': []},
                    'unset': None,
                },
                {'source': 'second.yaml', 'output': './second'},
            ],
        }
        rendered = _render_toml_config(config)

        expected = dict(config)
        expected['documents'] = [
            {k: v for k, v in doc.items() if v is not None}
            for doc in config['documents']
        ]
        assert tomllib.loads(rendered) == {'tool': {'otterapi': expected}}

    def test_toml_render_round_trips_non_bmp_and_control_characters(self):
        config = {
            'source': 'spec \U0001f9a6.yaml',
            'headers': {'k\U0001f9a6\x7f': 'tab\tnl\nnul\x00del\x7fbell\x07'},
        }
        rendered = _render_toml_config(config)
        assert tomllib.loads(rendered) == {'tool': {'otterapi': config}}

    def test_toml_render_drops_none_inside_lists_like_top_level_none(self):
        config = {'include_paths': ['/a', None, '/b'], 'nested': [[None], {'x': 1}]}
        rendered = _render_toml_config(config)
        assert tomllib.loads(rendered) == {
            'tool': {
                'otterapi': {'include_paths': ['/a', '/b'], 'nested': [[], {'x': 1}]}
            }
        }


class TestResolveCodegenConfig:
    def test_paths_are_relative_to_the_config_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        folder = tmp_path / 'sub'
        folder.mkdir()
        (folder / 'otter.yml').write_text(
            'documents:\n'
            '  - source: ../spec.json\n'
            '    output: client\n'
            '  - source: https://example.test/spec.json\n'
            '    output: memory://bucket/generated\n'
        )

        cfg = _resolve_codegen_config('sub/otter.yml', None, None, 'https://api.test')

        local, remote = cfg.documents
        assert Path(local.source).resolve() == tmp_path / 'spec.json'
        assert Path(local.output).resolve() == folder / 'client'
        assert remote.source == 'https://example.test/spec.json'
        assert remote.output == 'memory://bucket/generated'
        assert local.base_url == remote.base_url == 'https://api.test'

    def test_cli_and_environment_paths_stay_relative_to_cwd(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('OTTER_SOURCE', 'spec.json')
        monkeypatch.setenv('OTTER_OUTPUT', 'client')
        for cfg in (
            _resolve_codegen_config('sub/otter.yml', 'spec.json', 'client'),
            _resolve_codegen_config(None, None, None),
        ):
            assert Path(cfg.documents[0].source).resolve() == tmp_path / 'spec.json'
            assert Path(cfg.documents[0].output).resolve() == tmp_path / 'client'

    def test_base_url_override_does_not_mutate_loaded_models(self):
        original_doc = DocumentConfig(
            source='spec.yaml', output='./out', base_url='https://old.example.com'
        )
        original_cfg = CodegenConfig(documents=[original_doc])

        with patch('otterapi.cli.get_config', return_value=original_cfg):
            resolved = _resolve_codegen_config(
                config='otter.yml',
                source=None,
                output=None,
                base_url='https://new.example.com',
            )

        assert resolved.documents[0].base_url == 'https://new.example.com'
        assert original_doc.base_url == 'https://old.example.com'


class TestCLIVersion:
    def test_version_subcommand_and_flag_match(self):
        flag_res = runner.invoke(app, ['--version'])
        cmd_res = runner.invoke(app, ['version'])
        assert flag_res.exit_code == 0
        assert cmd_res.exit_code == 0
        assert flag_res.output == cmd_res.output
        assert 'otterapi version:' in cmd_res.output

    def test_version_comes_from_the_installed_distribution(self):
        # The build writes no _version.py, so the version must come from the
        # distribution metadata rather than falling back to "unknown".
        import otterapi

        assert otterapi.__version__ != 'unknown'
        assert otterapi.__version__ in runner.invoke(app, ['version']).output


class TestCLIErrors:
    def test_early_exit_prints_only_its_own_message(self):
        result = runner.invoke(app, ['generate', '-s', 'api.yaml'])
        assert result.exit_code == 1
        assert 'Both --source and --output' in result.output
        assert 'Error: 1' not in result.output

    def test_square_brackets_in_error_text_are_printed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # Rich would otherwise parse "[tool.otterapi]" as markup and drop it.
        (tmp_path / 'bad.toml').write_text('foo = 1\n', encoding='utf-8')
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, ['generate', '-c', 'bad.toml'])
        assert result.exit_code == 1
        assert '[tool.otterapi]' in result.output


def test_config_syntax_error_is_reported_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / 'otter.json').write_text('{"documents": [', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ['generate', '-c', 'otter.json'])
    assert result.exit_code == 1
    output = ' '.join(result.output.split())  # undo Rich's line wrapping
    assert 'Error: Invalid JSON syntax: ' in output
    assert "in 'otter.json'" in output
    assert 'Traceback' not in result.output
