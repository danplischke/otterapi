"""Tests for CLI config resolution, init output formats, and version output."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from otterapi.cli import _resolve_codegen_config, app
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


class TestResolveCodegenConfig:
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
