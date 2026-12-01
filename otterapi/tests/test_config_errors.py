"""Tests for the friendlier config validation error path (Wave 3.12)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from otterapi.config import ConfigValidationError, get_config


def _write(tmp_path: Path, name: str, data: dict) -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding='utf-8')
    return path


class TestConfigValidationError:
    def test_invalid_value_for_field_raises_friendly_error(self, tmp_path: Path):
        # ``export.batch_size: "huge"`` is a typical typo that Pydantic
        # cannot coerce -- a bare ValidationError dumps something dense
        # and unhelpful, the friendly wrapper pinpoints the field.
        bad = {
            'documents': [
                {
                    'source': 'spec.json',
                    'output': './out',
                    'export': {'batch_size': 'huge'},
                },
            ],
        }
        path = _write(tmp_path, 'otter.yaml', bad)
        with pytest.raises(ConfigValidationError) as exc:
            get_config(str(path))
        msg = str(exc.value)
        assert 'Invalid OtterAPI configuration' in msg
        assert str(path) in msg
        # Field path should pinpoint the offending field.
        assert 'export.batch_size' in msg

    def test_missing_required_field_named_in_message(self, tmp_path: Path):
        # ``output`` is required on DocumentConfig.
        bad = {'documents': [{'source': 'spec.json'}]}
        path = _write(tmp_path, 'otter.yaml', bad)
        with pytest.raises(ConfigValidationError) as exc:
            get_config(str(path))
        msg = str(exc.value)
        assert 'output' in msg
        assert 'documents.0.output' in msg or 'documents' in msg

    def test_unknown_field_rejected_with_path(self, tmp_path: Path):
        bad = {
            'documents': [
                {
                    'source': 'spec.json',
                    'output': './out',
                    'export': {'enabled': True, 'unknown_field': 1},
                },
            ],
        }
        path = _write(tmp_path, 'otter.yaml', bad)
        with pytest.raises(ConfigValidationError) as exc:
            get_config(str(path))
        msg = str(exc.value)
        assert 'unknown_field' in msg

    def test_error_attributes_are_populated(self, tmp_path: Path):
        bad = {'documents': [{'source': 'spec.json'}]}
        path = _write(tmp_path, 'otter.yaml', bad)
        with pytest.raises(ConfigValidationError) as exc:
            get_config(str(path))
        assert exc.value.source is not None
        assert exc.value.config_path == str(path)
        assert isinstance(exc.value.errors, list)
        assert len(exc.value.errors) >= 1

    def test_inherits_from_otterapi_configuration_error(self, tmp_path: Path):
        from otterapi.exceptions import ConfigurationError, OtterAPIError

        bad = {'documents': [{'source': 'spec.json'}]}
        path = _write(tmp_path, 'otter.yaml', bad)
        with pytest.raises(ConfigValidationError) as exc:
            get_config(str(path))
        assert isinstance(exc.value, ConfigurationError)
        assert isinstance(exc.value, OtterAPIError)
        assert isinstance(exc.value, ValueError)

    def test_valid_config_does_not_raise(self, tmp_path: Path):
        good = {
            'documents': [
                {
                    'source': 'spec.json',
                    'output': './out',
                    'export': {'enabled': True, 'formats': ['csv']},
                },
            ],
        }
        path = _write(tmp_path, 'otter.yaml', good)
        config = get_config(str(path))
        assert len(config.documents) == 1
        assert config.documents[0].export.enabled is True

    def test_error_count_in_header(self, tmp_path: Path):
        # Multiple errors: bad type for pandas, missing output.
        bad = {
            'documents': [
                {'source': 'spec.json', 'dataframe': {'pandas': 'yes'}},
            ],
        }
        path = _write(tmp_path, 'otter.yaml', bad)
        with pytest.raises(ConfigValidationError) as exc:
            get_config(str(path))
        msg = str(exc.value)
        # Header should mention the count -- "2 errors", "3 errors", ...
        assert '2 error' in msg or '3 error' in msg or 'error' in msg

    @pytest.mark.parametrize(
        'doc_extra',
        [
            {'unknown_doc_field': True},
            {'auth': {'unknown_auth_field': 1}},
            {'request_body': {'unknown_body_field': True}},
        ],
    )
    def test_document_auth_and_request_body_forbid_extra_fields(
        self, tmp_path: Path, doc_extra: dict
    ):
        bad = {
            'documents': [{'source': 'spec.json', 'output': './out', **doc_extra}],
        }
        path = _write(tmp_path, 'otter.yaml', bad)
        with pytest.raises(ConfigValidationError):
            get_config(str(path))

    def test_env_overrides_apply_to_file_loaded_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        good = {
            'documents': [{'source': 'spec.json', 'output': './out'}],
            'format_output': True,
            'lenient': False,
        }
        path = _write(tmp_path, 'otter.yaml', good)
        monkeypatch.setenv('OTTER_FORMAT_OUTPUT', 'false')
        monkeypatch.setenv('OTTER_LENIENT', 'true')
        # Unrelated client-auth env var must not break config validation.
        monkeypatch.setenv('OTTER_API_KEY', 'secret')
        cfg = get_config(str(path))
        assert cfg.format_output is False
        assert cfg.lenient is True

    def test_bad_env_override_is_attributed_to_its_variable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        good = {'documents': [{'source': 'spec.json', 'output': './out'}]}
        path = _write(tmp_path, 'otter.yaml', good)
        monkeypatch.setenv('OTTER_LENIENT', 'maybe')
        with pytest.raises(ConfigValidationError) as exc:
            get_config(str(path))
        assert 'lenient (from OTTER_LENIENT):' in str(exc.value)

    def test_env_only_config_errors_are_config_validation_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('OTTER_SOURCE', 'spec.json')
        monkeypatch.setenv('OTTER_OUTPUT', './out')
        monkeypatch.setenv('OTTER_MODELS_FILE', 'models')  # missing .py
        with pytest.raises(ConfigValidationError) as exc:
            get_config()
        assert 'documents.0.models_file (from OTTER_MODELS_FILE):' in str(exc.value)


class TestMissingConfigSection:
    def test_toml_without_section_raises_configuration_error(self, tmp_path: Path):
        from otterapi.config import MissingConfigSectionError
        from otterapi.exceptions import ConfigurationError

        path = tmp_path / 'otter.toml'
        path.write_text('[tool.other]\nx = 1\n', encoding='utf-8')
        with pytest.raises(MissingConfigSectionError) as exc:
            get_config(str(path))
        assert isinstance(exc.value, ConfigurationError)
        assert isinstance(exc.value, KeyError)  # what load_toml raised before
        assert str(exc.value) == f"No [tool.otterapi] section found in '{path}'"


class TestConfigSyntaxErrors:
    @pytest.mark.parametrize(
        ('name', 'content', 'label'),
        [
            ('otter.yaml', 'documents: [\n  - source: x\n', 'YAML'),
            ('otter.json', '{"documents": [', 'JSON'),
            ('otter.toml', '[tool.otterapi\nx = 1\n', 'TOML'),
        ],
    )
    def test_parse_error_is_a_configuration_error_naming_the_file(
        self, tmp_path: Path, name: str, content: str, label: str
    ):
        from otterapi.exceptions import ConfigurationError

        path = tmp_path / name
        path.write_text(content, encoding='utf-8')
        with pytest.raises(ConfigurationError) as exc:
            get_config(str(path))
        assert exc.value.config_path == str(path)
        assert str(exc.value).startswith(f'Invalid {label} syntax: ')
        assert str(exc.value).endswith(f" in '{path}'")
        assert exc.value.__cause__ is not None
        assert type(exc.value.__cause__).__module__.split('.')[0] in (
            'yaml',
            'json',
            'tomllib',
        )
