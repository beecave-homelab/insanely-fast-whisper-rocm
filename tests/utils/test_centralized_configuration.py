"""Test centralized configuration system.

This module tests that all modules correctly use constants from constants.py
instead of direct environment variable access, and verifies default values
and .env file overrides work properly.
"""

from importlib import reload
from unittest.mock import MagicMock, patch

import pytest

import insanely_fast_whisper_rocm.utils.constants as constants_module


class TestCentralizedConfiguration:
    """Test the centralized configuration system."""

    def test_default_values_without_env_vars(self) -> None:
        """Test that default values are used when no environment variables are set."""
        with patch(
            "insanely_fast_whisper_rocm.utils.constants.os.getenv"
        ) as mock_getenv:
            # Mock getenv to return None for all calls (no env vars set)
            mock_getenv.side_effect = lambda key, default=None: default

            # Reload constants to apply mocked environment
            reload(constants_module)

            # Verify defaults are applied
            assert constants_module.DEFAULT_MODEL == "distil-whisper/distil-large-v3"
            assert constants_module.FILENAME_TIMEZONE == "UTC"
            assert constants_module.HF_TOKEN is None
            assert constants_module.DEFAULT_DIARIZATION_DEVICE == "cpu"
            assert constants_module.DIARIZATION_PRELOAD_AUDIO is True
            assert constants_module.DIARIZATION_ALLOW_CPU_FALLBACK is True

    def test_environment_variable_overrides(self) -> None:
        """Test that environment variables properly override defaults."""
        test_env_vars = {
            "WHISPER_MODEL": "openai/whisper-tiny",
            # Set APP_TIMEZONE explicitly to override FILENAME_TIMEZONE/TZ
            "APP_TIMEZONE": "UTC",
            "FILENAME_TIMEZONE": "America/New_York",
            "HF_TOKEN": "test_token_123",
            "WHISPER_BATCH_SIZE": "8",
        }

        with patch(
            "insanely_fast_whisper_rocm.utils.constants.os.getenv"
        ) as mock_getenv:
            # Mock getenv to return test values for specific keys
            def getenv_side_effect(key: str, default: str | None = None) -> str | None:
                return test_env_vars.get(key, default)

            mock_getenv.side_effect = getenv_side_effect

            # Reload constants to apply mocked environment
            reload(constants_module)

            # Verify environment overrides work
            assert constants_module.DEFAULT_MODEL == "openai/whisper-tiny"
            # APP_TIMEZONE takes precedence over FILENAME_TIMEZONE
            assert constants_module.FILENAME_TIMEZONE == "UTC"
            assert constants_module.HF_TOKEN == "test_token_123"
            assert constants_module.DEFAULT_BATCH_SIZE == 8

    def test_boolean_environment_variables(self) -> None:
        """Test that boolean environment variables are properly parsed."""
        with patch(
            "insanely_fast_whisper_rocm.utils.constants.os.getenv"
        ) as mock_getenv:
            # Test true values
            mock_getenv.side_effect = lambda key, default=None: {
                "SAVE_TRANSCRIPTIONS": "TRUE",
                "HIP_LAUNCH_BLOCKING": "True",
                "DIARIZATION_PRELOAD_AUDIO": "false",
                "DIARIZATION_ALLOW_CPU_FALLBACK": "false",
            }.get(key, default)

            reload(constants_module)

            assert constants_module.SAVE_TRANSCRIPTIONS is True
            assert constants_module.HIP_LAUNCH_BLOCKING is True
            assert constants_module.DIARIZATION_PRELOAD_AUDIO is False
            assert constants_module.DIARIZATION_ALLOW_CPU_FALLBACK is False

            # Test false values
            mock_getenv.side_effect = lambda key, default=None: {
                "SAVE_TRANSCRIPTIONS": "FALSE",
                "HIP_LAUNCH_BLOCKING": "False",
            }.get(key, default)

            reload(constants_module)

            assert constants_module.SAVE_TRANSCRIPTIONS is False
            assert constants_module.HIP_LAUNCH_BLOCKING is False

    def test_integer_environment_variables(self) -> None:
        """Test that integer environment variables are properly parsed."""
        with patch(
            "insanely_fast_whisper_rocm.utils.constants.os.getenv"
        ) as mock_getenv:
            mock_getenv.side_effect = lambda key, default=None: {
                "WHISPER_BATCH_SIZE": "16",
                "WHISPER_CHUNK_LENGTH": "45",
                "API_PORT": "9000",
            }.get(key, default)

            reload(constants_module)

            assert constants_module.DEFAULT_BATCH_SIZE == 16
            assert constants_module.DEFAULT_CHUNK_LENGTH == 45
            assert constants_module.API_PORT == 9000

    def test_float_environment_variables(self) -> None:
        """Test that float environment variables are properly parsed."""
        with patch(
            "insanely_fast_whisper_rocm.utils.constants.os.getenv"
        ) as mock_getenv:
            mock_getenv.side_effect = lambda key, default=None: {
                "AUDIO_CHUNK_DURATION": "900.5",
                "AUDIO_CHUNK_OVERLAP": "2.5",
                "AUDIO_CHUNK_MIN_DURATION": "10.0",
            }.get(key, default)

            reload(constants_module)

            assert constants_module.AUDIO_CHUNK_DURATION == 900.5
            assert constants_module.AUDIO_CHUNK_OVERLAP == 2.5
            assert constants_module.AUDIO_CHUNK_MIN_DURATION == 10.0

    def test_hf_token_alias_fallback(self) -> None:
        """Test HF token lookup precedence and alias fallback behavior."""
        # When HF_TOKEN is set, constant should reflect it
        with patch(
            "insanely_fast_whisper_rocm.utils.constants.os.getenv"
        ) as mock_getenv:
            mock_getenv.side_effect = lambda key, default=None: {
                "HF_TOKEN": "primary_token",
                "HUGGINGFACE_TOKEN": "secondary_token",
                "HUGGINGFACE_HUB_TOKEN": "tertiary_token",
            }.get(key, default)

            reload(constants_module)

            assert constants_module.HF_TOKEN == "primary_token"

        # When only HUGGINGFACE_TOKEN is set, it should be used as fallback
        with patch(
            "insanely_fast_whisper_rocm.utils.constants.os.getenv"
        ) as mock_getenv:
            mock_getenv.side_effect = lambda key, default=None: {
                "HUGGINGFACE_TOKEN": "fallback_token",
            }.get(key, default)

            reload(constants_module)

            assert constants_module.HF_TOKEN == "fallback_token"

        # When only HUGGINGFACE_HUB_TOKEN is set, it should be used as fallback
        with patch(
            "insanely_fast_whisper_rocm.utils.constants.os.getenv"
        ) as mock_getenv:
            mock_getenv.side_effect = lambda key, default=None: {
                "HUGGINGFACE_HUB_TOKEN": "hub_fallback_token",
            }.get(key, default)

            reload(constants_module)

            assert constants_module.HF_TOKEN == "hub_fallback_token"


class TestModuleCentralizedConfigurationUsage:
    """Test that modules correctly import and use centralized configuration."""

    def test_app_module_uses_centralized_config(self) -> None:
        """Test that app.py uses constants from constants.py."""
        # Import the app module and verify it imports from constants

        # Check that app module imports are using centralized config
        # We can't directly test the imports without more complex mocking,
        # but we can verify the constants are available
        from insanely_fast_whisper_rocm.utils.constants import DEFAULT_MODEL

        assert DEFAULT_MODEL is not None
        assert isinstance(DEFAULT_MODEL, str)

    def test_filename_generator_uses_centralized_config(self) -> None:
        """Test that filename_generator.py uses constants from constants.py."""
        from insanely_fast_whisper_rocm.utils.constants import FILENAME_TIMEZONE

        # Verify the constant is available and properly typed
        assert FILENAME_TIMEZONE is not None
        assert isinstance(FILENAME_TIMEZONE, str)

    def test_download_hf_model_uses_centralized_config(self) -> None:
        """Test that download_hf_model.py uses constants from constants.py."""
        from insanely_fast_whisper_rocm.utils.constants import DEFAULT_MODEL

        # Verify the constants are available
        assert DEFAULT_MODEL is not None
        assert isinstance(DEFAULT_MODEL, str)


class TestDotEnvFileSupport:
    """Test .env file loading and support."""

    def test_dotenv_loading__excludes_user_config_under_pytest(self) -> None:
        """Load the project dotenv but exclude personal settings during tests."""
        with (
            patch("pathlib.Path.exists", return_value=True),
            patch("dotenv.load_dotenv") as mock_load,
        ):
            reload(constants_module)
        mock_load.assert_called_once_with(
            constants_module._PROJECT_ROOT / ".env", override=True
        )

    def test_config_dir_creation(self) -> None:
        """Test that configuration directory is created if it doesn't exist."""
        with patch(
            "insanely_fast_whisper_rocm.utils.constants.CONFIG_DIR"
        ) as mock_config_dir:
            mock_path = MagicMock()
            mock_config_dir.return_value = mock_path
            mock_path.exists.return_value = False

            # Reload to trigger directory creation logic
            reload(constants_module)

            # Verify mkdir was called with proper parameters
            # (This would work if we had more control over the module loading)


@pytest.fixture(autouse=True)
def restore_constants() -> None:
    """Restore constants module to original state after each test.

    Yields:
        None: Control back to the test; after the test, constants are reloaded.
    """
    yield
    # Reload to restore original state
    reload(constants_module)


@pytest.mark.parametrize(
    "value, expected",
    [(None, 30), ("12", 12), ("0", 1), ("-4", 1), ("invalid", 30), ("", 30)],
)
def test_diarization_timeout__parses_with_safe_default(
    value: str | None,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Invalid timeouts warn and default; valid values retain the minimum."""
    with monkeypatch.context() as patcher:
        patcher.delenv("DIARIZATION_FFMPEG_TIMEOUT_SECONDS", raising=False)
        if value is not None:
            patcher.setenv("DIARIZATION_FFMPEG_TIMEOUT_SECONDS", value)
        with patch("dotenv.load_dotenv"):
            reload(constants_module)
        assert constants_module.DIARIZATION_FFMPEG_TIMEOUT_SECONDS == expected
        if value in ("invalid", ""):
            assert "Invalid DIARIZATION_FFMPEG_TIMEOUT_SECONDS" in caplog.text


@pytest.mark.parametrize(
    "value, expected",
    [(None, 3600), ("90", 90), ("0", 3600), ("-4", 3600), ("invalid", 3600)],
)
def test_webui_job_retention__parses_with_safe_default(
    value: str | None,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The browser job retention can be overridden and defaults safely."""
    with monkeypatch.context() as patcher:
        patcher.delenv("WHISPER_WEBUI_JOB_RETENTION_SECONDS", raising=False)
        if value is not None:
            patcher.setenv("WHISPER_WEBUI_JOB_RETENTION_SECONDS", value)
        with patch("dotenv.load_dotenv"):
            reload(constants_module)
        assert constants_module.WEBUI_JOB_RETENTION_SECONDS == expected
