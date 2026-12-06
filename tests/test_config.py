import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from daphnis.config import (
    daphnis_home,
    environment_context_options,
    load_context_options,
)
from daphnis.history import History
from daphnis.runtime import _load_environment


class DataDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.home = self.root / "home"
        self.home.mkdir()
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.enterContext(patch("pathlib.Path.home", return_value=self.home))
        self.enterContext(patch("daphnis.runtime.Path.cwd", return_value=self.workspace))

    def test_default_and_expanded_override(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(daphnis_home(), self.home / ".daphnis")
            self.assertEqual(History().directory, self.home / ".daphnis" / "sessions")
        with patch.dict(os.environ, {"HOME": str(self.home), "DAPHNIS_HOME": "~/state/../other"}, clear=True):
            self.assertEqual(daphnis_home(), self.home / "other")
            self.assertEqual(History().directory, self.home / "other" / "sessions")

    def test_invalid_overrides(self):
        file = self.root / "file"
        file.touch()
        for value in ("", " ", str(file)):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, {"DAPHNIS_HOME": value}, clear=True),
                self.assertRaisesRegex(ValueError, "DAPHNIS_HOME"),
            ):
                daphnis_home()
        with (
            patch("daphnis.config.os.getenv", return_value="with\0nul"),
            self.assertRaisesRegex(ValueError, "DAPHNIS_HOME"),
        ):
            daphnis_home()

    def test_discovers_home_config_and_honors_explicit_config(self):
        (self.home / "config.toml").write_text("[compaction]\nrecent_tokens = 256\n", encoding="utf-8")
        other = self.workspace / "config.toml"
        other.write_text("[compaction]\nrecent_tokens = 512\n", encoding="utf-8")
        with patch.dict(os.environ, {"DAPHNIS_HOME": str(self.home)}, clear=True):
            self.assertEqual(environment_context_options()["compaction_settings"].recent_tokens, 256)
            os.environ["DAPHNIS_CONFIG"] = str(other)
            self.assertEqual(environment_context_options()["compaction_settings"].recent_tokens, 512)

    def test_dotenv_precedence_and_workspace_isolation(self):
        default = self.home / ".daphnis"
        default.mkdir()
        settings = "LLM_PROVIDER=mimo\nLLM_MODEL=home-model\n"
        for directory in (default, self.home):
            (directory / ".env").write_text(settings, encoding="utf-8")
        (self.workspace / ".env").write_text(
            "LLM_MODEL=workspace-model\nDAPHNIS_HOME=/workspace-only\nWORKSPACE_SETTING=available\n",
            encoding="utf-8",
        )
        for explicit in (True, False):
            env = {"LLM_PROVIDER": "deepseek"}
            if explicit:
                env["DAPHNIS_HOME"] = str(self.home)
            with self.subTest(explicit=explicit), patch.dict(os.environ, env, clear=True):
                _load_environment()
                self.assertEqual(os.environ["LLM_PROVIDER"], "deepseek")
                self.assertEqual(os.environ["LLM_MODEL"], "home-model")
                self.assertEqual(os.getenv("WORKSPACE_SETTING"), None if explicit else "available")
                self.assertEqual(os.getenv("DAPHNIS_HOME"), str(self.home) if explicit else None)


class ContextConfigTests(unittest.TestCase):
    def test_model_preferences_inherit_and_deployment_limits_are_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "daphnis.toml"
            path.write_text(
                """
                [compaction]
                threshold_value = 0.75
                recent_tokens = 1024

                [models."mimo:mimo-v2.6-flash"]
                output_limit = 8192

                [models."mimo:mimo-v2.6-flash".compaction]
                threshold_mode = "tokens"
                threshold_value = 131072

                [models."deepseek:deepseek-flash"]
                context_window = 64000

                [models."deepseek:deepseek-flash".compaction]
                auto_enabled = false
                """,
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"DAPHNIS_CONFIG": str(path)}, clear=True):
                options = environment_context_options()

        settings = options["compaction_settings"]
        self.assertEqual((settings.threshold_mode, settings.threshold_value), ("percent", 0.75))
        overrides = options["model_compaction_settings"]
        mimo = ("mimo", "mimo-v2.6-flash")
        deepseek = ("deepseek", "deepseek-flash")
        self.assertEqual(overrides[mimo].threshold_mode, "tokens")
        self.assertEqual(overrides[mimo].threshold_value, 131072)
        self.assertEqual(overrides[mimo].recent_tokens, 1024)
        self.assertEqual(overrides[deepseek].threshold_value, 0.75)
        self.assertFalse(overrides[deepseek].auto_enabled)
        self.assertEqual(options["output_limits"], {mimo: 8192})
        catalog = {(model.provider, model.id): model for model in options["catalog"]}
        self.assertEqual(catalog[deepseek].context_window, 64000)
        self.assertEqual(catalog[mimo].max_output_tokens, 131072)

    def test_rejects_invalid_configuration(self):
        cases = (
            ("[compaction]\nthreshold_mode = 'tokens'", "threshold_value"),
            ("[compaction]\nthreshold_value = 75", "percent compaction threshold"),
            ("[models.'deepseek:deepseek-flash']\ncontext_window = true", "context_window"),
            ("[models.'compatible:proxy']\ncontext_window = 64000", "模型目录"),
            ("[models.'mimo:mimo-v2.6-flash']\noutput_limit = 131073", "output_limit"),
            ("[models.'mimo:typo']", "模型目录"),
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "daphnis.toml"
            for content, reason in cases:
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, reason):
                        load_context_options(path)
