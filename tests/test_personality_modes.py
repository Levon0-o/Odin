import json
import tempfile
import unittest
from pathlib import Path

from odin.personality import load_personality


class PersonalityModeTests(unittest.TestCase):
    def make_personality(self, root):
        (root / "identity.md").write_text("You are ODIN.", encoding="utf-8")
        (root / "behavior.md").write_text("Be honest.", encoding="utf-8")
        (root / "profiles").mkdir()
        (root / "profiles" / "assistant.md").write_text(
            "Answer clearly.", encoding="utf-8"
        )
        (root / "profiles" / "operator.md").write_text(
            "Take initiative.", encoding="utf-8"
        )
        config = root.parent / "config"
        config.mkdir()
        (config / "personality.json").write_text(json.dumps({
            "default_mode": "operator",
            "available_modes": ["assistant", "operator"],
        }), encoding="utf-8")

    def test_configured_default_mode_is_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "personality"
            root.mkdir()
            self.make_personality(root)
            loaded = load_personality(root)
            self.assertIn("[mode: operator]", loaded)
            self.assertIn("Take initiative.", loaded)

    def test_cli_mode_overrides_configured_default(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "personality"
            root.mkdir()
            self.make_personality(root)
            loaded = load_personality(root, mode="assistant")
            self.assertIn("[mode: assistant]", loaded)
            self.assertIn("Answer clearly.", loaded)
            self.assertNotIn("Take initiative.", loaded)

    def test_unknown_mode_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "personality"
            root.mkdir()
            self.make_personality(root)
            with self.assertRaisesRegex(ValueError, "Unknown personality mode"):
                load_personality(root, mode="unrestricted")

    def test_missing_explicit_profile_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "personality"
            root.mkdir()
            self.make_personality(root)
            (root / "profiles" / "operator.md").unlink()
            with self.assertRaises(FileNotFoundError):
                load_personality(root)


if __name__ == "__main__":
    unittest.main()
