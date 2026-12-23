"""Validate notebook structure, Python cell syntax, and generation utilities."""

import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from generation_utils import (
    build_chat_messages,
    compute_determinism_rate,
    validate_json_triage,
)


class TestOpenModelColabProject(unittest.TestCase):
    def test_notebook_valid_json_and_python_syntax(self) -> None:
        nb_path = ROOT / "notebooks" / "open_model_colab_lab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)

        for idx, cell in enumerate(code_cells):
            source = "".join(cell["source"])
            lines = [
                ln for ln in source.splitlines() if not ln.lstrip().startswith("!")
            ]
            ast.parse("\n".join(lines), filename=f"cell_{idx}")

    def test_build_chat_messages(self) -> None:
        msgs = build_chat_messages("Sys", "User")
        self.assertEqual(
            msgs,
            [{"role": "system", "content": "Sys"}, {"role": "user", "content": "User"}],
        )

    def test_validate_json_triage(self) -> None:
        ok, data = validate_json_triage(
            '{"category": "Technical Bug", "summary": "App crashes on launch."}'
        )
        self.assertTrue(ok)
        self.assertEqual(data["category"], "Technical Bug")

        bad, _ = validate_json_triage('```json\n{"category": "Technical Bug"}\n```')
        self.assertFalse(bad)

    def test_compute_determinism_rate(self) -> None:
        self.assertEqual(compute_determinism_rate(["a", "a", "a"]), 1.0)
        self.assertEqual(compute_determinism_rate(["a", "b", "c"]), 0.333)


if __name__ == "__main__":
    unittest.main()
