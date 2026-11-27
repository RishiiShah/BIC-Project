"""Standard-library tests for configuration, repository layout, and documentation links."""

from __future__ import annotations

import json
import py_compile
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from emg_snn.config import DEFAULT_TARGET_CLASSES, NINAPRO_DB2_E1_CLASSES, ExperimentConfig, load_config


class TestConfigAndStructure(unittest.TestCase):
    """Validate configs, package metadata, Python syntax, and markdown links."""

    def test_ninapro_class_map_completeness(self) -> None:
        self.assertEqual(len(NINAPRO_DB2_E1_CLASSES), 18)
        for idx in range(18):
            self.assertIn(idx, NINAPRO_DB2_E1_CLASSES)
        for cls_id in DEFAULT_TARGET_CLASSES:
            self.assertIn(cls_id, NINAPRO_DB2_E1_CLASSES)

    def test_load_all_json_configs(self) -> None:
        config_files = sorted((ROOT / "configs").glob("*.json"))
        self.assertGreaterEqual(len(config_files), 3)
        for cfg_path in config_files:
            cfg = load_config(cfg_path)
            self.assertIsInstance(cfg, ExperimentConfig)
            names = cfg.resolved_class_names()
            self.assertEqual(len(names), cfg.num_classes)
            serialized = cfg.to_dict()
            self.assertIn("experiment_name", serialized)

    def test_all_python_files_compile(self) -> None:
        py_files = list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*.py"))
        self.assertGreater(len(py_files), 10)
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)

    def test_markdown_relative_links_exist(self) -> None:
        self.assertEqual(list((ROOT / "docs").glob("*.md")), [])
        for doc_stem in (
            "EMG_SNN_Final_Report",
            "EMG_SNN_Presentation",
            "Dataset_and_External_Assets",
            "Architecture_and_API_Guide",
        ):
            self.assertTrue((ROOT / "docs" / f"{doc_stem}.pdf").exists())
            ext = ".pptx" if doc_stem == "EMG_SNN_Presentation" else ".docx"
            self.assertTrue((ROOT / "docs" / f"{doc_stem}{ext}").exists())

        link_pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        readme = ROOT / "README.md"
        content = readme.read_text(encoding="utf-8")
        for target in link_pattern.findall(content):
            if target.startswith(("http://", "https://", "#")):
                continue
            target_path = (readme.parent / target.split("#")[0]).resolve()
            self.assertTrue(
                target_path.exists(),
                f"Broken link in README.md: {target} -> {target_path}",
            )

    def test_gitignore_excludes_large_assets(self) -> None:
        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in ("data/*", "*.csv", "*.mat", "*.pth", "outputs/"):
            self.assertIn(pattern, gitignore)

    def test_notebook_is_valid_json(self) -> None:
        nb_path = ROOT / "notebooks" / "bic_emg_snn_experiments.ipynb"
        self.assertTrue(nb_path.exists())
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertIn("cells", data)


if __name__ == "__main__":
    unittest.main()
