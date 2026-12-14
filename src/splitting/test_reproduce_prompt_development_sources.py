from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class PromptDevelopmentSourcesTest(unittest.TestCase):
    def test_cli_reproduces_released_csvs(self) -> None:
        script = Path(__file__).with_name("reproduce_prompt_development_sources.py")
        reference_root = (
            script.resolve().parents[2] / "data" / "prompt_development_sources"
        )
        references = sorted(reference_root.glob("*/*.csv"))
        self.assertEqual(len(references), 10)

        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "reproduced"
            subprocess.run(
                [
                    sys.executable,
                    str(script.resolve()),
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=temp_dir,
                check=True,
            )
            paths = sorted(
                path.relative_to(output_dir) for path in output_dir.glob("*/*.csv")
            )
            self.assertEqual(
                paths, [path.relative_to(reference_root) for path in references]
            )
            for path in paths:
                with self.subTest(csv=path):
                    self.assertEqual(
                        (output_dir / path).read_bytes(),
                        (reference_root / path).read_bytes(),
                    )
