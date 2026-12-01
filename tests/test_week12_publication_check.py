import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "week12_publication_check", ROOT / "research" / "week12_publication_check.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class PackageFixture:
    """A minimal publishable tree with one locked run."""

    def __init__(self, root: Path):
        self.root = root
        self.files = {path: b"x" for path in MODULE.REQUIRED}
        run = {"checkpoint.pt": b"weights", "result.json": b"{}", "source_snapshot.zip": b"zip"}
        for name, data in run.items():
            self.files[f"results/week11_cn15k_d1_seed42_e100/{name}"] = data
        lock = {"runs": {"cn15k/d1/42": {
            "directory": "results\\week11_cn15k_d1_seed42_e100",
            "checkpoint_sha256": digest(run["checkpoint.pt"]),
            "result_sha256": digest(run["result.json"]),
            "source_snapshot_sha256": digest(run["source_snapshot.zip"]),
        }}}
        self.files[MODULE.LOCK_PATH] = json.dumps(lock).encode()
        self.files["report/generated/table_main.tex"] = b"table"
        self.files["report/generated/manifest.json"] = json.dumps({
            "inputs": {path: digest(b"x") for path in MODULE.DATA_MANIFESTS},
            "outputs": {"table_main.tex": digest(b"table")},
        }).encode()

    def write(self) -> list[str]:
        for path, data in self.files.items():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / path).write_bytes(data)
        return sorted(self.files)

    def check(self, files: list[str]):
        return MODULE.check_package(
            self.root, files,
            lock_sha256=digest(self.files[MODULE.LOCK_PATH]),
            evaluation_sha256=digest(self.files[MODULE.EVALUATION_PATH]),
        )


class CheckPackageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fixture = PackageFixture(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_complete_package_passes(self):
        errors, _ = self.fixture.check(self.fixture.write())
        self.assertEqual(errors, [])

    def test_rejects_private_or_unlicensed_files_and_missing_required(self):
        self.fixture.files["data/processed/cn15k/train.tsv"] = b"h\tr\tt\n"
        self.fixture.files["report/szabo_gergo_onlab2_beszamolo.pdf"] = b"%PDF"
        files = [f for f in self.fixture.write() if f != "README.md"]
        errors, _ = self.fixture.check(files)
        self.assertIn("must not be published: data/processed/cn15k/train.tsv", errors)
        self.assertIn("must not be published: report/szabo_gergo_onlab2_beszamolo.pdf", errors)
        self.assertIn("required file not published: README.md", errors)

    def test_detects_changed_or_missing_locked_checkpoint(self):
        files = self.fixture.write()
        checkpoint = "results/week11_cn15k_d1_seed42_e100/checkpoint.pt"
        (self.fixture.root / checkpoint).write_bytes(b"retrained")
        errors, _ = self.fixture.check(files)
        self.assertIn(f"SHA-256 mismatch: {checkpoint}", errors)
        errors, _ = self.fixture.check([f for f in files if f != checkpoint])
        self.assertIn(f"not published: {checkpoint}", errors)

    def test_detects_stale_generated_report_artifact(self):
        files = self.fixture.write()
        (self.fixture.root / "report/generated/table_main.tex").write_bytes(b"edited by hand")
        errors, _ = self.fixture.check(files)
        self.assertIn("SHA-256 mismatch: report/generated/table_main.tex", errors)


class MarkdownLinkTest(unittest.TestCase):
    def test_resolves_relative_links_and_ignores_external_and_anchors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "research").mkdir()
            (root / "README.md").write_text("[memo](research/memo.md)", encoding="utf-8")
            (root / "research/memo.md").write_text(
                "[a](../README.md) [b](../docs/plan.pdf) [c](https://example.org) "
                "[d](#section) [e](../results/) [f](memo.md#top)",
                encoding="utf-8",
            )
            files = {"research/memo.md", "README.md", "results/x.json"}
            self.assertEqual(MODULE.broken_markdown_links(root, files),
                             ["research/memo.md -> ../docs/plan.pdf"])


class RepositorySettingsTest(unittest.TestCase):
    def test_reads_report_switch_and_validates_github_url(self):
        tex = "\\newcommand{\\repourl}{https://github.com/o/r}\n\\newif\\ifrepopublished\n\\repopublishedfalse"
        self.assertEqual(MODULE.report_repository_settings(tex), ("https://github.com/o/r", False))
        self.assertEqual(MODULE.report_repository_settings(tex + "\n  \\repopublishedtrue\n")[1], True)
        self.assertEqual(MODULE.report_repository_settings("% \\repopublishedtrue\n")[1], False)
        self.assertEqual(MODULE.parse_github_url("https://github.com/Owner/repo.git"), ("Owner", "repo"))
        with self.assertRaises(ValueError):
            MODULE.parse_github_url("https://gitlab.com/o/r")


if __name__ == "__main__":
    unittest.main()
