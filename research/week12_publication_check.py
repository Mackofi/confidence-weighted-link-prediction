"""Check that the public repository backs the report's attached-document list.

Without ``--url`` the script inspects the files Git would publish from the
local working tree (``.gitignore`` decides). With ``--url`` it also checks the
report's repository switch and downloads the locked result files from the
public repository to compare their SHA-256 digests.

    .\\.venv\\Scripts\\python.exe research\\week12_publication_check.py
    .\\.venv\\Scripts\\python.exe research\\week12_publication_check.py --url https://github.com/OWNER/REPO
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from week12_report_artifacts import FINAL_EVALUATION_SHA256, LOCK_SHA256, sha256  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORT_TEX = ROOT / "report" / "szabo_gergo_onlab2_beszamolo.tex"
GITHUB_FILE_LIMIT = 100 * 1024 * 1024
LOCK_PATH = "results/week11_locked_checkpoints.json"
EVALUATION_PATH = "results/week11_final_evaluation.json"
DATA_MANIFESTS = ("data/processed/cn15k/manifest.json", "data/processed/fb15k237/manifest.json")
REQUIRED = (
    "README.md",
    ".gitignore",
    "requirements.txt",
    "requirements-rocm.txt",
    "requirements-report.txt",
    "src/prepare_data.py",
    "src/train_distmult.py",
    # src/prepare_data.py, the tests and the locked evaluation import or hash these.
    "research/week04_benchmark_audit.py",
    "research/week04_experiment_protocol.md",
    "research/week10_preregistration.md",
    "research/week11_preregistration.md",
    "research/week11_pretest_correction.md",
    "research/week11_lock.py",
    "research/week11_final_evaluation.py",
    "research/week12_report_artifacts.py",
    "research/week12_publication_check.py",
    "results/week10_learning_rate_selection.json",
    LOCK_PATH,
    EVALUATION_PATH,
    "report/generated/manifest.json",
    *DATA_MANIFESTS,
)
# Unlicensed source data, third-party papers, private planning material and the
# personal report sources must never reach the public repository.
FORBIDDEN = (
    re.compile(r"^data/raw/"),
    re.compile(r"^data/processed/.+\.tsv$"),
    re.compile(r"^(sources|docs|msc-onlab1)/"),
    re.compile(r"^\.venv"),
    re.compile(r"^report/[^/]+$"),
    re.compile(r"^research/(.+_memo\.md|test)$"),
)
MARKDOWN_LINK = re.compile(r"\]\(([^)\s]+)\)")


def published_files(root: Path) -> list[str]:
    output = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        check=True, capture_output=True,
    ).stdout.decode("utf-8")
    return sorted(name for name in output.split("\0") if name and (root / name).is_file())


def _digest_errors(root: Path, files: set[str], expected: dict[str, str]) -> list[str]:
    errors = []
    for path, digest in expected.items():
        if path not in files:
            errors.append(f"not published: {path}")
        elif sha256(root / path) != digest:
            errors.append(f"SHA-256 mismatch: {path}")
    return errors


def broken_markdown_links(root: Path, files: set[str]) -> list[str]:
    broken = []
    for name in sorted(f for f in files if f.endswith(".md")):
        base = Path(name).parent
        for target in MARKDOWN_LINK.findall((root / name).read_text(encoding="utf-8")):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE) or target.startswith("#"):
                continue
            relative = (base / target.split("#", 1)[0]).as_posix()
            parts: list[str] = []
            for part in relative.split("/"):
                if part == "..":
                    if parts:
                        parts.pop()
                elif part not in ("", "."):
                    parts.append(part)
            resolved = "/".join(parts)
            if resolved and resolved not in files and not any(f.startswith(resolved + "/") for f in files):
                broken.append(f"{name} -> {target}")
    return broken


def check_package(
    root: Path,
    files: list[str],
    lock_sha256: str = LOCK_SHA256,
    evaluation_sha256: str = FINAL_EVALUATION_SHA256,
) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for the set of files that would be published."""
    fileset = set(files)
    errors = [f"required file not published: {path}" for path in REQUIRED if path not in fileset]
    errors += [f"must not be published: {path}" for path in files if any(p.search(path) for p in FORBIDDEN)]
    errors += [
        f"exceeds GitHub's 100 MB file limit: {path}"
        for path in files if (root / path).stat().st_size > GITHUB_FILE_LIMIT
    ]
    errors += _digest_errors(root, fileset, {LOCK_PATH: lock_sha256, EVALUATION_PATH: evaluation_sha256})
    if LOCK_PATH in fileset and sha256(root / LOCK_PATH) == lock_sha256:
        lock = json.loads((root / LOCK_PATH).read_text(encoding="utf-8"))
        for entry in lock["runs"].values():
            directory = Path(entry["directory"]).as_posix()
            errors += _digest_errors(root, fileset, {
                f"{directory}/checkpoint.pt": entry["checkpoint_sha256"],
                f"{directory}/result.json": entry["result_sha256"],
                f"{directory}/source_snapshot.zip": entry["source_snapshot_sha256"],
            })
    generated = "report/generated/manifest.json"
    if generated in fileset:
        manifest = json.loads((root / generated).read_text(encoding="utf-8"))
        errors += _digest_errors(root, fileset, {
            f"report/generated/{name}": digest for name, digest in manifest["outputs"].items()
        })
        errors += _digest_errors(root, fileset, {
            path: digest for path, digest in manifest["inputs"].items() if path in DATA_MANIFESTS
        })
    warnings = [f"link target not published: {link}" for link in broken_markdown_links(root, fileset)]
    return errors, warnings


def parse_github_url(url: str) -> tuple[str, str]:
    match = re.fullmatch(r"https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9._-]+?)(?:\.git)?/?", url)
    if not match:
        raise ValueError(f"expected https://github.com/OWNER/REPO, got {url!r}")
    return match.group(1), match.group(2)


def report_repository_settings(tex: str) -> tuple[str | None, bool]:
    url = re.search(r"\\newcommand\{\\repourl\}\{([^}]*)\}", tex)
    switches = re.findall(r"^\s*\\repopublished(true|false)\s*$", tex, re.MULTILINE)
    return (url.group(1) if url else None), bool(switches) and switches[-1] == "true"


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "week12-publication-check"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def check_remote(url: str, ref: str, expected: dict[str, str]) -> list[str]:
    owner, repo = parse_github_url(url)
    errors = []
    try:
        _fetch(f"https://github.com/{owner}/{repo}")
    except urllib.error.URLError as exc:
        return [f"repository is not publicly reachable: {url} ({exc})"]
    for path, digest in expected.items():
        raw = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}"
        try:
            actual = hashlib.sha256(_fetch(raw)).hexdigest()
        except urllib.error.URLError as exc:
            errors.append(f"cannot download {raw} ({exc})")
            continue
        if actual != digest:
            errors.append(f"remote SHA-256 mismatch: {path}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", help="public GitHub repository URL to verify")
    parser.add_argument("--ref", default="main", help="branch, tag or commit to verify (default: main)")
    args = parser.parse_args()

    files = published_files(ROOT)
    errors, warnings = check_package(ROOT, files)
    total = sum((ROOT / f).stat().st_size for f in files)
    print(f"{len(files)} files would be published ({total / 2**20:.1f} MiB)")

    report_url, published_flag = None, False
    if REPORT_TEX.is_file():
        report_url, published_flag = report_repository_settings(REPORT_TEX.read_text(encoding="utf-8"))
    else:
        warnings.append("private report source not present (public clone); report URL switch not checked")
    if args.url:
        if REPORT_TEX.is_file() and report_url != args.url:
            errors.append(f"report \\repourl is {report_url!r}, not {args.url!r}")
        if REPORT_TEX.is_file() and not published_flag:
            errors.append("report still marks the repository as pending (set \\repopublishedtrue)")
        expected = {LOCK_PATH: LOCK_SHA256, EVALUATION_PATH: FINAL_EVALUATION_SHA256}
        expected.update({path: sha256(ROOT / path) for path in (*DATA_MANIFESTS, "report/generated/manifest.json")})
        errors += check_remote(args.url, args.ref, expected)
    elif REPORT_TEX.is_file():
        warnings.append(f"public repository not verified; report URL is {report_url!r} "
                        f"({'published' if published_flag else 'pending'})")

    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")
    print("OK" if not errors else f"FAILED ({len(errors)} errors)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
