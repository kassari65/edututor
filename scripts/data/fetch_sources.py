"""Download public educational sources declared in `subjects/*.yaml` into `data/raw/`.

Usage:
    uv run python -m scripts.data.fetch_sources
    uv run python -m scripts.data.fetch_sources --subject machine_learning --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBJECTS_DIR = REPO_ROOT / "subjects"
RAW_DIR = REPO_ROOT / "data" / "raw"
USER_AGENT = "EduTutor-DataFetcher/0.1 (Educational Research & RAG Benchmark)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def download_file(url: str, dest: Path, client: httpx.Client) -> int:
    """Download URL to dest with verified TLS (falls back to OS curl for university CA chains)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_bytes():
                    f.write(chunk)
        tmp.replace(dest)
        return dest.stat().st_size
    except (httpx.ConnectError, ssl.SSLError) as exc:
        if tmp.exists():
            tmp.unlink()
        if "CERTIFICATE_VERIFY_FAILED" not in str(exc) and not isinstance(exc, ssl.SSLError):
            raise
        # Use macOS/OS curl which validates against the system certificate trust store.
        subprocess.run(
            ["curl", "-fsSL", "-A", USER_AGENT, "-o", str(tmp), url],
            check=True,
        )
        tmp.replace(dest)
        return dest.stat().st_size


def load_subject_configs(subject_filter: str | None = None) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for path in sorted(SUBJECTS_DIR.glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if subject_filter and cfg.get("subject_id") != subject_filter:
            continue
        configs.append(cfg)
    return configs


def fetch_all(
    subject_filter: str | None = None,
    force: bool = False,
    skip_files: set[str] | None = None,
) -> dict[str, Any]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    configs = load_subject_configs(subject_filter)
    if not configs:
        raise SystemExit(f"No subject YAML matched filter={subject_filter!r}")
    skip_set = skip_files or set()

    manifest_path = RAW_DIR / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("files", {})

    downloaded = 0
    skipped = 0
    failed: list[dict[str, str]] = []

    with httpx.Client(
        timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0),
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        for cfg in configs:
            subject_id = cfg["subject_id"]
            print(f"\n=== Subject: {subject_id} ({cfg['display_name']}) ===")

            for source in cfg.get("sources", []):
                source_id = source["source_id"]
                for item in source.get("urls", []):
                    rel = Path(subject_id) / source_id / item["name"]
                    dest = RAW_DIR / rel
                    if dest.exists() and dest.stat().st_size > 0 and not force:
                        print(f"  [skip] {rel} ({dest.stat().st_size:,} bytes)")
                        skipped += 1
                    else:
                        print(f"  [get ] {rel} <- {item['url']}")
                        try:
                            size = download_file(item["url"], dest, client)
                            print(f"         OK ({size:,} bytes)")
                            downloaded += 1
                        except Exception as exc:
                            print(f"         FAILED: {exc}")
                            failed.append({"file": str(rel), "url": item["url"], "error": str(exc)})
                            continue

                    manifest["files"][str(rel)] = {
                        "subject_id": subject_id,
                        "source_id": source_id,
                        "url": item["url"],
                        "topic": item.get("topic"),
                        "size_bytes": dest.stat().st_size,
                        "sha256": sha256_file(dest),
                        "fetched_at": datetime.now(UTC).isoformat(),
                    }

            pedagogy = cfg.get("pedagogy_source")
            if pedagogy:
                print(f"\n=== Pedagogy Source: {pedagogy['source_id']} ===")
                for item in pedagogy.get("urls", []):
                    if item["name"] in skip_set:
                        print(f"  [skip-cfg] {item['name']}")
                        continue
                    rel = Path("pedagogy") / pedagogy["source_id"] / item["name"]
                    dest = RAW_DIR / rel
                    if dest.exists() and dest.stat().st_size > 0 and not force:
                        print(f"  [skip] {rel} ({dest.stat().st_size:,} bytes)")
                        skipped += 1
                    else:
                        print(f"  [get ] {rel} <- {item['url']}")
                        try:
                            size = download_file(item["url"], dest, client)
                            print(f"         OK ({size:,} bytes)")
                            downloaded += 1
                        except Exception as exc:
                            print(f"         FAILED: {exc}")
                            failed.append({"file": str(rel), "url": item["url"], "error": str(exc)})
                            continue

                    manifest["files"][str(rel)] = {
                        "subject_id": "pedagogy",
                        "source_id": pedagogy["source_id"],
                        "url": item["url"],
                        "size_bytes": dest.stat().st_size,
                        "sha256": sha256_file(dest),
                        "fetched_at": datetime.now(UTC).isoformat(),
                    }

    manifest["updated_at"] = datetime.now(UTC).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\nDone: downloaded={downloaded}, skipped={skipped}, failed={len(failed)}. "
        f"Manifest -> {manifest_path}"
    )
    if failed:
        for err in failed:
            print(f"  ERROR: {err['file']} -> {err['error']}")
    return {"downloaded": downloaded, "skipped": skipped, "failed": failed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch public EduTutor datasets.")
    parser.add_argument("--subject", default=None, help="Optional subject_id filter.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()
    result = fetch_all(subject_filter=args.subject, force=args.force)
    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
