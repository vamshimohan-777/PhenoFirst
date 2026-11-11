"""Mirror the real source datasets listed in config/sources.yaml into data/raw/.

Nothing is synthesised here. Each file is streamed from its publisher, integrity-checked
(size floor, file signature, publisher checksum when one exists) and recorded with its SHA-256
in data/raw/MANIFEST.json so that every result can be traced to exact inputs.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from . import config

log = logging.getLogger(__name__)

CHUNK = 1 << 20
_HREF = re.compile(r'href="([^"?#]+)"')


@dataclass
class FileSpec:
    dataset: str
    url: str
    dest: Path
    min_bytes: int = 1
    md5_url: str | None = None


class DownloadError(RuntimeError):
    pass


def make_session(user_agent: str) -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = user_agent
    retry = Retry(total=5, backoff_factor=2.0, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET", "HEAD"))
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def list_http_dir(session: requests.Session, url: str) -> list[str]:
    """Entry names (not parents, not sort links) of an Apache-style directory index."""
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    names = []
    for href in _HREF.findall(resp.text):
        if href.startswith(("/", "http://", "https://", "..")):
            continue
        names.append(href)
    return names


def resolve_g2p_latest(session: requests.Session, name: str, spec: dict[str, Any], raw_dir: Path) -> list[FileSpec]:
    index_url = spec["index_url"]
    folders = sorted(n.rstrip("/") for n in list_http_dir(session, index_url) if re.fullmatch(r"\d{4}_\d{2}_\d{2}/", n))
    if not folders:
        raise DownloadError(f"{name}: no dated release folders found at {index_url}")
    latest = folders[-1]
    folder_url = urljoin(index_url, latest + "/")
    entries = list_http_dir(session, folder_url)
    out = []
    for panel in spec.get("panels", ["DDG2P"]):
        matches = [e for e in entries if re.fullmatch(rf"{re.escape(panel)}_[\d-]+\.csv\.gz", e)]
        if not matches:
            raise DownloadError(f"{name}: no {panel}_*.csv.gz in {folder_url}")
        fname = sorted(matches)[-1]
        md5 = fname + ".md5" if fname + ".md5" in entries else None
        out.append(
            FileSpec(
                dataset=name,
                url=urljoin(folder_url, fname),
                dest=raw_dir / spec["dest_dir"] / fname,
                min_bytes=int(spec.get("min_bytes", 1)),
                md5_url=urljoin(folder_url, md5) if md5 else None,
            )
        )
    return out


def resolve_http_dir(session: requests.Session, name: str, spec: dict[str, Any], raw_dir: Path) -> list[FileSpec]:
    index_url = spec["index_url"]
    pattern = re.compile(spec.get("pattern", r".+"))
    entries = [e for e in list_http_dir(session, index_url) if not e.endswith("/") and pattern.search(e)]
    if not entries:
        raise DownloadError(f"{name}: nothing matching {pattern.pattern!r} at {index_url}")
    return [
        FileSpec(name, urljoin(index_url, e), raw_dir / spec["dest_dir"] / e, int(spec.get("min_bytes", 1)))
        for e in sorted(entries)
    ]


RESOLVERS = {"g2p_latest": resolve_g2p_latest, "http_dir": resolve_http_dir}


def plan(session: requests.Session | None, sources: dict[str, Any], raw_dir: Path, only: set[str] | None) -> list[FileSpec]:
    """Expand the source config into concrete files. With session=None, resolvers are not contacted."""
    specs: list[FileSpec] = []
    for name, spec in sources["datasets"].items():
        if only and name not in only:
            continue
        if "resolver" in spec:
            if session is None:
                specs.append(FileSpec(name, spec["index_url"] + "  (file names resolved at download time)", raw_dir / spec["dest_dir"]))
                continue
            specs.extend(RESOLVERS[spec["resolver"]](session, name, spec, raw_dir))
        for f in spec.get("files", []):
            specs.append(FileSpec(name, f["url"], raw_dir / f["dest"], int(f.get("min_bytes", 1)), f.get("md5_url")))
    return specs


def _hash_file(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _check_signature(path: Path) -> None:
    with open(path, "rb") as fh:
        head = fh.read(64)
    name = path.name.lower()
    if name.endswith(".gz") and head[:2] != b"\x1f\x8b":
        raise DownloadError(f"{path.name}: not a gzip file (got {head[:20]!r})")
    if name.endswith(".zip") and not zipfile.is_zipfile(path):
        raise DownloadError(f"{path.name}: not a zip archive")
    if name.endswith(".parquet") and head[:4] != b"PAR1":
        raise DownloadError(f"{path.name}: not a parquet file")
    if name.endswith(".xml") and not head.lstrip().startswith(b"<?xml"):
        raise DownloadError(f"{path.name}: not an XML document (got {head[:20]!r})")
    if name.endswith((".obo", ".hpoa", ".txt", ".tsv", ".csv")) and head.lstrip()[:1] == b"<":
        raise DownloadError(f"{path.name}: looks like an HTML error page, not data")


def fetch(session: requests.Session, spec: FileSpec, force: bool = False) -> dict[str, Any]:
    """Download one file (resuming a partial transfer if present) and return its manifest entry."""
    dest = spec.dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    status = "downloaded"
    last_modified = None

    if dest.exists() and not force:
        status = "kept"
        log.info("keep     %s (already present; use --force to refresh)", dest.name)
    else:
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with session.get(spec.url, stream=True, timeout=(30, 300), headers=headers) as resp:
            if offset and resp.status_code == 416:  # the partial file is already complete
                pass
            else:
                if offset and resp.status_code != 206:  # server ignored the range request
                    offset = 0
                resp.raise_for_status()
                last_modified = resp.headers.get("Last-Modified")
                total = int(resp.headers.get("Content-Length", 0)) + offset or None
                with open(part, "ab" if offset else "wb") as fh, tqdm(
                    total=total, initial=offset, unit="B", unit_scale=True, desc=dest.name[:38], leave=False
                ) as bar:
                    for block in resp.iter_content(CHUNK):
                        fh.write(block)
                        bar.update(len(block))
        part.replace(dest)
        log.info("fetched  %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)

    size = dest.stat().st_size
    if size < spec.min_bytes:
        raise DownloadError(f"{dest.name}: only {size} bytes, expected at least {spec.min_bytes}. Delete it and retry.")
    _check_signature(dest)

    md5_status = None
    if spec.md5_url:
        resp = session.get(spec.md5_url, timeout=60)
        resp.raise_for_status()
        expected = resp.text.split()[0].strip().lower()
        actual = _hash_file(dest, "md5")
        if actual != expected:
            raise DownloadError(
                f"{dest.name}: MD5 {actual} does not match the publisher's {expected}. "
                "The publisher may have released a new version mid-download; rerun with --force."
            )
        md5_status = "matches publisher checksum"

    return {
        "dataset": spec.dataset,
        "path": str(dest.relative_to(config.RAW_DIR)) if dest.is_relative_to(config.RAW_DIR) else str(dest),
        "url": spec.url,
        "bytes": size,
        "sha256": _hash_file(dest, "sha256"),
        "md5_check": md5_status,
        "last_modified": last_modified,
        "status": status,
        "recorded_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }


def run(only: set[str] | None = None, force: bool = False, dry_run: bool = False) -> list[dict[str, Any]]:
    sources = config.load_yaml(config.CONFIG_DIR / "sources.yaml")
    unknown = (only or set()) - set(sources["datasets"])
    if unknown:
        raise DownloadError(f"Unknown dataset(s) {sorted(unknown)}; choose from {sorted(sources['datasets'])}")

    if dry_run:
        for spec in plan(None, sources, config.RAW_DIR, only):
            print(f"{spec.dataset:18s} {spec.url}\n{'':18s}   -> {spec.dest}")
        return []

    session = make_session(sources.get("user_agent", "PhenoFirst"))
    specs = plan(session, sources, config.RAW_DIR, only)
    manifest: dict[str, Any] = {}
    if config.MANIFEST_PATH.exists():
        manifest = config.read_json(config.MANIFEST_PATH)
    files = {e["path"]: e for e in manifest.get("files", [])}

    entries, failures = [], []
    for spec in specs:
        try:
            entry = fetch(session, spec, force=force)
        except (requests.RequestException, DownloadError, OSError) as exc:
            log.error("FAILED   %s: %s", spec.url, exc)
            failures.append((spec.url, str(exc)))
            continue
        previous = files.get(entry["path"])
        if entry["status"] == "kept" and previous and previous.get("sha256") == entry["sha256"]:
            entry["recorded_at"] = previous.get("recorded_at", entry["recorded_at"])
            entry["last_modified"] = previous.get("last_modified")
        files[entry["path"]] = entry
        entries.append(entry)

    manifest = {
        "note": "Real source files mirrored by scripts/01_download_data.py. Nothing here is generated.",
        "files": sorted(files.values(), key=lambda e: e["path"]),
    }
    config.write_json(config.MANIFEST_PATH, manifest)
    log.info("manifest %s (%d files)", config.MANIFEST_PATH, len(manifest["files"]))
    if failures:
        raise DownloadError("Some downloads failed:\n" + "\n".join(f"  {u}: {m}" for u, m in failures))
    return entries
