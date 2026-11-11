"""Step 1 - download the real source datasets into data/raw/.

    python scripts/01_download_data.py                 # everything (about 0.6 GB, ClinVar is most of it)
    python scripts/01_download_data.py --only hpo,g2p  # selected datasets
    python scripts/01_download_data.py --dry-run       # list what would be fetched, touch nothing
    python scripts/01_download_data.py --force         # re-download even if a file is present

Sources, licences and URLs are in config/sources.yaml. Every file is recorded with its SHA-256 in
data/raw/MANIFEST.json. Nothing is synthesised.
"""

from __future__ import annotations

import argparse

import _common  # noqa: F401  (puts src/ on the path)
from phenofirst import config, download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="", help="comma-separated dataset names from config/sources.yaml")
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    parser.add_argument("--dry-run", action="store_true", help="print the download plan without any network access")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    config.setup_logging(args.verbose)
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    try:
        entries = download.run(only=only, force=args.force, dry_run=args.dry_run)
    except download.DownloadError as exc:
        _common.fail(str(exc))
    if not args.dry_run:
        total = sum(e["bytes"] for e in entries)
        print(f"\n{len(entries)} files in {config.RAW_DIR} ({total / 1e6:.0f} MB). Manifest: {config.MANIFEST_PATH}")
        print("Next: python scripts/02_build_knowledge_base.py")


if __name__ == "__main__":
    main()
