"""Download the upstream files used by HSSP."""

import argparse
from pathlib import Path

from edge6 import registry


def main():
    sources = registry()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, default=Path("raw"))
    p.add_argument("--source", choices=sorted(sources), action="append")
    p.add_argument(
        "--list", action="store_true", help="Print repositories and revisions only"
    )
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    for ds in args.source or sorted(sources):
        spec = sources[ds]
        print(ds, spec["url"], flush=True)
        if args.list:
            continue
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=spec["repo"],
            repo_type="dataset",
            revision=spec["revision"],
            allow_patterns=spec["files"],
            local_dir=args.raw_root / ds,
            max_workers=args.workers,
        )


if __name__ == "__main__":
    main()
