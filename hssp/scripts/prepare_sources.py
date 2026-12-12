"""Assemble the Edge6 federated dataset from pinned sources or a prepared data root."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from edge6 import (
    INDEX,
    SCENE,
    encode,
    file_list,
    load_index,
    read,
    registry,
    require,
    sha,
    verify_source,
)
from source_parsers import convert


def assign(out, ds, rows, meta, members):
    pool = {}
    for row in rows:
        rid = row["id"]
        require(rid not in pool, f"Repeated source ID: {rid}")
        pool[rid] = row
    selected = file_list(members, ds)
    require(
        set(pool) == {i for ids in selected.values() for i in ids},
        f"Source coverage: {ds}",
    )
    for name, ids in selected.items():
        data = encode([pool[i] for i in ids])
        require(
            sha(data) == meta["files"][name]["sha256"],
            f"Record or order mismatch: {name}",
        )
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def normalized(source, ds, members):
    seen = {}
    for name in file_list(members, ds):
        for row in read(source / name):
            rid = row["id"]
            require(
                seen.setdefault(rid, row) == row, f"Different records share ID {rid}"
            )
    yield from seen.values()


def build(args):
    meta, members, locations = load_index()
    raw = args.raw_root is not None
    source = (args.raw_root or args.data_root).resolve(strict=True)
    out = args.output_root.resolve()
    require(
        source != out
        and not out.is_relative_to(source)
        and not source.is_relative_to(out),
        "Use separate input and output directories",
    )
    out.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets or sorted(locations):
        target = out / "dataset" / ds
        if target.exists():
            verify_source(out, ds, meta, members, pixel_check=args.pixels)
            print(ds, "verified")
            continue
        with TemporaryDirectory(prefix=".hssp-", dir=out) as tmp:
            stage = Path(tmp)
            if raw:
                rows = convert(ds, source, stage, locations[ds])
            else:
                rows = normalized(source, ds, members)
                for name in (
                    ["images", "optical"] if ds == "Traffic-VQA" else ["images"]
                ):
                    src = source / "dataset" / ds / name
                    link = stage / "dataset" / ds / name
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if args.copy_media:
                        shutil.copytree(src, link)
                    else:
                        link.symlink_to(
                            src.resolve(strict=True), target_is_directory=True
                        )
            assign(stage, ds, rows, meta, members)
            verify_source(stage, ds, meta, members, pixel_check=args.pixels)
            target.parent.mkdir(parents=True, exist_ok=True)
            (stage / "dataset" / ds).rename(target)
        print(ds, "ready", flush=True)
    if all((out / "dataset" / ds).is_dir() for ds in locations):
        for ds in set(locations) - set(args.datasets or locations):
            verify_source(out, ds, meta, members, pixel_check=args.pixels)
        scene = out / SCENE
        scene.parent.mkdir(parents=True, exist_ok=True)
        reference = (INDEX / "scenario.json").read_bytes()
        if scene.exists():
            require(scene.read_bytes() == reference, "Existing scenario differs")
        else:
            with scene.open("xb") as f:
                f.write(reference)
        print("Scenario:", scene)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--raw-root", type=Path)
    inputs.add_argument(
        "--data-root", type=Path, help="Prepared Edge6 root containing dataset/"
    )
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=sorted(registry()))
    p.add_argument(
        "--pixels", action="store_true", help="Also verify decoded RGB pixels"
    )
    p.add_argument(
        "--copy-media",
        action="store_true",
        help="Copy prepared images instead of linking",
    )
    args = p.parse_args()
    if args.copy_media and args.raw_root:
        p.error("--copy-media goes with --data-root")
    build(args)
