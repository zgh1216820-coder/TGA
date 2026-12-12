"""Assemble normalized annotations according to the Edge6 manifest."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from edge6 import INDEX, SCENE, load_index, read, require, verify_source
from prepare_sources import assign


def candidates(folder, required):
    pool = {}
    for role in ("train", "test"):
        for path in sorted((folder / role).glob("dataset-*.json")):
            rows = read(path)
            require(isinstance(rows, list), str(path))
            for row in rows:
                rid = row["id"]
                if rid in required:
                    require(pool.setdefault(rid, row) == row, f"Conflicting ID: {rid}")
    return pool.values()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="Directory containing the source subdirectories (dataset/)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-root", type=Path)
    mode.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    meta, members, locations = load_index()
    source = args.candidates.resolve(strict=True)
    target = args.output_root
    if target is not None:
        target = target.resolve()
        require(not target.is_relative_to(source), "Choose a separate output directory")
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent if target else None) as temp:
        stage = Path(temp)
        for ds, required in locations.items():
            assign(stage, ds, candidates(source / ds, required), meta, members)
            verify_source(stage, ds, meta, members, media=False)
        scene = stage / SCENE
        scene.parent.mkdir(parents=True)
        scene.write_bytes((INDEX / "scenario.json").read_bytes())
        if target:
            stage.rename(target)
    print("Verified 80 annotation files and the Edge6 scenario.")


if __name__ == "__main__":
    main()
