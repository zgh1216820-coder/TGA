"""Fixed Edge6 task membership and validation (standard library only)."""

import csv
import gzip
import hashlib
import json
import struct
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "manifests" / "edge6"
SCENE = "scenarios/HSSP_edge6_llava_llama_1B_3B.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pixels(rgb):
    return sha(struct.pack(">II", *rgb.size) + rgb.tobytes())


def read(path):
    return json.loads(path.read_bytes())


def relative(name):
    p = PurePosixPath(name)
    require(
        not p.is_absolute()
        and ".." not in p.parts
        and "\\" not in name
        and ":" not in name,
        name,
    )
    return p


def registry():
    return read(ROOT / "configs/sources.json")


def load_index():
    meta = read(INDEX / "files.json")
    for name in ("scenario.json", "membership.json.gz", "locators.json.gz"):
        require(sha((INDEX / name).read_bytes()) == meta["index"][name], name)
    with (ROOT / "manifests/expected_files.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        table = list(csv.DictReader(f))
    require(
        len(table) == 80
        and {
            x["path"]: {"rows": int(x["row_count"]), "sha256": x["sha256"]}
            for x in table
        }
        == meta["files"],
        "File index",
    )
    scene = read(INDEX / "scenario.json")
    members, locations = [
        json.loads(gzip.decompress((INDEX / n).read_bytes()))
        for n in ("membership.json.gz", "locators.json.gz")
    ]
    with (ROOT / "manifests/tasks.csv").open(encoding="utf-8", newline="") as f:
        tasks = {(int(t["client_id"]), int(t["stage"])): t for t in csv.DictReader(f)}
    require(
        len(scene) == 10 and len(tasks) == 40 and meta["scene"] == SCENE, "Schedule"
    )
    train, test, expected = set(), set(), set()
    pools = {}
    for cid, client in enumerate(scene):
        require(
            client["client_id"] == cid and len(client["datasets"]) == 4, f"Client {cid}"
        )
        for slot, spec in enumerate(client["datasets"]):
            ds, sub = spec["dataset"], spec["subset_id"]
            task = tasks[cid, slot]
            require(
                (ds, sub, client["model_id"], spec["type"])
                == (
                    task["dataset"],
                    int(task["subset_id"]),
                    task["model_id"],
                    task["answer_type"],
                ),
                "Task assignment",
            )
            for role in ("train", "test"):
                relative(ds)
                path = f"dataset/{ds}/{role}/dataset-{sub}.json"
                ids = members[path]
                require(
                    path not in expected
                    and len(ids) == len(set(ids)) == meta["files"][path]["rows"] > 0,
                    path,
                )
                expected.add(path)
                pairs = {(ds, i) for i in ids}
                if role == "train":
                    require(train.isdisjoint(pairs), f"Repeated train record in {path}")
                    train.update(pairs)
                else:
                    require(pools.setdefault(ds, ids) == ids, f"Test pool for {ds}")
                    test.update(pairs)
    require(train.isdisjoint(test), "Train/test ID overlap")
    require(
        expected == set(members) == set(meta["files"]) and len(expected) == 80,
        "Shard coverage",
    )
    require(
        {(ds, i) for ds in locations for i in locations[ds]} == train | test,
        "Source coverage",
    )
    require(set(locations) == set(registry()) == set(meta["media"]), "Source names")
    require(
        (
            len(train),
            len(test),
            sum(len(ids) for p, ids in members.items() if "/test/" in p),
        )
        == (151744, 9545, 36464),
        "Split totals",
    )
    return meta, members, locations


def file_list(members, ds):
    return {p: ids for p, ids in members.items() if p.startswith(f"dataset/{ds}/")}


def verify_source(root, ds, meta, members, media=True, pixel_check=False):
    paths = set()
    for p, ids in file_list(members, ds).items():
        content = (root / p).read_bytes()
        require(sha(content) == meta["files"][p]["sha256"], f"Annotation checksum: {p}")
        rows = json.loads(content)
        require([row["id"] for row in rows] == ids, p)
        for row in rows:
            images = row["image"]
            paths.update(images if isinstance(images, list) else [images])
    require(len(paths) == meta["media"][ds]["images"], f"Media count for {ds}")
    if media or pixel_check:
        hashes = {}
        for rel in sorted(paths):
            image = root / relative(rel)
            if not image.is_file() or not image.stat().st_size:
                raise FileNotFoundError(image)
            if pixel_check:
                from PIL import Image

                with Image.open(image) as im:
                    hashes[rel] = pixels(im.convert("RGB"))
        if pixel_check:
            require(
                sha(encode(hashes)) == meta["media"][ds]["sha256"],
                f"RGB fingerprint: {ds}",
            )
    return len(paths)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--pixels", action="store_true")
    parser.add_argument("--annotations-only", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=sorted(registry()))
    args = parser.parse_args()
    if args.pixels and (args.annotations_only or not args.data_root):
        parser.error("--pixels requires a data root with images")
    if not args.data_root and (args.annotations_only or args.datasets):
        parser.error("--datasets and --annotations-only require --data-root")
    meta, members, locations = load_index()
    print(
        "Edge6 manifest: 10 clients, 40 tasks, 151744 training rows, 9545 distinct tests, 36464 test positions"
    )
    if args.data_root:
        root = args.data_root
        for ds in args.datasets or sorted(locations):
            verify_source(
                root, ds, meta, members, not args.annotations_only, args.pixels
            )
            print(ds, "OK")
        if not args.datasets or set(args.datasets) == set(locations):
            require(
                (root / SCENE).read_bytes() == (INDEX / "scenario.json").read_bytes(),
                "Scenario",
            )


if __name__ == "__main__":
    main()
