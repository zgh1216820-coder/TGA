"""Read selected annotations and images from the eleven HSSP sources."""

import base64
import csv
import json
import tarfile
from collections import defaultdict
from contextlib import ExitStack
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

from edge6 import encode, pixels, read, relative, require, sha

MICRO = "malaria-microscopy-vqa"
DOCS = {"DocumentVQA", "InfoVQA"}
PARQUET = DOCS | {MICRO, "vqa-rad", "path-vqa", "ChartQA"}


def dialogue(row, question, answer):
    row["conversations"] = [
        {"from": "human", "value": "<image>\n" + question},
        {"from": "gpt", "value": answer},
    ]
    return row


def choice(row, stem, options, gold, multiple=False):
    keys = list(options)
    require(bool(gold) and set(gold) <= set(keys), row["id"])
    row["choice_keys"] = keys
    row["correct_options"] = list(gold)
    lines = [
        stem,
        *(f"{k}. {v}" for k, v in options.items()),
        "Choice list:[" + " | ".join(keys) + "]",
        "Give all correct option letters, separated by commas."
        if multiple
        else "Please answer with the correct option letter.",
    ]
    return dialogue(row, "\n".join(lines), ", ".join(gold))


def record(ds, rid, loc, item):
    image = f"dataset/{ds}/images/{rid}.jpg"
    row = {"id": rid, "source_locator": loc, "image": image}
    if ds in PARQUET:
        q = item.get("question") or item.get("query")
        if ds == MICRO:
            opts = {chr(65 + i): v for i, v in enumerate(item["choices"])}
            value = item["correct_answer"]
            if value not in opts:

                def norm(s):
                    return " ".join(str(s).casefold().split())

                matches = [k for k, v in opts.items() if norm(v) == norm(value)]
                require(len(matches) == 1, rid)
                value = matches[0]
            return choice(row, q, opts, [value])
        answers = item.get("answers", item.get("answer", item.get("label")))
        if isinstance(answers, dict):
            answers = answers["text"]
        if ds in DOCS:
            row["reference_answers"] = list(answers)
        if not isinstance(answers, list):
            answers = [answers]
        answer = next(str(v).strip() for v in answers if str(v).strip())
        return dialogue(row, q.strip(), answer)
    if ds == "ChemVQA-2K":
        return dialogue(row, item["question"].strip(), item["answer"].strip())
    if ds == "MMAD":
        pairs = [line.split(": ", 1) for line in item["options"].strip().splitlines()]
        require(len(dict(pairs)) == len(pairs), rid)
        return choice(row, item["question"].strip(), dict(pairs), [item["answer"]])
    if ds == "DrivingVQA":
        parts = item["questions"]
        if isinstance(parts, str):
            parts = [parts]
        stem = (
            "Question 1 (A, B): " + parts[0] + "\nQuestion 2 (C, D): " + parts[1]
            if item["has_multiple_questions"]
            else parts[0]
        )
        return choice(row, stem, item["possible_answers"], item["true_answers"], True)
    if ds == "Traffic-VQA":
        opt = item["optical_image_path"]
        row["image"] = [f"dataset/{ds}/optical/{PurePosixPath(opt).stem}.jpg", image]
        row["source_views"] = [opt, item["thermal_image_path"]]
        return dialogue(
            row,
            "<image>\nThe first image is optical and the second is thermal.\n"
            + item["question"].strip(),
            str(item["gt"]).strip(),
        )
    if ds == "InspecSafe-V1":
        rgb, expected, order, annotation = loc
        labels = sorted(
            {s["label"].strip() for s in item["shapes"] if s["label"].strip()}
        )
        require(
            sha(encode(labels)) == expected
            and sorted(order) == list(range(len(labels))),
            rid,
        )
        row["source_labels"] = labels
        row["source_locator"] = annotation or [rid.split("_")[1], rgb, labels]
        answer = (
            "Based on the image, the visible components or observations are: "
            + ", ".join(labels[i] for i in order)
            + "."
            if labels
            else "I cannot identify any specific industrial components or anomalies in this image."
        )
        return dialogue(
            row,
            "What industrial components or anomalies are visible in this image? Please list them.",
            answer,
        )
    raise ValueError(ds)


def jpeg(blob):
    from PIL import Image

    with Image.open(BytesIO(blob)) as im:
        out = BytesIO()
        im.convert("RGB").save(out, format="JPEG", quality=75)
    return out.getvalue()


def save(root, name, blob):
    target = root / relative(name)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)


def group_by_file(locations):
    groups = defaultdict(dict)
    for rid, (name, number) in locations.items():
        require(number not in groups[name], rid)
        groups[name][number] = rid
    return groups


def parquet(ds, raw, out, locations):
    import pyarrow.parquet as pq

    for name, indices in group_by_file(locations).items():
        offset = 0
        with pq.ParquetFile(raw / relative(name)) as f:
            for batch in f.iter_batches(batch_size=32):
                for i in range(batch.num_rows):
                    rid = indices.get(offset + i)
                    if rid is None:
                        continue
                    item = batch.slice(i, 1).to_pylist()[0]
                    row = record(ds, rid, locations[rid], item)
                    image = item["image"]
                    blob = image["bytes"] if isinstance(image, dict) else image
                    require(bool(blob), rid)
                    save(out, row["image"], jpeg(blob))
                    yield row
                offset += batch.num_rows


def traffic(ds, raw, out, locations):
    import ijson

    for role, indices in group_by_file(locations).items():
        with (raw / f"{role}_dataset.json").open("rb") as f:
            for i, item in enumerate(ijson.items(f, "item")):
                if i not in indices:
                    continue
                rid = indices[i]
                row = record(ds, rid, locations[rid], item)
                for name, target in zip(row["source_views"], row["image"]):
                    if not (out / relative(target)).exists():
                        save(out, target, jpeg((raw / relative(name)).read_bytes()))
                yield row


def archives(ds, raw, out, locations):
    with ExitStack() as stack:
        if ds == "MMAD":
            zips = {}
            with (raw / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            for rid, loc in locations.items():
                item = rows[loc[1]]
                image = item["query_image"]
                domain = relative(image).parts[0]
                if domain not in zips:
                    zips[domain] = stack.enter_context(ZipFile(raw / (domain + ".zip")))
                row = record(ds, rid, loc, item)
                save(out, row["image"], jpeg(zips[domain].read(image)))
                yield row
            return
        chem = ds == "ChemVQA-2K"
        if chem:
            with (raw / "ChemVQA_2K_full.csv").open(
                encoding="utf-8-sig", newline=""
            ) as f:
                data = {"ChemVQA_2K_full.csv": list(csv.DictReader(f))}
        else:
            data = {role: read(raw / f"{role}.json") for role in ["train", "test"]}
        z = stack.enter_context(
            ZipFile(raw / ("ChemVQA_2K_images.zip" if chem else "images.zip"))
        )
        members = defaultdict(list)
        for f in z.infolist():
            if not f.is_dir() and "__MACOSX/" not in f.filename:
                members[PurePosixPath(f.filename).name].append(f)
        for rid, loc in locations.items():
            item = data[loc[0]][loc[1]]
            name = PurePosixPath(item["image_name" if chem else "img_filename"]).name
            require(len(members[name]) == 1, f"Image lookup: {name}")
            row = record(ds, rid, loc, item)
            save(out, row["image"], jpeg(z.read(members[name][0])))
            yield row


def inspection(ds, raw, out, locations):
    from PIL import Image

    for role in ("train", "test"):
        path = raw / (role + ".tar.gz")
        wanted = defaultdict(list)
        for rid, (rgb, label_hash, _, _) in locations.items():
            if rid.startswith(ds + "_" + role + "_"):
                wanted[(rgb, label_hash)].append(rid)
        label_hashes = {k[1] for k in wanted}

        def match(item, tag, blob, wanted=wanted):
            jpg = jpeg(blob)
            with Image.open(BytesIO(jpg)) as im:
                rgb = pixels(im.convert("RGB"))
            with Image.open(BytesIO(blob)) as im:
                original = pixels(im.convert("RGB"))
            for key, data in ((rgb, jpg), (original, blob)):
                for rid in wanted.pop((key, tag), []):
                    row = record(ds, rid, locations[rid], item)
                    save(out, row["image"], data)
                    yield row

        pairs = {}
        with tarfile.open(path, "r|*") as archive:
            for entry in archive:
                name = PurePosixPath(entry.name)
                if not entry.isfile() or name.suffix.lower() != ".json":
                    continue
                item = json.loads(archive.extractfile(entry).read())
                labels = sorted(
                    {
                        s["label"].strip()
                        for s in item.get("shapes", [])
                        if s["label"].strip()
                    }
                )
                tag = sha(encode(labels))
                if tag not in label_hashes:
                    continue
                pairs[name.with_suffix("")] = (
                    {"shapes": [{"label": s} for s in labels]},
                    tag,
                )
                if item.get("imageData"):
                    yield from match(item, tag, base64.b64decode(item["imageData"]))
        if wanted:
            with tarfile.open(path, "r|*") as archive:
                for entry in archive:
                    name = PurePosixPath(entry.name)
                    key = name.with_suffix("")
                    if (
                        not entry.isfile()
                        or name.suffix.lower() not in (".jpeg", ".jpg", ".png")
                        or key not in pairs
                    ):
                        continue
                    item, tag = pairs[key]
                    yield from match(item, tag, archive.extractfile(entry).read())
                    if not wanted:
                        break
        require(
            not wanted,
            f"Inspection records without a matching image and label set: {len(wanted)}",
        )


def convert(ds, raw, out, locations):
    reader = (
        parquet
        if ds in PARQUET
        else {"Traffic-VQA": traffic, "InspecSafe-V1": inspection}.get(ds, archives)
    )
    return reader(ds, raw / ds, out, locations)
