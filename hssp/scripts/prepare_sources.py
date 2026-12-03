"""Construct the HSSP client shards from normalized assignments or raw sources."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory


PACKAGE = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path):
    values = json.loads(path.read_bytes())
    if not isinstance(values, list) or not values:
        raise ValueError(f'Expected a nonempty record array: {path}')
    return values


def test_membership(source, shards):
    @lru_cache(maxsize=None)
    def size(name):
        return (source / name).stat().st_size

    @lru_cache(maxsize=None)
    def image_hash(name):
        return file_hash(source / name)

    def signature(row):
        images = row['image']
        names = (images,) if isinstance(images, str) else tuple(images)
        if not names or not all(isinstance(name, str) and name for name in names):
            raise ValueError('A record must reference at least one image')
        dialogue = json.dumps(row['conversations'], ensure_ascii=False, sort_keys=True,
                              separators=(',', ':'), allow_nan=False)
        return (dialogue, tuple(size(name) for name in names)), names

    tests = {test: [signature(row) for row in rows(source / test)] for _, test in shards}
    candidates = {key for items in tests.values() for key, names in items}
    training = defaultdict(set)
    for train, _ in shards:
        for row in rows(source / train):
            key, names = signature(row)
            if key in candidates:
                training[key].add(tuple(image_hash(name) for name in names))

    # Sizes screen out impossible matches. Ordered image hashes decide the match.
    return {test: {i for i, (key, names) in enumerate(items)
                   if key in training and tuple(image_hash(n) for n in names) in training[key]}
            for test, items in tests.items()}


def assemble(source, stage, assignments):
    shards = [(Path('dataset', ds, 'train', f'dataset-{sub}.json'),
               Path('dataset', ds, 'test', f'dataset-{sub}.json')) for ds, sub in assignments]
    excluded = test_membership(source, shards)
    for train, test in shards:
        if source != stage:
            (stage / train).parent.mkdir(parents=True, exist_ok=True)
            copyfile(source / train, stage / train)
        (stage / test).parent.mkdir(parents=True, exist_ok=True)
        if excluded[test]:
            retained = [r for i, r in enumerate(rows(source / test)) if i not in excluded[test]]
            if not retained:
                raise ValueError(f'Empty test task: {test}')
            (stage / test).write_bytes(json.dumps(retained, ensure_ascii=False, indent=4,
                                                  allow_nan=False).encode('utf-8'))
        elif source != stage:
            copyfile(source / test, stage / test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--data-root', type=Path, help='Root with normalized HSSP shards and images')
    inputs.add_argument('--raw-root', type=Path, help='Root with source datasets')
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--seed', type=int, help='Random seed for assignment from raw sources')
    parser.add_argument('--datasets', nargs='+', help='Source names to convert in raw mode')
    args = parser.parse_args()
    output = args.output_root.resolve()
    source = (args.data_root or args.raw_root).resolve(strict=True)
    if output.exists() or source == output or (source / 'dataset') in output.parents:
        parser.error('Choose a new output directory outside the input dataset tree')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.hssp-') as work:
        stage = Path(work) / 'build'
        stage.mkdir()
        if args.data_root:
            if args.seed is not None or args.datasets is not None:
                parser.error('--seed and --datasets apply to raw inputs')
            with (PACKAGE / 'manifests/tasks.csv').open(encoding='utf-8') as handle:
                assignments = [(r['dataset'], int(r['subset_id'])) for r in csv.DictReader(handle)]
            assemble(source, stage, assignments)
            for entry in json.loads((PACKAGE / 'manifests/frozen_files.json').read_bytes())['files']:
                if file_hash(stage / entry['path']) != entry['sha256']:
                    raise ValueError(f"Published assignment differs at {entry['path']}")
            for dataset in sorted({ds for ds, _ in assignments}):
                link = stage / 'dataset' / dataset / 'images'
                link.symlink_to((source / 'dataset' / dataset / 'images').resolve(strict=True),
                                target_is_directory=True)
        else:
            from source_parsers import DATASET_CONFIG, create_shards
            names = args.datasets or list(DATASET_CONFIG)
            if args.seed is None or len(set(names)) != len(names) or set(names) - DATASET_CONFIG.keys():
                parser.error('Specify --seed and distinct source names from the source registry')
            create_shards(source, stage, args.seed, names)
            assemble(stage, stage, [(n, i) for n in names for i in range(DATASET_CONFIG[n]['splits'])])
            (stage / 'BUILD.json').write_text(json.dumps({'seed': args.seed, 'datasets': names}),
                                               encoding='utf-8')
        stage.rename(output)
    print(f'HSSP shards written to {output}')


if __name__ == '__main__':
    main()
