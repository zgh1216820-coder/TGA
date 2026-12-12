# HSSP · Heterogeneous Specialty Stream Protocol

[中文构建说明](docs/中文构建说明.md) · [Source datasets](docs/SOURCES.md) · [Construction](docs/CONSTRUCTION.md) · [Client tasks](manifests/tasks.csv)

HSSP Edge6 organizes 11 visual question answering datasets from six domains into 10 client streams. Each client follows four tasks for five communication rounds each. Clients 0–5 use a 1B model and clients 6–9 use a 3B model.

## Data splits

| Use | Training records | Distinct tests | Test positions | Manifest |
| --- | ---: | ---: | ---: | --- |
| Paper results | 151,744 | 10,240 | 39,240 | [IDs](manifests/paper/membership.json.gz) · [Checksums](manifests/paper/expected_files.csv) |
| Edge6 build | 151,744 | 9,545 | 36,464 | [IDs](manifests/edge6/membership.json.gz) · [Checksums](manifests/expected_files.csv) |

The 40 tasks include 31 open-ended and nine choice tasks. Each training record belongs to one task. Tasks from the same source share a test pool, so each test record can occupy several positions in the schedule.

Use the paper manifest to check the reported scores. Each compressed JSON file maps an annotation path to ordered record IDs. Each CSV gives the record count and SHA-256 digest of each annotation file.

## Build Edge6

Use Python 3.10 or later. Run these commands from the repository root. The first check uses only the Python standard library.

```bash
cd hssp
python scripts/verify_release.py
python -m pip install -r requirements.txt
python scripts/download_source.py --list
python scripts/download_source.py --raw-root raw
python scripts/prepare_sources.py --raw-root raw --output-root outputs/edge6
python scripts/verify_release.py --data-root outputs/edge6 --pixels
```

The downloader reads [pinned Hugging Face revisions](configs/sources.json). Obtain each dataset under its upstream terms and cite its authors. Images, question and answer text, and model weights stay outside Git.

## Try a single source

```bash
python scripts/download_source.py --source vqa-rad --raw-root raw
python scripts/prepare_sources.py --datasets vqa-rad --raw-root raw --output-root outputs/edge6
python scripts/verify_release.py --datasets vqa-rad --data-root outputs/edge6 --pixels
```

You can continue with the full commands in the same directories. The builder verifies completed sources and writes the scenario once all 11 are available. Use `outputs/edge6` as the data root. Each task reads `dataset/<source>/{train,test}/dataset-<subset_id>.json` and resolves image paths relative to this root.

## Evaluation

Self covers the four tasks of each receiving client. Others covers the remaining 36. Report the mean task score within each group. Choice answers use exact option-set accuracy. Open answers use token-set F1 with the receiver's tokenizer. See [scoring details](docs/CONSTRUCTION.md#scoring).
