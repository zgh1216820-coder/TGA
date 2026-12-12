# HSSP · Heterogeneous Specialty Stream Protocol

[中文构建说明](docs/中文构建说明.md) · [Source datasets](docs/SOURCES.md) · [Construction](docs/CONSTRUCTION.md) · [Client tasks](manifests/tasks.csv)

HSSP Edge6 organizes 11 visual question answering datasets from six domains into 10 client streams. Each client follows four tasks for five communication rounds each. Clients 0–5 use a 1B model and clients 6–9 use a 3B model.

| Edge6 | Count |
| --- | ---: |
| Open-ended / choice tasks | 31 / 9 |
| Training records | 151,744 |
| Distinct test records | 9,545 |
| Test positions across 40 tasks | 36,464 |

Tasks from the same source share a test pool. Each training record belongs to one client task. Record identity is the source name plus the record ID.

## Build the dataset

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

[Paper experiment split](https://github.com/zgh1216820-coder/TGA/tree/05da3a6ef65ab85ddd7ec0fc70ff2314c791b1b0/hssp) · 151,744 training records and 39,240 test positions. Use the matching split for comparisons with the paper tables.
