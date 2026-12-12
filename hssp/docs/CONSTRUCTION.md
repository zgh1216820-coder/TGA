# HSSP Edge6 construction

Run commands from `hssp/`. The [source registry](../configs/sources.json) specifies the repository, revision and file selection for each source. The [task table](../manifests/tasks.csv) gives the client, stage, model, subset and evaluation metric.

## Record assignment

1. Read the upstream records selected by [the source locators](../manifests/edge6/locators.json.gz). Parquet and CSV offsets start at zero. DrivingVQA uses JSON keys. InspecSafe-V1 uses the image and the set of shape labels.
2. Build the human and assistant turns and write RGB JPEG images at quality 75. Traffic-VQA supplies two images in optical, thermal order. DrivingVQA keeps the complete set of correct letters. DocumentVQA and InfoVQA keep the training answer and all reference answers.
3. For each task, select IDs in [manifest order](../manifests/edge6/membership.json.gz). Training membership is disjoint across clients. Test pools are shared by tasks from the same source. Training and test ID sets are disjoint. Different questions can use the same image.
4. Compare the 80 ordered JSON files with the [file checksums](../manifests/expected_files.csv). Put the [scenario](../manifests/edge6/scenario.json) at `scenarios/HSSP_edge6_llava_llama_1B_3B.json` under the data root.

## Verification and reuse

```bash
python scripts/verify_release.py
python scripts/verify_release.py --data-root outputs/edge6
python scripts/verify_release.py --data-root outputs/edge6 --pixels
```

The first command checks the split index and task schedule. With a data root, the verifier also checks ordered annotations, image paths and the scenario. The optional pixel check hashes decoded RGB bytes and image dimensions for each of the 168,419 referenced paths.

To assemble an existing normalized Edge6 directory, supply the root containing `dataset/`. The builder links image directories by default. Add `--copy-media` for an independent copy.

```bash
python scripts/prepare_sources.py --data-root outputs/edge6 --output-root outputs/assembled
```

To replay only the annotations from normalized candidate arrays, use a new output directory.

```bash
python scripts/replay_frozen.py --candidates outputs/edge6/dataset --check-only
python scripts/replay_frozen.py --candidates outputs/edge6/dataset --output-root outputs/replay
python scripts/verify_release.py --data-root outputs/replay --annotations-only
```

## Scoring

Use `paper_metric` in the task table. For choice tasks, compare predicted and gold letter sets exactly. For open questions, encode the answer with the receiving model's tokenizer. For DocumentVQA and InfoVQA, select the reference with the highest token-set F1 for each prediction, breaking ties by Unicode lexical order. Sum the intersection, predicted and reference set sizes over a task before calculating precision, recall and F1. Average task scores separately for Self and Others.

## Scoring saved predictions

Each task file is a JSON array with `sentence` and `gt_sentence`. Include `reference_answers` for multi-reference tasks and the question with its options in `input` for choice tasks.

```bash
python -m pip install -r requirements-eval.txt
python scripts/evaluate_saved.py --mode choice --predictions choice.json
python scripts/evaluate_saved.py --mode open --predictions open.json --tokenizer /path/to/receiver-tokenizer
```
