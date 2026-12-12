# HSSP data sources

Download the upstream files under their respective access and licensing terms. Follow each dataset card for citation instructions. The [registry](../configs/sources.json) lists the exact paths and revisions.

| HSSP name | Hugging Face revision | Training rows | Distinct tests |
| --- | --- | ---: | ---: |
| ChartQA | [HuggingFaceM4/ChartQA @ b605b6e08b](https://huggingface.co/datasets/HuggingFaceM4/ChartQA/tree/b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5) | 16,000 | 1,000 |
| ChemVQA-2K | [chandrabhuma/ChemVQA-2K @ d7b48ebcb3](https://huggingface.co/datasets/chandrabhuma/ChemVQA-2K/tree/d7b48ebcb3ae54694fa5ec58ab8dbde11ff4d4dd) | 15,392 | 944 |
| DocumentVQA | [lmms-lab/DocVQA @ 539088ef8a](https://huggingface.co/datasets/lmms-lab/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e) | 16,000 | 1,000 |
| DrivingVQA | [EPFL-DrivingVQA/DrivingVQA @ 02ce870cfe](https://huggingface.co/datasets/EPFL-DrivingVQA/DrivingVQA/tree/02ce870cfe037b93cc034034cd747a7eecdd455c) | 3,142 | 789 |
| InfoVQA | [lmms-lab/DocVQA @ 539088ef8a](https://huggingface.co/datasets/lmms-lab/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e) | 16,000 | 1,000 |
| InspecSafe-V1 | [Tetrabot2026/InspecSafe-V1 @ f3cb7d3e78](https://huggingface.co/datasets/Tetrabot2026/InspecSafe-V1/tree/f3cb7d3e7827c1afc1c5bfd0524257984bba46ab) | 3,763 | 998 |
| MMAD | [jiang-cc/MMAD @ c4ed190dcb](https://huggingface.co/datasets/jiang-cc/MMAD/tree/c4ed190dcb530f2f673ab293e575ad32054bb3cf) | 16,000 | 1,000 |
| Traffic-VQA | [YuYu2004/Traffic-VQA @ 615860cbf4](https://huggingface.co/datasets/YuYu2004/Traffic-VQA/tree/615860cbf4b9df03fa8801edbc10892e52ca7a2f) | 28,000 | 1,000 |
| malaria-microscopy-vqa | [EricPeter/malaria-microscopy-vqa @ be88bdc5cf](https://huggingface.co/datasets/EricPeter/malaria-microscopy-vqa/tree/be88bdc5cf093c034cf91c9b1d23ea26146b5679) | 16,000 | 363 |
| path-vqa | [flaviagiammarino/path-vqa @ 1685832883](https://huggingface.co/datasets/flaviagiammarino/path-vqa/tree/1685832883334b5bb5beaf4e4b333fdeecaa4ad9) | 19,654 | 1,000 |
| vqa-rad | [flaviagiammarino/vqa-rad @ bcf91e7654](https://huggingface.co/datasets/flaviagiammarino/vqa-rad/tree/bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9) | 1,793 | 451 |

From the `hssp/` directory, list all sources or download a single source as follows.

```bash
python scripts/download_source.py --list
python scripts/download_source.py --raw-root raw --source vqa-rad
```

Omit `--source` to fetch all 11. For manual downloads, keep repository-relative filenames under `raw/<HSSP name>/`. DocumentVQA and InfoVQA use separate configurations of the same repository.
