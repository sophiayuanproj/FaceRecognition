# October 2026 custom embedding study

This study compared base and tiny supervised-contrastive models on 96×96 grayscale SurvFace crops. Each model produced a 64-value embedding. See the [training and board results](reports/final-training-deployment-report.md) for the original split, threshold, device tests and limitations. The [current training guide](../../TRAINING.md) covers the later five-person models.

## Reproduce a validation run

Prepare the local archives and regenerate the dataset inventory using the [data restoration instructions](../../DATA.md). The original Intel Mac run used Python 3.9 and the versions in [requirements-lock.txt](requirements-lock.txt). From the repository root, use a fresh output directory for each variant.

```sh
work/model-training/.venv/bin/python work/model-training/scripts/train_embedder.py \
  --seed 20261021 --objective supcon --epochs 12 --model-variant base \
  --output work/model-training/runs/base-replay
work/model-training/.venv/bin/python work/model-training/scripts/convert_eval.py \
  --run-dir work/model-training/runs/base-replay --validation-only \
  --float-output work/model-training/runs/base-replay/float.tflite \
  --int8-output work/model-training/runs/base-replay/int8.tflite
```

Use `--model-variant tiny` and a separate run directory for the smaller model. Training and validation used disjoint identities. The final SurvFace pair labels were evaluated once for the original selected model. The expanded campaign used validation pairs only.

## Results and methods

- [45-run architecture campaign](reports/research_seed_architecture_campaign_20261021_summary.md) and [five-seed pilot](reports/pilot_seed_sweep_20261021_summary.md). The original INT8 converter included validation identities in its calibration pool. Both series were re-exported and rescored with representative images drawn from the exact training records after duplicate filtering and the per-identity cap. The pilot used different thread settings and has its own summary.
- [Experiment plans](experiments/). The scripts [run_training_matrix.py](scripts/run_training_matrix.py) and [run_eval_matrix.py](scripts/run_eval_matrix.py) read a plan via `--plan`. The saved evaluation plans refer to the original machine's run directories.
- [Board and host comparison](reports/final-training-deployment-report.md#nicla-deployment-and-board-checks). The [sample preparer](scripts/prepare_board_eval.py) builds temporary grayscale crops and host reference outputs. The [board evaluator](../../FaceRecognition/firmware/board_eval_embeddings.py) reads those crops from `/flash/board_eval/`. The [comparison script](scripts/compare_board_eval.py) checks the serial log against the host outputs. Remove temporary crops, manifests, and raw vector logs after the comparison.
- [Compression and edge-case tests](reports/compression-edge-case-report-20261022.md) cover the host stress tests, the Nicla format matrix, and the on-device guards.
