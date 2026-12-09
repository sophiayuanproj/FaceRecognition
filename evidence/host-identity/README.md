# Reproduce the computer recognition test

We ran the application’s 101,576-byte INT8 embedding network on stored 96 × 96 grayscale SurvFace crops. For each crop that passed the brightness and contrast checks, the firmware’s cosine matcher ranked five gallery templates. This experiment supplies an already-cropped face to the network. Camera capture, face detection and on-board timing belong to different experiments.

At the application cutoff of 0.65, TensorFlow Lite 2.16.2 correctly accepted **32 of 100 enrolled crops** and falsely accepted **300 of 300 unknown crops**. TensorFlow 2.10.1 correctly accepted 33 enrolled crops and falsely accepted the same 300 unknown crops. Thus a small change between desktop runtimes changes one headline percentage point. Unknown rejection failed on these stored crops in both runs.

| Effective cutoff | Correct enrolled, TF 2.16.2 | Unknown false accepts, TF 2.16.2 |
| --- | ---: | ---: |
| 0.65 | 32/100 | 300/300 |
| 0.95 | 25/100 | 250/300 |
| 0.98 | 15/100 | 145/300 |
| 0.991324 | 5/100 | 23/300 |

### Inspect the measurements on any computer

From the cloned project root, run the following command with Python 3.9 or newer. It uses the standard library and finishes in about a second.

```sh
python3 evidence/host-identity/replay_identity.py
```

The command reads the CSV and prints both runtimes’ result tables to the terminal. They are percentages of all enrolled presentations or all unknown presentations, respectively. A rejected or incorrectly identified enrolled face stays in the enrolled denominator. The 400 records are distinct crop groups with 20 crops per enrolled label. Prior model development or calibration exposed these benchmark roles, so they describe performance on reused data. They do not estimate generalization to fresh subjects. Lowering the cutoff makes it easier for *any* candidate to pass and cannot change which gallery person ranked first.

### Recompute predictions from the original images

Grading the aggregate results requires no images. To run inference independently, obtain the exact transformed SurvFace archive under the terms described in [DATA.md](../../DATA.md). The script checks its SHA-256, the network, the five template vectors, and each input crop. It reads images directly from the local ZIP. It creates no image copies.

From the repository root on the tested Intel Mac, after the training environment described in [TRAINING.md](../../TRAINING.md) is installed, run:

```sh
work/model-training/.venv/bin/python evidence/host-identity/replay_identity.py --archive /path/to/survface_96.zip
```

The independent image check supports recorded desktop TensorFlow 2.10.1 and 2.16.2 and requires NumPy and Pillow. Budget roughly one minute after setup and about 435 MB for the data ZIP. The training environment on Apple Silicon selects a different TensorFlow build. The standard-library replay above works independently of that setup. A successful image check reports that all 400 candidate decisions and cosine scores agree with the recorded runtime. Scores are compared within 0.000001. Other numerical backends may behave differently.

### Reading the ledger

Each CSV row gives an anonymous case number, its reference category, and the strongest candidate and cosine score from each runtime. Empty prediction fields indicate the crop failed the quality check. The two hashes identify the ZIP member name and the original encoded image for reproducing authorized inputs. All five gallery IDs are project codes. No subject names, images, or embedding vectors are included in the ledger.

This score ledger reproduces the desktop crop experiment. In a separate outdoor check, the team showed the Nicla printed portraits of five enrolled identities and multiple unfamiliar people. The team reported 55.2% correct identification among enrolled presentations and 1.3% false acceptance among unfamiliar presentations. The [outdoor evidence note](../outdoor/README.md) is linked here.
