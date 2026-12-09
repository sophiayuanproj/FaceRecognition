# Retraining and reproducing the camera study

**To use the camera today**, install the model already in `registered_setup/`. **To check the published scores today**, run `python3 tools/check_final_camera.py` at the repository root. Neither action requires training portraits.

The [research source archive](https://github.com/sophiayuanproj/FaceRecognition/releases/download/final-camera-2026-12-05/P04-recognition-research-source.zip) preserves the original directory layout, source for the compact fits and registered readout, gallery calibration, physical scoring, dataset-role manifests, scoring thresholds and SHA-256 inventory. Extract it inside a research copy of this repository to restore `outputs/retraining-dec05`, `outputs/nicla-physical-dec05` and the LFW manifests below `work/project-research-v5/`. Install the model-development dependencies separately from the dashboard. The reference experiments used TensorFlow 2.10.1 under Python 3.9; match the previous work/model-training environment to rerun the original experiments.

| Data | Role in the project |
|---|---|
| Labeled Faces in the Wild (LFW) | Public five-person enrollment, development/calibration and separate evaluation roles. Required to reconstruct the final named roster. |
| QMUL-SurvFace | Earlier five-person surveillance benchmark, compact-model work and a separate test on 2,000 unfamiliar surveillance subjects. |
| WIDER FACE | Test of detection across scenes and face sizes. It supplies boxes, not five-person labels. |
| ChokePoint | Doorway localization, crop-geometry development and separate unfamiliar-person evaluation. |
| PASS | Selected background images for the optical false-name control. |
| Nicla camera | The team's own measurements, including optical recaptures of presented targets. The research archive includes source identifiers and role definitions, not the team's private images. |

Place locally obtained LFW photographs in `work/project-research-v5/data/lfw_source/Person_Name/Person_Name_0001.jpg`. The source and role manifests store the SHA-256 of each original photograph. Use `outputs/retraining-dec05/PROTOCOL.md` for frozen split and threshold definitions. The archive includes `mobile/extract.py` and `mobile/train_gallery.py` for the fixed upstream representation and enrollment gallery fitting, `compact/` for CNN and readout training, and `staged112/` for converting the final integer graph into board-sized stages. `outputs/nicla-physical-dec05/repo/domain_data.py`, `domain_readout.py` and `domain_student.py` implement the 6,294-example follow-up. Historical camera-domain experiments also use locally collected captures and caches. Their public outputs can be verified independently from the per-exposure tables.

For the full earlier benchmark workflow, use [the main training guide](../../TRAINING.md) and [data preparation](../../DATA.md). Keep people assigned to the unknown evaluation split out of enrollment and calibration. Alternate renderings and crops of an original photograph belong in the same split. Ten seeds measure fitting or scheduling variability; repeated frames of a single person are correlated.
