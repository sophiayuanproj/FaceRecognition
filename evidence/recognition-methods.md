# How to check the recognition results

The Nicla's standard Registered ID camera test correctly named **70 of 100 enrolled portraits**. It returned an enrolled name for **4 of 300 unfamiliar portraits**. Each camera exposure has a ground-truth label, a returned decision and a frame ID. The laptop held the labels while the board made the decisions. [Camera exposure records](final-camera/camera-exposures.csv) · [Decisions on the same inputs across models](final-camera/paired-camera-decisions.csv)

## What counted as correct

- **Enrolled correct.** Count a presentation when the returned ID exactly equals its ground-truth ID (K01–K05). Divide by all scheduled enrolled presentations. A missed face, a declined match and the wrong enrolled name all remain in the denominator. Of the 100 enrolled presentations, 14 had no detected face, 16 produced a crop but no accepted name, and 70 received the right name. [Outcome counts](final-camera/camera-confusion.csv)
- **Unfamiliar falsely named.** Count an unfamiliar presentation whenever the camera returns *any* enrolled ID. Divide by all scheduled unfamiliar presentations in the specified dataset. A candidate with the highest score only counts as a name when the decision accepts it. Keep the 300 LFW portraits separate from the 120 unfamiliar doorway scenes and 20 empty scenes. [Per-exposure decisions](final-camera/paired-camera-decisions.csv)
- **Unit and repeats.** Each scheduled optical presentation contributes one final decision. The primary dataset contains 540 different images in ten predetermined orders, including 20 photos per enrolled person and ten photos per unfamiliar LFW person. There is no majority vote across photos, video frames or repeated renderings in this score. Retries for a scheduled exposure do not create another scored example. The primary denominator retains seven doorway exposures whose expected source could not be confirmed visually. [Methods and retry notes](final-camera/RESULTS.md) · [Outcome by condition and identity](final-camera/camera-breakdown.csv)
- **Uncertainty.** The primary percentages describe these photos and this camera-to-screen setup. The 300 unfamiliar portrait presentations represent 30 people. Resampling by person gives descriptive 95% percentile intervals of 66–74% for correct enrolled naming and 0.33–2.67% for false naming of unfamiliar portraits. In a separate cohort with one photo per unfamiliar person, the standard orientation falsely named 8/200 (4.0%, Wilson 95% interval 2.0–7.7%). [Primary cohort uncertainty calculations](final-camera/people-and-uncertainty.json) · [Follow-up records](final-camera/mirrored-camera-decisions.csv)

**Where two-out-of-three voting was used.** The optional A-full firmware policy confirms a name when the same enrolled ID appears twice among its last three eligible predictions. The software test feeds it K01 twice: the first prediction remains uncertain and the second confirms K01. The reported Registered ID camera accuracy counts one decision per scheduled portrait. The power-video scorer counts the first qualifying detection of each face appearance. The outdoor tally records one outcome per presentation. [A-full configuration](../bench/release/runtime_config.json#L187-L199) · [Firmware implementation](../FaceRecognition/firmware/runtime_support.py#L145-L174) · [Two-prediction test](../FaceRecognition/tools/verify_firmware_host.py#L207-L212) · [Video scoring](power-methods.md#how-watts-joules-and-delay-were-calculated) · [Outdoor tally](outdoor/README.md)

## Which device and input produced each result?

| Experiment | Input and execution | Result and evidence |
| --- | --- | --- |
| Primary camera test | The laptop displayed labeled target images at prescribed sizes and brightnesses. The Nicla photographed each target, ran native Haar, cropped a face when usable, then ran the larger staged model. | 70/100 correct enrolled, 4/300 false unfamiliar names. No false names on 120 doorway or 20 empty inputs. [Acquisition ledger](final-camera/camera-exposures.csv) |
| Matched compact model | The same Nicla ran the compact model on saved sensor crops from those exposures. Each exposure kept its original acquisition outcome. | 39/100 correct enrolled, 7 wrong enrolled names and 16/300 false unfamiliar names. The 15.8 ms median is for the compact embedding alone. The larger model's median identity time was 3.15 s across 360 invocations. [Matched decisions](final-camera/paired-camera-decisions.csv) · [Timing and acquisition breakdown](final-camera/RESULTS.md) |
| Mirroring | The Nicla flipped each eligible saved crop and ran one model pass at the same cutoff. Standard and mirrored outcomes are paired by exposure. | Primary: correct 70→72/100, false names 4→2/300. Follow-up: correct 30→30/50 on repeat enrolled photos, false names 8→2/200 on new unfamiliar people. A separate small live-camera run exercised the flip during capture. [Paired rows](final-camera/mirrored-camera-decisions.csv) · [Live run](final-camera/mirror-live.json) |
| Operating threshold | Replay the stored identity scores at cutoffs chosen in calibration. Keep every upstream acquisition outcome. | Changing the cutoff from 0.637 to 0.575 increased correct names from 70 to 76/100 and false unfamiliar names from 4 to 7/300. [Operating-point table](final-camera/camera-cutoffs.csv) |

“Large,” “medium” and “small” on the optical test mean that the rendered portrait occupied 76%, 54% or 32% of the shorter display dimension. The dim setting used 55% display-image brightness. These are controlled changes to the displayed picture. A physical walk past the camera, measured subject distance and measured ambient light each answer a different question. [Physical test and rendering breakdown](final-camera/RESULTS.md#portrait-size-and-lighting)

## Prepared crops and model routing

The desktop benchmark starts with the face already cropped. In the frozen LFW test, the compact model correctly named 76/100 enrolled photos and gave false names to 30/300 unfamiliar photos. The adaptive rule forwarded 103/400 portraits to the larger model, giving 93/100 correct and 4/300 false names. Running the larger model directly gave 98/100 correct and 5/300 false names. The reported 26.4% for the adaptive rule is mean estimated recognition multiply–accumulates divided by those of the direct larger model. Electrical power was measured in a separate experiment. [Desktop routing table](final-camera/prepared-crop-routing.csv) · [Power experiment](power-methods.md)

For the presentation rows, select `cohort=source-final`, `profile=broad`, and `rule=absolute_cutoff_distance`. For `policy=cascade`, select target calibration fractions 0 and 0.25 for compact-only and adaptive. Select `policy=staged_only_bypass_compact` for the larger-only reference. The file preserves the original `staged112/adaptive/CASCADE_RESULTS.csv`; the calibration/frozen policy code is in the [research source release](../research/final-campaign/README.md).

The separate direct-crop **hardware** test supplied the same frozen crops to the board, bypassing optical capture and localization. The larger model again gave 98/100 correct, with **6/300** false names in this run. On actual sensor crops, applying the frozen adaptive rule offline to the two models' on-board outputs gave 58/100 correct and 3/300 false names. This differs from capturing 50 repeat scenes to exercise the adaptive implementation directly on the device. [Prepared-crop board results](final-camera/registered-clean.json) · [Paired camera outputs](final-camera/paired-camera-decisions.csv) · [Test descriptions](final-camera/RESULTS.md)

## Data and models

The final named roster used LFW portraits of George W. Bush, Colin Powell, Tony Blair, Donald Rumsfeld and Gerhard Schröder. The larger recognizer adapted a pretrained MobileFaceNet representation, fitted a readout for the project roster, and ran on the board in 18 INT8 stages. Separate project splits cover enrollment, tuning and evaluation. The team checked that exact evaluation photos did not occur in its enrollment, fitting or calibration splits. The desktop and optical studies deliberately share 400 test portraits for the paired comparison. Upstream pretraining identities were outside the audit. [Research source, model fitting and split manifests](../research/final-campaign/README.md) · [Dataset sources](../DATA.md)

The earlier SurvFace five-person study used different identities and a different compact model. Its desktop replay and the Olivetti sanity check have distinct roles from the final LFW roster. WIDER FACE supplies labeled full scenes for detection, ChokePoint supplies doorway scenes and PASS supplies empty-scene controls. The external SurvFace check used 2,000 unfamiliar people, one prepared crop per person, with four false names. [Earlier SurvFace replay and scored rows](host-identity/README.md) · [External evaluations](final-camera/RESULTS.md#additional-training-and-independent-test-data) · [Source collections and access](../DATA.md)

## Face size on WIDER FACE

Three saved result tables expose the counts for the independent desktop checks. [SurvFace prepared crops](external-validation/SURVEILLANCE_EXTERNAL_RESULTS.json) · [WIDER detector comparison](external-validation/WIDER_EXTERNAL_RESULTS.json) · [Fresh WIDER second-pass comparison](external-validation/TILE_FRESH_RESULTS.json). The WIDER size experiment below uses a separate 90-scene selection.

The size chart used a **desktop OpenCV Haar detector** on 90 WIDER validation scenes. The same 116 labeled faces were scored in each condition. The 90 scenes were drawn, without duplicates, in ten batches from six held-out event groups. A baseline target had to be valid, at least 80% visible and at least 20 pixels on its shorter visible side. The scorer matched predicted boxes to targets one-to-one in descending intersection-over-union (IoU) order, requiring IoU ≥ 0.50. Matched faces divided by the same 116 targets gives 19/116 (16.4%) at baseline, 18/116 (15.5%) at 75% scale and 10/116 (8.6%) at 50% scale. The check digitally shrank whole scenes and used a desktop detector. [Per-scene records](wider-scale/scene_results.csv) · [Pooled counts](wider-scale/condition_results.csv) · [Batch counts](wider-scale/seed_results.csv) · [Scoring code](wider-scale/stress_detection.py)

## Outdoor printed portraits

The team reports that it showed the Nicla printed portraits outdoors, using five enrolled identities and multiple unfamiliar portraits. The team reported 55.2% correct names among enrolled presentations and 1.3% false accepts among unfamiliar presentations. [Team-supplied table and provenance](outdoor/README.md) · [Physical camera-to-screen records](final-camera/camera-exposures.csv)

## Recount the recorded decisions

From the repository root, using Python 3, run the existing camera and historical desktop checks. These read the released results without collecting new observations.

```sh
python3 tools/check_final_camera.py
python3 evidence/host-identity/replay_identity.py
```

To recalculate the WIDER chart from the saved scene records with Python's standard library:

```python
import csv
from collections import Counter

targets, matches = Counter(), Counter()
with open("evidence/wider-scale/scene_results.csv", newline="") as stream:
    for scene in csv.DictReader(stream):
        cond = scene["condition"]
        targets[cond] += int(scene["targets"])
        matches[cond] += int(scene["true_positive"])
for cond in ("clean", "scale_075", "scale_050"):
    print(cond, matches[cond], targets[cond], round(100 * matches[cond] / targets[cond], 1))
```

To reconstruct the WIDER presentation from source images, obtain the WIDER **validation images and face-box annotations** from [the data guide](../DATA.md). The root passed to `--wider-root` must contain `WIDER_val/images/` and `wider_face_split/wider_face_val_bbx_gt.txt`. Use a separate output directory. The reference environment used Python 3.9, OpenCV 4.10.0, NumPy 1.23.5 and Pillow 10.4.0. The receipt records the detector, annotation and split hashes. [Reference settings](wider-scale/summary.json) · [Event split](../detector/manifests/wider/wider_event_split.json)

```sh
python3 evidence/wider-scale/stress_detection.py --repo . \
  --wider-root "/path/to/widerface" --outdir "/tmp/wider-replay"
```
