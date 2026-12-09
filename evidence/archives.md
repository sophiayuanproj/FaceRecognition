# Evidence archives

The [GitHub Releases page](https://github.com/sophiayuanproj/FaceRecognition/releases) lists published downloads. The links below also work directly from a checkout.

## R19 raw meter archive

The original meter packets and device-event logs are unavailable in this repository. The published tables support an independent check of the ten paired power differences, the confidence interval, and the detection delays. Run `python3 paper/analysis/verify_paper_claims.py` from the repository root. [Window measurements](../paper/data/qualified-arms.csv) · [Paired measurements](../paper/data/primary-points.csv) · [Episode scores](../paper/data/qualified-episodes.csv) · [Inclusion ledger](../paper/data/final-block-ledger.csv)

Replaying the meter packets requires the original `Nicla_R19_Mac_Return_Belkin_10_Pairs_Final.zip` (41,332,455 bytes, SHA-256 `66f9d14dd4b75b87d79d974cd28dc17492c5f3625db6edbc3255911e347e2356`). If you already have it, put it in `assets/` and run `python3 tools/fetch_power_evidence.py` to verify it. [Packet replay instructions](power-methods.md#replay-the-saved-measurements)

## Historical research assets

The original `research-assets-2026-11-22` release is unavailable. The repository retains the measured firmware, selected model files, and historical score tables. [Bench fingerprints](../bench/RELEASE_HASHES.json) · [Model bundle](../FaceRecognition/models/deployment-v1/) · [Historical evaluation](host-identity/README.md)

The original training archive is `P04_Training_Artifacts_2026-11-22.zip` (1,187,767,872 bytes). If you already have it, run `python3 workflow/restore_artifacts.py --archive PATH --check` to validate the archive and its per-file inventory. [Size and checksums](../workflow/research-assets.json)

## Final camera

The committed software and recorded results are available here. Run `python3 tools/check_final_camera.py` to check the deployment files and recount the 790 exposures. [Installation and models](../registered_setup/README.md) · [Study results and measurements](final-camera/RESULTS.md) · [Model and dataset sources](../registered_setup/NOTICE.md)

The historical `P04-recognition-research-source.zip` associated with `final-camera-2026-12-05` is unavailable. Complete retraining requires the original research programs, split manifests and source images described in the [training guide](../research/final-campaign/README.md).

## Final submission

The original `final-submission-2026-12-05-r2` archive is unavailable. The repository includes the [final paper](../docs/downloads/P04_Final_Report.pdf), [paper source ZIP](../docs/downloads/paper-source.zip), [final presentation](../docs/downloads/P04_Final_Presentation.pdf), and [camera and power study records](../evidence/). The release named `v1.0.0-evidence` packages material from the reviewed Git revision and provides SHA-256 checksums for its downloads. [Published releases](https://github.com/sophiayuanproj/FaceRecognition/releases)

## Notes on the submitted figures

| Item | Repository evidence |
| --- | --- |
| Outdoor portraits, slide 6 | The outdoor table lists five enrolled portrait files and seven unfamiliar portrait files. Repeated presentations give 16/29 correct enrolled names and 1/75 false unfamiliar names. The original per-presentation device logs and gallery version are unavailable. [Team tally](outdoor/README.md) · [Image credits as recorded](outdoor/outdoor.csv) |
| Compact model, slide 5 | The earlier embedding model is 101,576 bytes. The final portrait model is 80,928 bytes and its recorded median embedding time is 15.755 ms. [Earlier model](../FaceRecognition/models/deployment-v1/integration_manifest.json#L28-L32) · [Final model](../registered_setup/compact_profile/models/deployment-v1/integration_manifest.json#L28-L32) · [Timing](final-camera/compact-clean.json#L53) |
| R19 clip coverage | Timing labels define four face segments. The medium and near hallway segments use the same source photograph and meet at 15 seconds. [Timeline](../docs/assets/data/power-records/clip-intervals.csv) · [Source photographs](optical-clip/README.md) |
| Historical SurvFace cutoffs | The recorded 5% calibration false-accept rate belongs to the fitted cutoff of 0.991324. The historical application used 0.65. On the 300 saved unfamiliar evaluation crops the two cutoffs yielded 23 and 300 false accepts respectively in TensorFlow Lite 2.16.2. [Calibration](../FaceRecognition/models/deployment-v1/embedding_gallery_calibration.json#L2-L17) · [Application gallery](../FaceRecognition/models/deployment-v1/fixed_roster_gallery.json#L2-L7) · [Evaluation replay](host-identity/README.md#L5-L12) |
