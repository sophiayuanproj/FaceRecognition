# How we measured power and scored the replay

[Watch or download the 29-second stimulus](https://raw.githubusercontent.com/sophiayuanproj/FaceRecognition/main/work/project-research-v5/bench/live-pipeline-20261110/conditions/power/power-bodycam-v1.webm) · [Raw meter records and replay code (ZIP)](https://github.com/sophiayuanproj/FaceRecognition/releases/download/research-assets-2026-11-22/Nicla_R19_Mac_Return_Belkin_10_Pairs_Final.zip) · [Clip labels and face coordinates](../work/project-research-v5/bench/live-pipeline-20261110/conditions/power/VIDEO_MANIFEST.json) · [Rebuild the stimulus](optical-clip/README.md)

On the repeated clip, fixed checking drew **680.29 mW** and scene-gated checking drew **630.75 mW** at the Nicla's USB input. Both schedules detected the same three of four labeled face segments per playback. The median first matching box arrived 0.65 s after segment onset with fixed checking and 1.38 s after onset with gating. [Paired power rows](../paper/data/primary-points.csv) · [Workload rows](../paper/data/qualified-arms.csv) · [Segment rows](../paper/data/qualified-episodes.csv)

## What the camera saw

A physical Nicla Vision photographed a monitor playing 580 video frames at 20 frames/s. The clip uses annotated WIDER FACE photographs and PASS backgrounds. Zoom and wet-lens blur were rendered into the clip. The intervals below start on their first frame and end immediately before the listed end time. [Frame-level source manifest](../work/project-research-v5/bench/live-pipeline-20261110/conditions/power/VIDEO_MANIFEST.json)

| Time (s) | Target | Frames |
| --- | --- | ---: |
| 0–4 | Empty scene | 80 |
| 4–8 | Far outdoor face | 80 |
| 8–12 | Empty scene | 80 |
| 12–15 | Hallway face, medium | 60 |
| 15–18 | Same hallway face, near | 60 |
| 18–21 | Empty scene with glare | 60 |
| 21–25 | Far face, simulated wet lens | 80 |
| 25–29 | Empty scene | 80 |

**Scene occupancy** was 280 face-present frames out of 580, or **48.3%** (14 seconds with a face, 15 without). The same hallway photograph spans the two adjacent labeled segments. The fraction of time a person might be visible on a walk would depend on the route.

**Detector activity** has a different denominator. Across the accepted scene-gated runs, the board invoked the detector on **160 of 739 eligible observations (21.7%)**. It skipped 579 observations, ran on 57 scene-change triggers and ran on 103 periodic checks. These are counts of decisions to run the detector. The meter measured time-averaged whole-board power. [Per-start trigger counts](../paper/analysis/gate-path-by-boot.csv) · [Trigger analysis](../paper/analysis/replay_secondary_results.py)

## What changed between the metered runs

The Windows host logged an inline FNIRSI FNB-C2 meter on the Belkin USB supply path. The camera stayed awake. Within each physical start, the board ran capture only, capture with detector only, fixed full, and scene-gated full. Both full conditions used the same native Haar detector and small embedding network. The network processed usable crops with known-name acceptance disabled. The fixed policy ran the detector on each eligible frame. With the gate enabled, a change of eight gray levels in the mean or six in the standard deviation could trigger a search after a 500 ms minimum interval. A periodic search was due on the first eligible frame after approximately two seconds. Both full policies had a configured 250 ms interval. [Measured release configuration](../bench/release/runtime_config.json) · [Hardware and timing setup](../work/project-research-v5/bench/live-pipeline-20261110/conditions/power/WINDOWS_VIDEO_POWER_BENCH.md) · [Accepted and excluded starts](../paper/data/final-block-ledger.csv)

Each accepted block had a distinct board boot and meter run. All four arm windows had to pass. The fixed full run preceded the scene-gated full run in five of the ten accepted blocks. Qualification checked the intended video, pre/post checkerboard corner drift (at most 3 px), raw per-slot voltage and current (4.75–5.25 V, 0.05–0.20 A), meter report gaps (at most 200 ms), clock agreement (within 100 ms), and coverage by linked observations. The ledger gives a reason for each of 28 excluded attempts. The ten admitted starts yield 40 workload windows. The repetition measures variability on this board, clip and meter. [Per-attempt ledger](../paper/data/final-block-ledger.csv) · [Qualification protocol](../paper/main.tex)

## How watts, joules and delay were calculated

1. **Power per workload.** The decoder recovers four paired voltage/current slots per valid AA04 report and averages their four products in watts. It interpolates at the browser's playback start and end on the Windows UTC clock and integrates with trapezoids over the bracketed timestamps. The integral is energy in joules. Dividing it by the measured playback duration (29.000–29.017 s) gives mean power. The resulting means were 608.72 mW for capture, 670.17 mW for detector only, 680.29 mW for fixed full and 630.75 mW for gated full. [Per-window power, duration and joules](../paper/data/qualified-arms.csv) · [Raw decode and replay packet](https://github.com/sophiayuanproj/FaceRecognition/releases/download/research-assets-2026-11-22/Nicla_R19_Mac_Return_Belkin_10_Pairs_Final.zip)
2. **Savings and uncertainty.** Subtract gated from fixed within each start, then average the ten differences. This gives **49.54 mW saved**. Dividing by the fixed mean gives **7.28%**. The two-sided paired Student t interval, using the standard error of the ten differences and nine degrees of freedom, is **46.97–52.12 mW**. All ten differences favored gating. Multiplying the mean saving in watts by exactly 29 s gives **1.44 J** standardized to one clip. The CSV also provides actual per-window joules. [Paired differences](../paper/data/primary-points.csv) · [Statistics script](../paper/analysis/verify_paper_claims.py)
3. **Correct detection.** A camera calibration projects each source annotation into sensor coordinates at its video timestamp. The scorer links completed observations to their boot and frame IDs, counts each distinct frame once, and discards the first and last 350 ms of each segment for segment scoring. A match requires exactly one detected region and intersection-over-union of at least 0.30 with the projected box. One qualifying frame is enough for that segment. More matching frames during the same segment still count as one hit. A “matched identity run” additionally requires the crop to cover at least 80% of the annotated face and embedding inference to complete. This checks acquisition and inference, without assigning a correct name or voting across frames. The electrical integral uses the whole playback, including segment boundaries. [Spatial and timestamp rules](../work/project-research-v5/bench/live-pipeline-20261110/conditions/power/video_frame_evidence.py) · [Scoring implementation](../work/project-research-v5/bench/live-pipeline-20261110/conditions/power/run_video_power.py)
4. **Coverage and first detection.** Each full policy had 40 opportunities (four positive segments × ten starts). Both matched 30/40, missing the far outdoor face each time. Delay is the media time of the first matching box minus the scripted start of its segment. The median of the 30 matched delays was 0.64525 s for fixed and 1.38330 s for gated. A missed segment counts in coverage and has a blank latency. Empty segments are also labeled separately. The metered runs logged 498 versus 160 detector calls and 158 versus 56 completed embeddings. [Per-segment observations](../paper/data/qualified-episodes.csv) · [Per-workload counts](../paper/data/qualified-arms.csv)

## Replay the saved measurements

Use Python 3.11 or newer. From the repository root, download the checksum-verified capture, recheck the plotted rows, and then decode the original packets. This can run on a laptop without a board or meter.

```sh
python3 tools/fetch_power_evidence.py
python3 paper/analysis/verify_paper_claims.py \
  --power-archive assets/Nicla_R19_Mac_Return_Belkin_10_Pairs_Final.zip
python3 -m zipfile -e assets/Nicla_R19_Mac_Return_Belkin_10_Pairs_Final.zip assets/power-evidence
cd assets/power-evidence
python3 resume/replay_belkin_primary.py \
  --runs resume --schedule prior-results/final-block-ledger.csv --expect-count 10
```

The raw decoder reports **40 windows** and **−0.04954353 W** for gated minus fixed. Its maximum absolute disagreement with the saved window means is under **0.000000004 W**. To inspect one accepted start, open `resume/primary-R19-B01-A08/meter/raw_packets.jsonl` inside the ZIP. Its `meter/decoded_samples.csv`, `paired/01-fixed-small/RESULT.json`, `report-binding.json` and `frozen-acceptance.json` connect the messages to the clip window, arm and qualification limits. [Archive checksum and fetching code](../tools/fetch_power_evidence.py) · [Saved independent replay](../work/project-research-v5/final-readiness-2026-11-12/RAW_POWER_REPLAY.json)

From the repository root, regenerate the per-boot trigger counts and the first matching box for each segment. To regenerate the plotted power figures, follow the plotting instructions (Matplotlib required). [Rebuild the plots](../paper/analysis/README.md)

```sh
python3 paper/analysis/replay_secondary_results.py \
  assets/Nicla_R19_Mac_Return_Belkin_10_Pairs_Final.zip --output assets/regenerated-gate
```

## Compact video replay and the classroom demo

A separate physical-camera replay of the same clip used the later compact recognizer. Across ten playbacks per policy, the board recorded **530 versus 154 detector calls**, **194 versus 69 embeddings**, and **30/40 versus 25/40 matched segments** (fixed versus gated). Six unsuccessful attempts are recorded in the compact replay summary. This experiment measured activity and coverage. The electrical saving above belongs to the metered R19 comparison. [Compact replay by run and policy](final-camera/video.json) · [Compact results verifier](../tools/check_final_camera.py)

During the classroom demonstration the team used the fixed setting inadvertently. Repeated processing while a portrait stayed still was consistent with that setting. In the compact interface, F checks each eligible frame and T applies scene gating. The dashboard's separate Registered ID mode explicitly sends a fixed one-shot command on each capture, then runs the staged recognizer when there is a usable face crop. The classroom demonstration was separate from the scheduling measurements. [Fixed and scene-gated policy definitions](../bench/release/runtime_config.json) · [Registered ID command in the dashboard](../FaceRecognition/control_center/registered_engine.py#L167-L185)
