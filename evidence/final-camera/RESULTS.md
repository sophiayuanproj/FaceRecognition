# What the Nicla recognized

With its own camera, detector, crop and 18-stage integer recognizer, the Nicla correctly named **70/100 (70.0%)** enrolled portraits. It gave an enrolled name to **4/300 (1.3%)** unfamiliar portraits. Each denominator includes every scheduled exposure in that group, including detector misses.

| What the camera saw | Presented | Identity calls | Correct enrolled names | False names on outsiders or blanks | Wrong enrolled names | No face detected |
|---|---:|---:|---:|---:|---:|---:|
| Enrolled LFW portraits | 100 | 86 | 70 | 0 | 0 | 14 |
| Unfamiliar LFW portraits | 300 | 249 | 0 | 4 | 0 | 50 |
| Unfamiliar ChokePoint doorway scenes | 120 | 24 | 0 | 0 | 0 | 96 |
| Empty PASS scenes | 20 | 1 | 0 | 0 | 0 | 19 |

On a second test with one photograph each of **200 additional unfamiliar people**, the standard camera issued 8 false names. Mirroring each eligible camera crop and rescoring it on the same Nicla produced 2 false names. On the 50 enrolled repeats, the corresponding correct counts were 30 and 30. On the primary 100 enrolled photos, the mirrored option correctly named 72. In the dashboard, Registered ID uses the standard orientation and Mirrored ID applies the verified native flip. The live-camera check below uses the latter mode.

The project split audit found zero exact test photographs shared with enrollment, model fitting or threshold calibration. It also checked the unfamiliar test identities against those project roles. The registered recognizer uses a pretrained face representation. The records establish separation for the team’s data splits. Its upstream training identity list is a separate source of uncertainty.

The laptop displayed 540 different images in ten preassigned orders. The Nicla returned the native frame, detector outcome and identity result. Portraits represented five enrolled people and 30 other people. Doorway photographs represented 15 additional unfamiliar people. All 400 LFW portraits had also been scored digitally and 60 appeared in smaller optical pilot plans. The 340 other LFW photographs were new to this physical test. Distance and illumination varied through screen rendering. The results describe this camera, screen arrangement and roster.

Independent appearance checks confirmed all 400 portraits, all 20 empty scenes and 113 of 120 doorway images. Seven similar doorway exposures remained ambiguous and are included in the totals.

The identity stage took **3.15 s** at the median (360 invocations). Of 86 enrolled presentations that reached recognition, 70 received the right name. Native Haar acquisition missed 14 enrolled presentations before the recognizer could score them.

## Portrait size and lighting

| Rendered condition | Enrolled recognized | Stranger falsely named |
|---|---:|---:|
| Large | 15/16 (93.8%) | 1/50 (2.0%) |
| Medium | 11/16 (68.8%) | 1/50 (2.0%) |
| Small | 13/17 (76.5%) | 1/50 (2.0%) |
| Dim, large | 11/17 (64.7%) | 1/50 (2.0%) |
| Dim, medium | 11/17 (64.7%) | 0/50 (0.0%) |
| Dim, small | 9/17 (52.9%) | 0/50 (0.0%) |

Large, medium and small occupied 76%, 54% and 32% of the shorter display dimension. The dim condition applied a 55% brightness filter to the displayed image. The experiment varied apparent face size and displayed luminance. Physical distance and ambient illuminance were uncontrolled.

## The speed and recognition tradeoff

The following comparison holds the physical detector output and actual sensor crop constant. The registered model ran during optical acquisition. The compact model ran on the same Nicla from the exact signed sensor crops returned over USB. The adaptive row applies the frozen switching rule to those two outputs.

| Recognizer | Enrolled portraits named correctly | Unfamiliar portraits falsely named | Doorway scenes falsely named | Empty scenes falsely named |
|---|---:|---:|---:|---:|
| Compact | 39/100 (39.0%) | 16/300 (5.3%) | 0/120 (0.0%) | 0/20 (0.0%) |
| Registered | 70/100 (70.0%) | 4/300 (1.3%) | 0/120 (0.0%) | 0/20 (0.0%) |
| Compact with uncertainty-triggered review | 58/100 (58.0%) | 3/300 (1.0%) | 0/120 (0.0%) | 0/20 (0.0%) |

On identically scored camera inputs, the compact embedding alone took 15.8 ms at the median. The adaptive rule selected registered review 105/360 times, equivalent to 29.7% of the registered-only graph arithmetic. The registered model added 31 correct names across 100 enrolled exposures and improved the within-person result for each of the five enrolled people.

We also recaptured 50 evenly scheduled scenes and executed the switching rule directly on the board. The rule sent 15 crops through both models. This repeat tests implementation on already sampled sources.

## Isolating the recognizer

The Mac prepared the same frozen face crops for both devices. For the chip comparison, the Nicla computed each embedding and gallery decision itself. Host-to-chip disagreements count changes in either rejection or the returned name.

| On-board model | Correct enrolled | False accepts | Differences from desktop |
|---|---:|---:|---:|
| print-balanced09 | 78/100 (78.0%) | 30/300 (10.0%) | 4 |
| registered-staged-print | 98/100 (98.0%) | 6/300 (2.0%) | 3 |

The two paths used the very same 100 enrolled portraits. The stronger model identified 69 in both paths, 29 only from the supplied crop, and 1 only through the camera. The remaining 1 were missed both ways. The paired comparison includes changes from photographing the screen, localizing the face and choosing its crop.

## Independent people on the camera

A second frozen study added one photograph each of 200 unfamiliar people from outside every assigned LFW project role and the additional training manifest. The board gave 8 an enrolled name. It attempted identification for 159; the remainder did not reach recognition. The board correctly identified 30/50 separate repeat presentations of enrolled photos, each shown at a different size or brightness from its primary exposure. Those repeats use previously tested source photographs.

The frozen appearance check matched 240/250 sensor frames to the requested source. It left 10 unresolved and flagged 0 as different. The all-scheduled totals include all of them.

For the one-photo-per-person stranger challenge, the observed false-name fraction was 4.0% (descriptive 95% Wilson interval 2.0–7.7%). The interval describes sampling variation within this experiment. Performance in a moving wearable setup may differ.

A second source check compared camera features with all 251 display images. Its final tally, including the original confirmations, was 249/250 confirmed, with 1 unresolved. Source verification uses the returned camera pixels independently of recognition.

Restricting the stranger result to positively verified display images gives 8/199 false names. The board completed 249/250 on the first attempt. The retained retry log records a transient model allocation failure.

For the 50 enrolled photos shown twice, the board got 26 right both times, 14 only on the first presentation, 4 only on the changed presentation and 6 on neither. This compares two screen renderings of the same photo; estimating recognition per live encounter requires a sequence with known entry and exit times.

## How large was the face in the sensor frame?

A separate detector located exactly one face on 340/400 clean portrait sources. We projected each rectangle onto the actual sensor using the screen calibration. The widths below are estimates; they are more informative for this mount than guessing distance in meters.

| Estimated face width in 240 px camera frame | Enrolled correctly named | Acquired box overlapped the reference |
|---|---:|---:|
| <24 px | 12/19 (63.2%) | 44/74 (59.5%) |
| 24–39 px | 18/27 (66.7%) | 91/112 (81.2%) |
| 40–59 px | 31/39 (79.5%) | 129/144 (89.6%) |
| 60+ px | 1/1 (100.0%) | 10/10 (100.0%) |

Replaying the exact recorded sensor crop on desktop TensorFlow Lite returned the same name or rejection in 356/360 scored cases. 149 embeddings were byte-for-byte identical. The largest individual on-chip stage arena was 90,704 bytes. Per-stage memory and timing are in the numeric receipt.

## Video and electrical power

All four policies used the original 29-second video. Ten order seeds repeat the same content on a single physical setup. Matched positive episodes require the device box to intersect the expected face region. Repeats quantify policy scheduling on this workload.

| Policy | Frame observations | Detector calls | Identity calls | Quiet skips | Face-positive episodes matched | Median device cycle |
|---|---:|---:|---:|---:|---:|---:|
| capture-only | 840 | 0 | 0 | 0 | 0/40 | 63 ms |
| detector-only | 567 | 567 | 0 | 0 | 30/40 | 200 ms |
| fixed-small | 530 | 530 | 194 | 0 | 30/40 | 246 ms |
| scene-gated-small | 741 | 154 | 69 | 587 | 25/40 | 63 ms |

6 block attempt(s) failed the predetermined recording checks. Each affected block was repeated with all four policies. The aggregate uses the first complete qualifying attempt for each seed. Excluded recordings are retained in the original study’s recording directory.

The original Windows meter experiment measured **680.29 mW fixed** and **630.75 mW scene-gated**, a 7.28% reduction. Reintegrating its 40 raw traces reproduced a 49.54 mW paired difference. These electrical results apply to the original R19 workload and firmware. The newer USB trial records model calls and timing.

## Additional training and independent test data

Twenty compact training runs compared two methods across ten seeds each. The camera-matched training study used 6,294 derived training/development/calibration samples. Improvements in known acceptance came with more false names on held-out data. The original balanced compact model remains the fast option. The registered recognizer is the higher-accuracy option.

Two independent WIDER FACE challenges added 1,200 difficult scenes. A second detector pass recovered a few additional small faces, increased compute, and produced more wrong doorway boxes. QMUL-SurvFace added one held-out crop from each of 2,000 unfamiliar people. The registered model falsely accepted 4/2,000 (0.20%). That experiment starts from an existing face crop.

## Reproduction

Run `python3 tools/check_final_camera.py` from the repository root to verify the deployed bytes and reproduce the recognition and video totals. The [paired model decisions](paired-camera-decisions.csv), [orientation decisions](mirrored-camera-decisions.csv), [camera breakdown](camera-breakdown.csv) and [video blocks](video.json) are next to this report. Ground-truth labels stayed on the laptop during the primary optical test. Raw photographs and signed face tensors remain in the original private workspace.

## Operating threshold and repeatability

The default threshold of 0.637 gave 70 correct enrolled names and 4 false stranger names. The separately calibrated balanced threshold of 0.575, applied to the same scores, gave 76 and 7 respectively. All previously calibrated operating points are in camera-cutoffs.csv.

During the optional live adaptive rescan, two escalations initially encountered a tensor-allocation error. Their repeats used fresh frame IDs and a cleared runtime. All 50 scheduled scenes ultimately returned a decision. Use the first-attempt and recovered figures side by side for this operating mode.

## What changed when we tried to rescue detector misses?

A desktop YuNet second look on the exact camera frames raised correctly named enrolled portraits from 70/100 to 77/100, with 4/300 unfamiliar portraits falsely named. This measures a laptop-assisted alternative. A replay using the shipped small FOMO detector added 68 identification calls and the retrained FOMO detector added 34. Both yielded the original number of correct enrolled names.

## Alternative crops and extra inference

These experiments kept the detector output, the recorded camera frame and the decision threshold fixed. The desktop scored all crop alternatives. The ordinary desktop crop provides the numerical reference for this comparison.

| Crop strategy | Correct enrolled / 100 | False names / 300 unfamiliar portraits |
|---|---:|---:|
| Original crop | 70 | 4 |
| Geometry learned from doorway landmarks | 70 | 3 |
| Horizontally mirrored crop | 70 | 2 |
| Average original and mirrored embeddings | 69 | 2 |
| Two-view average only after a rejection | 71 | 4 |

The second-look policy requested 286 extra inference calls. These figures are exploratory host replays of previously measured camera inputs. The hardware result above remains the direct estimate for the installed model.

Two previously calibrated operating thresholds and the horizontal-mirror option were fixed before reading the second cohort’s recognition results. The following alternatives run on the laptop using the exact crops returned by the Nicla.

| New-cohort rule | Correct enrolled repeats / 50 | Unknown people falsely named / 200 |
|---|---:|---:|
| Installed rule on device | 30 | 8 |
| Original crop, standard threshold | 31 | 7 |
| Mirrored crop, standard threshold | 30 | 2 |
| Original crop, lower threshold | 33 | 9 |
| Mirrored crop, lower threshold | 33 | 6 |

Applying the lower cutoff directly to the similarity scores emitted by the Nicla gave 32/50 correct enrolled names and 11/200 unfamiliar people falsely named. The default cutoff reproduced 250/250 device decisions. At the lower cutoff, 0 scores were indistinguishable from the cutoff at wire precision; see the operating-point receipt for any affected cases.

## Learned model switching

The controller chosen on development data correctly named 66/100 enrolled photographs, assigned 10 false names across all 440 outsider or empty exposures, and escalated 130/360 eligible crops on the paired device outputs. This is a locked host replay. The installed adaptive mode uses the original fixed rule.

## Mirroring before a single on-board identification

The Nicla rescored the exact recorded sensor crops with the tested left-right transformation. Each exposure retained its original acquisition and quality gates. The 50 additional enrolled photos repeat primary photos under new rendering. The 200 additional unfamiliar people are independent of the original enrolled and unfamiliar project roles.

| Photo set | On-board rule | Correct enrolled names | Enrolled photos given the wrong name | Unfamiliar portraits falsely named |
|---|---|---:|---:|---:|
| Primary | Standard crop | 70/100 (70.0%) | 0 | 4/300 (1.3%) |
| Primary | Mirrored crop | 72/100 (72.0%) | 0 | 2/300 (0.7%) |
| Primary | Mirrored crop, lower cutoff replay | 74/100 (74.0%) | 0 | 7/300 (2.3%) |
| Additional | Standard crop | 30/50 (60.0%) | 0 | 8/200 (4.0%) |
| Additional | Mirrored crop | 30/50 (60.0%) | 0 | 2/200 (1.0%) |
| Additional | Mirrored crop, lower cutoff replay | 31/50 (62.0%) | 1 | 7/200 (3.5%) |

All 558 eligible mirrored sensor inputs ran through the registered model on the MCU. The follow-up live implementation check then used the Nicla’s camera, mirrored its own crop in memory, executed one identity pass and verified the direction by undoing the mirror and checking the native checksum. Across 20 repeated optical presentations, 15 reached the model. The native flip itself took 18.77 ms at the median. Choose **Mirrored ID** in the dashboard or use the [portable camera command](../../registered_setup/README.md) to run this implementation. **Registered ID** selects the standard orientation.

In the live check, 8/10 enrolled repeats were named correctly and 0/10 stranger repeats received a name. Independent matching of the sensor photographs confirmed 19/20 requested display targets. These are repeat implementation checks on previously seen photographs. Running the portable command separately on the Bush alignment portrait returned Bush on 3/3 captures. The ordinary dashboard then produced a frame with its original firmware and configuration hashes.

The tensor replay recorded 8 failed attempt(s) across 8 sources. 8 reported a model allocation failure. Each affected input was retried from its saved checksum. The table counts the first verified final decision per exposure.
