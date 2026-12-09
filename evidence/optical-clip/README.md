# Watch or rebuild the 29-second power-test clip

[Open or download the original WebM](https://raw.githubusercontent.com/sophiayuanproj/FaceRecognition/main/work/project-research-v5/bench/live-pipeline-20261110/conditions/power/power-bodycam-v1.webm) · [Scene boundaries and face boxes](../../work/project-research-v5/bench/live-pipeline-20261110/conditions/power/VIDEO_MANIFEST.json) · [How the meter runs were scored](../power-methods.md)

The Nicla photographed a monitor playing this clip. It contains 580 frames at 20 frames/s. A face is labeled during frames 80–159, 240–299, 300–359 and 420–499 inclusive. That is **280/580 frames**, or **14/29 seconds (48.3%)**. The two adjacent hallway intervals zoom in on one photograph. The lane and night-lamp stills provide the empty scenes. The player’s display size, angle and opacity are recorded in the manifest.

## Rebuild from the source photographs

The measured WebM is already in the repository. These optional instructions build a separate copy from the original source images and compare the decoded pixels against that WebM. Use the downloaded original whenever you need the exact historical file, SHA-256 `23c85e1af1e8554002e5ad3ecd9136f16e13ed97eb767996222361e8a2a926bf`. WebM container metadata can change the file digest across encodes.

1. Obtain the [WIDER FACE validation archive](https://shuoyang1213.me/WIDERFACE/) under its research terms and extract `WIDER_val/images`. The renderer reads one image each from the Waiter/Waitress, Tennis and Funeral directories. The [source list](sources.json) gives exact paths, source hashes and original face boxes.
2. Save these two PASS photographs in one folder under their original filenames. [Overcast lane by Creative Wiltshire](https://multimedia-commons.s3-us-west-2.amazonaws.com/data/images/bc3/0b6/bc30b627882ea71ada8311934e67add5.jpg) (`bc30b627882ea71ada8311934e67add5.jpg`) and [night lamp by Ted & Dani](https://multimedia-commons.s3-us-west-2.amazonaws.com/data/images/f7e/91f/f7e91fd26b6ff3a5c7a15ec7e6b533e.jpg) (`f7e91fd26b6ff3a5c7a15ec7e6b533e.jpg`) are credited under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The [PASS dataset](https://www.robots.ox.ac.uk/~vgg/data/pass/) indexes these originals.
3. In a dedicated Python 3.9 or 3.10 environment, run the following from the repository root. Supply the actual input directories and a new output filename.

```sh
python -m pip install "numpy==1.23.5" "Pillow==10.4.0" "opencv-python-headless==4.10.0.84"
python evidence/optical-clip/rebuild.py --wider "/path/to/WIDER_val/images" --pass-dir "/path/to/pass-photos" --output rebuilt-power.webm
```

The renderer checks all five source digests and all five prepared JPEG digests. It uses the published timing and bounding-box tracks for the hallway zoom and recreates the wet-lens blur. It compares all 580 decoded frames to the original before keeping the output. Those checks passed in the project environment. The command requires only the photographs and a computer with the listed dependencies. It never opens a camera or power meter.
