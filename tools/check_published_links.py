"""Check public study downloads, release receipts, and the two optical-control photos."""
import hashlib
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

from fetch_power_evidence import NAME as METER_NAME, SHA256 as METER_SHA, SIZE as METER_SIZE, URL as METER_URL


ROOT = Path(__file__).resolve().parents[1]
REPO = "sophiayuanproj/FaceRecognition"
SITE = "https://github.com/" + REPO
CAMERA = "final-camera-2026-12-05"
SUBMISSION = "final-submission-2026-12-05-r2"
RESEARCH_SOURCE = ("P04-recognition-research-source.zip", 4404048,
                   "2162d93d2dc864c752a5677dc9d715761607422497df74d65fdd37307e1662f9")
APPLICATION = ("P04-FaceRecognition-0.65.zip", 1845696,
               "299ec72420b07cb26067bbb245de60293372c1a483b32e8a0ecf852efe893333")
RESULTS = ("P04-Study-Results.zip", 19601688,
           "694eea1755588de2acea4cbf6fffc7fcbf31c864c8fe1e6123a9fb99161151d3")


def open_public(url, **headers):
    request = Request(url, headers={"User-Agent": "FaceRecognition-link-check", **headers})
    return urlopen(request, timeout=45)


def check_release(tag, expected):
    with open_public(f"{SITE}/releases/tag/{tag}") as page:
        if page.status != 200:
            raise ValueError(f"Release page returned HTTP {page.status}: {tag}")

    with open_public(f"https://api.github.com/repos/{REPO}/releases/tags/{tag}") as response:
        release = json.load(response)
    if release["draft"] or release["tag_name"] != tag:
        raise ValueError(f"Expected a published release for {tag}")
    assets = {asset["name"]: asset for asset in release["assets"]}
    for name, size, digest in expected:
        asset = assets[name]
        url = f"{SITE}/releases/download/{tag}/{name}"
        if (asset["state"] != "uploaded" or asset["browser_download_url"] != url or
                asset["size"] != size or asset["digest"] != "sha256:" + digest):
            raise ValueError(f"Release asset differs from the verified file: {tag}/{name}")
        # The API supplies the full upload digest. Probe the public download without
        # transferring the entire 1.19 GB training archive on every pull request.
        with open_public(url, Range="bytes=0-0") as response:
            if response.status not in (200, 206) or len(response.read(1)) != 1:
                raise ValueError(f"Empty or unavailable release download: {url}")
    print(f"{tag}: public page and {len(expected)} verified downloads")


def check_references(releases, training_url):
    valid = set()
    for tag, assets in releases.items():
        valid.add(f"{SITE}/releases/tag/{tag}")
        valid.update(f"{SITE}/releases/download/{tag}/{name}" for name, _, _ in assets)

    pattern = re.compile(re.escape(SITE) + r"/releases/(?:tag|download)/[^\s)\"'<>}#]+")
    references = {METER_URL, training_url}
    sources = (
        "README.md", "docs/index.html", "docs/report.html", "docs/assets/data/power-records/README.md",
        "evidence/README.md", "evidence/power-methods.md", "paper/README.md", "paper/analysis/README.md",
        "paper/main.tex", "research/final-campaign/README.md",
    )
    for path in sources:
        references.update(pattern.findall((ROOT / path).read_text(encoding="utf-8")))
    if unknown := references - valid:
        raise ValueError("Unverified release references: " + ", ".join(sorted(unknown)))
    print(f"{len(references)} distinct published release destinations referenced by the project")


def check_photos():
    manifest = json.loads((ROOT / "evidence/optical-clip/sources.json").read_text())
    photos = [entry for entry in manifest.values() if entry["collection"] == "PASS v3"]
    if len(photos) != 2:
        raise ValueError("Expected both PASS control photos")
    for photo in photos:
        with open_public(photo["source_url"]) as response:
            jpeg = response.read()
        if not jpeg.startswith(b"\xff\xd8\xff") or hashlib.sha256(jpeg).hexdigest() != photo["source_sha256"]:
            raise ValueError(f"PASS source image differs: {photo['filename']}")
        print(f"PASS photo verified: {photo['filename']}")


if __name__ == "__main__":
    training = json.loads((ROOT / "workflow/research-assets.json").read_text())
    releases = {
        training["tag"]: [(METER_NAME, METER_SIZE, METER_SHA),
                          (training["name"], training["bytes"], training["sha256"])],
        CAMERA: [RESEARCH_SOURCE, APPLICATION],
        SUBMISSION: [RESEARCH_SOURCE, APPLICATION, RESULTS],
    }
    check_references(releases, training["url"])
    for tag, assets in releases.items():
        check_release(tag, assets)
    check_photos()
