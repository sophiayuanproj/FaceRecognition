"""Locate original archives in public releases by their recorded name and size."""
import json
import urllib.request


RELEASES_API = "https://api.github.com/repos/sophiayuanproj/FaceRecognition/releases"
ARCHIVES = "https://github.com/sophiayuanproj/FaceRecognition/blob/main/evidence/archives.md"


def find_archive(name, size, sha256):
    """Return a candidate download URL. Callers must verify the downloaded bytes."""
    page = 1
    while True:
        url = f"{RELEASES_API}?per_page=100&page={page}"
        request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                       "User-Agent": "Nicla-research-assets"})
        with urllib.request.urlopen(request, timeout=60) as response:
            releases = json.load(response)
        for release in releases:
            for asset in release["assets"]:
                if (asset["name"] == name and asset["size"] == size
                        and asset["state"] == "uploaded"
                        and asset.get("digest") in (None, "", "sha256:" + sha256)):
                    return asset["browser_download_url"]
        if len(releases) < 100:
            raise FileNotFoundError(f"No matching public release asset for {name}. See {ARCHIVES}")
        page += 1
