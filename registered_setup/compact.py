"""Install the tested compact body-camera runtime or verify/reactivate its immutable release."""

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from provision import APP, HERE, connect, port_for, put_new, read_file, reset, sha

sys.path.insert(0, str(APP / "tools"))
DEFAULT = "dec05-portrait-balanced"
ROOT = "/flash/releases/" + DEFAULT


def one_shot_install(serial):
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    import deploy_nicla_runtime as dep

    dep.ROOT = HERE / "compact_profile"
    original = dep.invoke

    def bounded(port, *args, **kwargs):
        if (
            len(args) != 4
            or list(args[:2]) != ["fs", "cp"]
            or not str(args[3]).startswith(":" + ROOT + ".next/")
            or Path(args[2]).stat().st_size < 16384
        ):
            return original(port, *args, **kwargs)
        destination = str(args[3])[1:]
        data = Path(args[2]).read_bytes()
        with connect(serial) as t:
            t.exec("wd=machine.WDT(timeout=30000);wd.feed()")
            if t.eval("file_digest(%r)" % destination) is not None:
                raise ValueError("Unexpected staged path: " + destination)
            t.exec("f=open(%r,'wb')" % destination)
            for i in range(0, len(data), 3072):
                piece = data[i : i + 3072]
                if t.eval(
                    "wd.feed() or f.write(binascii.a2b_base64(%r))" % base64.b64encode(piece)
                ) != len(piece):
                    raise IOError("short write")
            t.exec("f.flush();f.close();os.sync();wd.feed()")
            if t.eval("file_digest(%r)" % destination) != sha(data):
                raise IOError("runtime staging readback failed")
        return subprocess.CompletedProcess(args, 0, "")

    dep.invoke = bounded
    sys.argv = [
        str(dep.__file__),
        "--port",
        port_for(serial)["device"],
        "--release-id",
        DEFAULT,
        "--detector-backend",
        "gray_haar_box",
        "--haar-distance-roi",
        "--haar-local-contrast",
        "--haar-walking-zoom",
        "--haar-responsive",
        "--haar-close-face",
        "--haar-fast-live",
        "--compact",
        "--enable-battery-sightings",
        "--keep-watchdog-fed",
    ]
    backups = dep.PROJECT / "work/project-finish-v4/deployments/backups"
    existing = set(backups.glob("*"))
    dep.main()
    created = [
        d for d in set(backups.glob("*")) - existing if (d / "deployment-manifest.json").is_file()
    ]
    if len(created) != 1:
        raise RuntimeError("Cannot identify the new checked deployment backup")
    dest = created[0]
    receipt = {
        "serial": serial,
        "release_root": ROOT,
        "target_manifest_sha256": sha((dest / "target-manifest.json").read_bytes()),
        "deployment_manifest_sha256": sha((dest / "deployment-manifest.json").read_bytes()),
    }
    (dest / "registered-setup-serial.json").write_text(json.dumps(receipt, indent=2) + "\n")


def activate(serial, verify_only):
    expected = json.loads((HERE / "compact-reference.json").read_text())
    with connect(serial) as t:
        t.exec("wd=machine.WDT(timeout=30000);wd.feed()")
        try:
            for name, digest in expected["files"].items():
                t.exec("wd.feed()")
                if t.eval("file_digest(%r)" % (ROOT + "/" + name)) != digest:
                    raise ValueError("Compact asset differs: " + name)
            if t.eval("file_digest('/flash/main.py')") != expected["files"]["boot.py"]:
                raise ValueError(
                    "Different startup hook. Use the checked installer or its own recovery backup."
                )
            canonical = "/flash/face_runtime.current"
            previous = read_file(t, canonical)
            before = previous.decode().strip() if previous is not None else None
            if not verify_only and before != ROOT:
                if before and (not before.startswith("/flash/releases/") or ".." in before.split("/")):
                    raise ValueError("Unexpected active release pointer")
                stage = canonical + ".reggui.next"
                put_new(t, stage, (ROOT + "\n").encode())
                if previous is not None:
                    archive = canonical + ".reggui." + sha(previous)[:16]
                    put_new(t, archive, previous)
                    if t.eval("file_digest(%r)" % canonical) != sha(previous):
                        raise ValueError("Release pointer changed during activation")
                    t.exec("os.remove(%r);os.sync()" % canonical)
                t.exec("os.rename(%r,%r);os.sync()" % (stage, canonical))
                if read_file(t, canonical) != (ROOT + "\n").encode():
                    raise ValueError("Compact pointer readback failed")
            print(
                json.dumps(
                    {
                        "compact_asset_files_verified": len(expected["files"]),
                        "previously_active": before,
                        "active": (read_file(t, canonical) or b"").decode().strip() or None,
                    },
                    indent=2,
                )
            )
        finally:
            reset(t)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["install", "verify", "activate"])
    p.add_argument("--serial", required=True)
    args = p.parse_args()
    from host.nicla_broker import NiclaBroker

    owner = NiclaBroker(serial_number=args.serial)
    desc = owner.discover()
    owner._acquire_port_lock(desc["serial_number"])
    try:
        if args.action == "install":
            one_shot_install(args.serial)
        else:
            activate(args.serial, args.action == "verify")
    finally:
        owner._release_port_lock()


if __name__ == "__main__":
    main()
