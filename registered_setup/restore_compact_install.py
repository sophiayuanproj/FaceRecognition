"""Revert the startup and release pointers of this kit's serial-bound compact installation."""

import argparse
import json
import sys
from pathlib import Path
from provision import APP, HERE, connect, put_new, reset, sha
from host.nicla_broker import NiclaBroker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial", required=True)
    p.add_argument("--backup-dir", required=True, type=Path)
    args = p.parse_args()
    root = args.backup_dir
    receipt = json.loads((root / "registered-setup-serial.json").read_text())
    if (
        receipt["serial"] != args.serial
        or receipt["release_root"] != "/flash/releases/dec05-portrait-balanced"
    ):
        raise ValueError("Backup belongs to a different installation")
    for name, key in [
        ("target-manifest.json", "target_manifest_sha256"),
        ("deployment-manifest.json", "deployment_manifest_sha256"),
    ]:
        if sha((root / name).read_bytes()) != receipt[key]:
            raise ValueError("Deployment receipt changed: " + name)
    target = json.loads((root / "target-manifest.json").read_text())["prior_target"]
    expected = json.loads((HERE / "compact-reference.json").read_text())["files"]
    sources = {}
    for n in ("main.py", "face_runtime.current", "face_runtime.current.prev"):
        meta = target[n]
        blob = (root / n).read_bytes() if meta.get("present") else None
        if blob is not None and (len(blob) != meta["bytes"] or sha(blob) != meta["sha256"]):
            raise ValueError("Backup file changed: " + n)
        sources[n] = blob
    owner = NiclaBroker(serial_number=args.serial)
    desc = owner.discover()
    owner._acquire_port_lock(desc["serial_number"])
    try:
        with connect(args.serial) as t:
            t.exec("wd=machine.WDT(timeout=30000);wd.feed()")
            before = sources["face_runtime.current"]
            allowed = {
                "main.py": {expected["boot.py"]},
                "face_runtime.current": {sha((receipt["release_root"] + "\n").encode())},
                "face_runtime.current.prev": {sha(before)} if before is not None else {None},
            }
            for n, b in sources.items():
                oldhash = sha(b) if b is not None else None
                allowed[n].add(oldhash)
                live = t.eval("file_digest(%r)" % ("/flash/" + n))
                held = t.eval("file_digest(%r)" % ("/flash/" + n + ".reggui.rollback"))
                if not (live in allowed[n] or live is None and held in allowed[n]):
                    raise ValueError("Unexpected live file " + n)
                if held is not None and held not in allowed[n]:
                    raise ValueError("Unrecognized recovery file " + n)
            for n in ("face_runtime.current.prev", "face_runtime.current", "main.py"):
                b = sources[n]
                expected_hash = sha(b) if b is not None else None
                dest = "/flash/" + n
                held = dest + ".reggui.rollback"
                tmp = dest + ".reggui.restore"
                live = t.eval("file_digest(%r)" % dest)
                if live == expected_hash:
                    continue
                if b is not None:
                    put_new(t, tmp, b)
                if live is not None:
                    if t.eval("file_digest(%r)" % held) is not None:
                        raise ValueError("Inspect an earlier recovery file before replacing " + n)
                    t.exec("os.rename(%r,%r);os.sync()" % (dest, held))
                if b is not None:
                    t.exec("os.rename(%r,%r);os.sync()" % (tmp, dest))
                if t.eval("file_digest(%r)" % dest) != expected_hash:
                    raise ValueError("Restore readback failed: " + n)
            print("Restored verified original compact-install startup and release pointers.")
            reset(t)
    finally:
        owner._release_port_lock()


if __name__ == "__main__":
    main()
