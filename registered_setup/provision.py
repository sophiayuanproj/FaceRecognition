"""Back up, merge, install and verify the 18-stage image on one identified OpenMV Nicla Vision."""

import argparse
import ctypes
import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
APP = HERE.parent / "FaceRecognition"
sys.path[:0] = [str(APP), str(HERE / "tools")]
from build_probe_romfs import unpack

SIZE = 4194304
MAINT = b"print('Registered ID maintenance: waiting for verified USB restore')\n"
REMOTE = "/flash/staged112"


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def save_json(path, row):
    tmp = path.with_name(path.name + ".writing")
    tmp.write_text(json.dumps(row, indent=2) + "\n")
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text())


def new_file(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Conflicting existing local file: " + str(path))
    else:
        path.write_bytes(data)


def checked_assets(kind):
    manifest = load_json(HERE / "manifest.json")[kind]
    files = {}
    for n, h in manifest.items():
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", n):
            raise ValueError("Invalid bundled asset name")
        blob = (HERE / kind / n).read_bytes()
        if sha(blob) != h:
            raise ValueError("Bundle checksum changed: " + n)
        files[n] = blob
    return files


def make_plan(work):
    backup = load_json(work / "backup.json")
    original = (work / "original.rom").read_bytes()
    if len(original) != SIZE or sha(original) != backup["rom_sha256"]:
        raise ValueError("Original partition backup failed validation")
    entries = unpack(original)
    expected = dict(entries)
    rom = checked_assets("rom")
    helpers = checked_assets("helpers")
    stages = [json.loads(line)[0] for line in helpers["schedule.jsonl"].decode().splitlines()]
    order = ["haarcascade_frontalface.cascade", *stages]
    if len(stages) != 18 or len(set(order)) != len(rom) or set(order) != set(rom):
        raise ValueError("ROM and registered schedule disagree")
    for name in order:
        data = rom[name]
        if name in expected and expected[name] != data:
            raise ValueError("A different file already uses " + name + " in this board ROM")
        expected[name] = data
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        assets = tmp / "assets"
        assets.mkdir()
        items = []
        for name, data in expected.items():
            part = assets / name
            part.write_bytes(data)
            items.append(dict(type="bin", path=str(part), alignment=16))
        config = tmp / "config.json"
        save_json(config, {"0": {"size": hex(SIZE), "entries": items}})
        out = tmp / "out"
        out.mkdir()
        subprocess.run(
            [
                sys.executable,
                str(HERE / "tools/openmv/mkromfs.py"),
                "--config",
                str(config),
                "--top-dir",
                str(tmp),
                "--out-dir",
                str(out),
                "--build-dir",
                str(tmp / "build"),
                "-j",
                "1",
            ],
            check=True,
        )
        image = (out / "romfs0.img").read_bytes()
    if len(image) > SIZE or unpack(image) != expected:
        raise ValueError("Merged layout verification failed")
    new_file(work / "merged.rom", image)
    result = {
        "serial": backup["serial"],
        "original_sha256": sha(original),
        "image_sha256": sha(image),
        "image_bytes": len(image),
        "preserved_files": {k: sha(v) for k, v in entries.items()},
        "required_files": {k: sha(v) for k, v in checked_assets("rom").items()},
    }
    save_json(work / "plan.json", result)
    return result


BOOTSTRAP = """
import os, sys, json, gc, pyb, vfs, hashlib, binascii, machine
dev=vfs.rom_ioctl(2,0)
def file_digest(path):
    try:f=open(path,'rb')
    except OSError as e:
        if e.args[0]==2:return None
        raise
    h=hashlib.sha256()
    with f:
        while True:
            b=f.read(4096)
            if not b:break
            h.update(b)
    return binascii.hexlify(h.digest()).decode()
def rom_hash(length):
    h=hashlib.sha256()
    for i in range(0,length,16384): h.update(dev[i:min(length,i+16384)])
    return binascii.hexlify(h.digest()).decode()
"""


def port_for(serial):
    from host.nicla_broker import NiclaBroker

    return NiclaBroker(serial_number=serial).discover()


def reset(t):
    t.exec_raw_no_follow("import machine;machine.reset()")


def reconnect(serial):
    time.sleep(2.5)
    until = time.monotonic() + 18
    while True:
        try:
            return port_for(serial)
        except Exception:
            if time.monotonic() >= until:
                raise
            time.sleep(0.35)


@contextlib.contextmanager
def connect(serial):
    from control_center.registered_engine import open_transport

    port = port_for(serial)
    t = open_transport(port["device"])
    try:
        t.exec(BOOTSTRAP)
        if (
            t.eval("len(dev)") != SIZE
            or "Nicla Vision" not in t.eval("os.uname()[-1]")
            or t.eval("sys.implementation._mpy & 255") != 6
        ):
            raise ValueError("Expected an OpenMV Nicla Vision, native MPY v6 and a 4 MiB ROMFS")
        yield t
    finally:
        t.close()


def read_file(t, path):
    h = t.eval("file_digest(%r)" % path)
    if h is None:
        return None
    n = t.eval("os.stat(%r)[6]" % path)
    chunks = []
    for i in range(0, n, 6144):
        expr = (
            "with open(%r,'rb') as f:\n f.seek(%d);print(binascii.b2a_base64(f.read(6144)).decode().strip())"
            % (path, i)
        )
        chunks.append(base64.b64decode(t.exec(expr).strip(), validate=True))
    result = b"".join(chunks)
    if len(result) != n or sha(result) != h:
        raise ValueError("Cannot verify " + path)
    return result


def raw_backup(t):
    blocks = []
    for i in range(0, SIZE, 12288):
        t.exec("wd.feed()")
        line = t.exec(
            "print(binascii.b2a_base64(dev[%d:%d]).decode().strip())" % (i, min(SIZE, i + 12288))
        )
        blocks.append(base64.b64decode(line.strip(), validate=True))
    blob = b"".join(blocks)
    if len(blob) != SIZE or sha(blob) != t.eval("rom_hash(%d)" % SIZE):
        raise ValueError("ROM backup differs from device")
    return blob


def backup(serial, work):
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (work / "backup.json").exists():
        raise ValueError("Use a new private backup directory")
    with connect(serial) as t:
        t.exec("wd=machine.WDT(timeout=30000);wd.feed()")
        try:
            original = raw_backup(t)
            new_file(work / "original.rom", original)
            hooks = {}
            for n in ("boot.py", "main.py", "face_runtime.current", "face_runtime.current.prev"):
                data = read_file(t, "/flash/" + n)
                hooks[n] = None if data is None else sha(data)
                if data is not None:
                    new_file(work / n, data)
            boot = read_file(t, "/flash/boot.py")
            if boot not in (None, b"") and boot != (APP / "firmware/battery_usb_boot.py").read_bytes():
                if any(
                    line.strip() and not line.strip().startswith(b"#") for line in boot.splitlines()
                ):
                    raise ValueError(
                        "Preserve custom boot.py; this installer cannot validate its watchdog behavior"
                    )
            t.exec("import ml,csi,image")
            receipt = dict(
                serial=serial,
                rom_sha256=sha(original),
                startup_files=hooks,
                machine=t.eval("os.uname()[-1]"),
                usb_mode=t.eval("pyb.usb_mode()"),
                native_mpy=t.eval("sys.implementation._mpy"),
            )
            save_json(work / "backup.json", receipt)
            return receipt
        finally:
            reset(t)


def put_new(t, path, data):
    expected = sha(data)
    old = t.eval("file_digest(%r)" % path)
    if old == expected:
        return
    if old is not None:
        raise ValueError("Different file present: " + path)
    temp = path + ".regtmp"
    partial = read_file(t, temp)
    if partial is not None and not data.startswith(partial):
        raise ValueError("Unrelated data in temporary file: " + temp)
    offset = len(partial or b"")
    t.exec("f=open(%r,%r)" % (temp, "ab" if partial is not None else "wb"))
    for i in range(offset, len(data), 3072):
        block = data[i : i + 3072]
        if t.eval("f.write(binascii.a2b_base64(%r))" % base64.b64encode(block)) != len(block):
            raise IOError("Short file write " + path)
    t.exec("f.flush();f.close();os.sync()")
    if t.eval("file_digest(%r)" % temp) != expected:
        raise ValueError("Staging file hash mismatch")
    t.exec("os.rename(%r,%r);os.sync()" % (temp, path))
    if t.eval("file_digest(%r)" % path) != expected:
        raise ValueError("Installed file hash mismatch")


def enter_maintenance(serial, work):
    receipt = load_json(work / "backup.json")
    known_hook = (APP / "firmware/battery_usb_boot.py").read_bytes()
    with connect(serial) as t:
        if t.eval("file_digest('/flash/boot.py')") != sha(known_hook) or t.eval(
            "pyb.usb_mode()"
        ) not in ("VCP", "CDC"):
            raise ValueError(
                "Install the packaged CDC-only startup hook and reconnect before ROM work. See the factory-board instructions in registered_setup/README.md."
            )
        live = t.eval("file_digest('/flash/main.py')")
        prev = t.eval("file_digest('/flash/reggui.main.saved')")
        expected = receipt["startup_files"]["main.py"]
        if live == sha(MAINT):
            if prev != expected:
                raise ValueError("Unrecognized maintenance backup")
        elif live == expected and prev is None or live is None and prev == expected:
            put_new(t, "/flash/reggui.maintenance", MAINT)
            if live is not None:
                t.exec("os.rename('/flash/main.py','/flash/reggui.main.saved');os.sync()")
            if t.eval("file_digest('/flash/reggui.main.saved')") != expected:
                raise ValueError("Saved startup differs")
            t.exec("os.rename('/flash/reggui.maintenance','/flash/main.py');os.sync()")
        else:
            raise ValueError("The current startup differs from the saved before-state")
        if t.eval("file_digest('/flash/main.py')") != sha(MAINT):
            raise ValueError("Maintenance loader verification failed")
        reset(t)
    reconnect(serial)


def leave_maintenance(serial, work):
    expected = load_json(work / "backup.json")["startup_files"]["main.py"]
    with connect(serial) as t:
        live = t.eval("file_digest('/flash/main.py')")
        prev = t.eval("file_digest('/flash/reggui.main.saved')")
        if live == sha(MAINT) and prev == expected:
            t.exec("os.remove('/flash/main.py');os.sync()")
            live = None
        if live is None and expected is not None and prev == expected:
            t.exec("os.rename('/flash/reggui.main.saved','/flash/main.py');os.sync()")
        elif not (live == expected and prev is None):
            raise ValueError("Refusing to replace an unrecognized startup file")
        if t.eval("file_digest('/flash/main.py')") != expected:
            raise ValueError("Startup restore verification failed")
        reset(t)
    reconnect(serial)


def write_image(t, data):
    t.exec("try:\n vfs.umount('/rom')\nexcept OSError:pass\ngc.collect()")
    result, err = t.exec_raw("print(vfs.rom_ioctl(3,0,%d))" % len(data), timeout=100)
    if err:
        raise RuntimeError(err.decode(errors="replace"))
    size = int(result.strip())
    chunk = max(8192, size)
    if not 0 < size <= 16384 or chunk % size:
        raise ValueError("Unrecognized ROM driver block size")
    for i in range(0, len(data), chunk):
        piece = data[i : i + chunk]
        piece += bytes(chunk - len(piece))
        t.exec(
            "block=binascii.a2b_base64(%r);vfs.rom_ioctl(4,0,%d,block)" % (base64.b64encode(piece), i)
        )
        if i % (32 * chunk) == 0:
            print(i, "/", len(data), flush=True)
    t.exec("vfs.rom_ioctl(5,0);dev=vfs.rom_ioctl(2,0)")
    if t.eval("rom_hash(%d)" % len(data)) != sha(data):
        raise ValueError("ROM readback hash mismatch")
    t.exec("vfs.mount(vfs.VfsRom(dev),'/rom')")


def preflight_helpers(t, files):
    t.exec(
        "try:\n listing=os.listdir(%r)\nexcept OSError as err:\n if err.args[0]!=2:raise\n listing=[]"
        % REMOTE
    )
    listing = t.eval("listing")
    missing = 0
    for name in listing:
        if name.endswith(".regtmp") and name[:-7] not in files:
            raise ValueError("Unrelated temporary helper: " + name)
    stats = t.eval("os.statvfs('/flash')")
    block = stats[0] or stats[1]
    for name, data in files.items():
        path = REMOTE + "/" + name
        old = t.eval("file_digest(%r)" % path)
        if old not in (None, sha(data)):
            raise ValueError("Conflicting helper: " + name)
        partial = read_file(t, path + ".regtmp")
        if partial is not None and not data.startswith(partial):
            raise ValueError("Unrelated helper staging bytes: " + name)
        if old is None:
            missing += ((len(data) + block - 1) // block) * block
    if missing + 4 * block > stats[4] * block:
        raise ValueError("Insufficient local flash for verified helpers and recovery files")


def install_hooks(t, files):
    preflight_helpers(t, files)
    t.exec("try:\n os.mkdir(%r)\nexcept OSError as err:\n if err.args[0]!=17:raise" % REMOTE)
    for name, data in files.items():
        put_new(t, REMOTE + "/" + name, data)


def golden(t):
    helpers = checked_assets("helpers")
    for name, blob in helpers.items():
        if t.eval("file_digest(%r)" % (REMOTE + "/" + name)) != sha(blob):
            raise ValueError("Fixture helper differs: " + name)
    for name, blob in checked_assets("rom").items():
        if t.eval("file_digest(%r)" % ("/rom/" + name)) != sha(blob):
            raise ValueError("Registered ROM asset differs: " + name)
    expected = json.loads(helpers["fixture-arm-expected.json"])
    stages = expected["stages"]
    schedule = [json.loads(line)[0] for line in helpers["schedule.jsonl"].decode().splitlines()]
    if len(stages) != 18 or [r["stage"] for r in stages] != schedule:
        raise ValueError("Invalid ARM stage reference")
    t.exec(
        "import sys;sys.path.insert(0,'/flash/staged112');from machine import WDT;wd=WDT(timeout=30000);wd.feed();import board_probe"
    )
    out, err = t.exec_raw("board_probe.run_probe()", timeout=30)
    if err:
        raise RuntimeError(err.decode(errors="replace"))
    rows = [json.loads(line) for line in out.decode().splitlines() if line.startswith("{")]
    observed = [(r["stage"], r["bytes"], r["sha256"]) for r in rows if r.get("event") == "stage_result"]
    if observed != [(r["stage"], r["bytes"], r["sha256"]) for r in stages]:
        raise ValueError("Physical intermediate output differs from ARM")
    if observed[-1][2] != expected["direct_sha256"] or not any(
        r.get("event") == "target_kernel_fixture_passed" for r in rows
    ):
        raise ValueError("Native direct-kernel output parity failed")
    return rows


def install_or_restore(serial, work, restore):
    plan = load_json(work / "plan.json")
    receipt = load_json(work / "backup.json")
    source = (work / "original.rom").read_bytes()
    image = (work / "merged.rom").read_bytes()
    if (
        receipt["serial"] != serial
        or plan["serial"] != serial
        or plan["original_sha256"] != sha(source)
        or receipt["rom_sha256"] != sha(source)
        or sha(image) != plan["image_sha256"]
    ):
        raise ValueError("Target or locally verified recovery files changed")
    files = checked_assets("helpers")
    rom = checked_assets("rom")
    expected = dict(unpack(source))
    expected.update(rom)
    if unpack(image) != expected or len(source) != SIZE:
        raise ValueError("Merged image failed local semantic check")
    with connect(serial) as t:
        original = t.eval("rom_hash(%d)" % SIZE) == sha(source)
        updated = t.eval("rom_hash(%d)" % len(image)) == sha(image)
        if not restore:
            preflight_helpers(t, files)
        intent = load_json(work / "write-intent.json") if (work / "write-intent.json").exists() else {}
        resume = (intent.get("serial"), intent.get("image_sha256"), intent.get("original_sha256")) == (
            serial,
            sha(image),
            sha(source),
        )
        resume = (
            resume
            and intent.get("action") in ("install", "restore")
            and intent.get("bytes") == len(image)
            and intent.get("partition_bytes") == SIZE
        )
        if not original and not updated and not resume:
            raise ValueError("Current device differs from backup and candidate")
        if not original and not updated and resume:
            # A partial write is recognized only if each 4 KiB page is a backed-up,
            # erased, new or final-block padded page. A different firmware refuses.
            lines = (
                t.exec(
                    "for i in range(0,len(dev),4096): print(binascii.hexlify(hashlib.sha256(dev[i:i+4096]).digest()).decode())"
                )
                .decode()
                .splitlines()
            )
            zero = bytes(4096)
            ff = b"\xff" * 4096
            if len(lines) != SIZE // 4096:
                raise ValueError("Incomplete live page audit")
            for i, digest in enumerate(lines):
                off = i * 4096
                stem = image[off : off + 4096]
                allowed = {sha(source[off : off + 4096]), sha(ff)}
                if stem:
                    allowed.update((sha(stem.ljust(4096, b"\0")), sha(stem.ljust(4096, b"\xff"))))
                if len(image) <= off < ((len(image) + 8191) // 8192) * 8192:
                    allowed.add(sha(zero))
                if digest not in allowed:
                    raise ValueError("Foreign data at ROM page " + str(i))
    enter_maintenance(serial, work)
    try:
        with connect(serial) as t:
            if (restore and not original) or (not restore and not updated):
                save_json(
                    work / "write-intent.json",
                    dict(
                        serial=serial,
                        action="restore" if restore else "install",
                        image_sha256=sha(image),
                        original_sha256=sha(source),
                        bytes=len(image),
                        partition_bytes=SIZE,
                    ),
                )
                write_image(t, source if restore else image)
            if restore:
                if t.eval("rom_hash(%d)" % SIZE) != sha(source):
                    raise ValueError("Restored ROM verification failed")
            else:
                for name, data in rom.items():
                    if t.eval("file_digest(%r)" % ("/rom/" + name)) != sha(data):
                        raise ValueError("Mounted file readback mismatch: " + name)
                install_hooks(t, files)
                save_json(work / "target-fixture.json", golden(t))
        save_json(
            work / ("rom-restored.json" if restore else "installed.json"),
            dict(serial=serial, verified=True, sha256=sha(source if restore else image)),
        )
    except Exception:
        print(
            "Recovery loader retained. Re-run the same install, or use restore-rom with this backup.",
            file=sys.stderr,
        )
        raise
    leave_maintenance(serial, work)


def no_mounted_disk():
    paths = []
    if sys.platform == "darwin":
        paths = list(Path("/Volumes").iterdir())
    elif os.name == "nt":
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        paths = [
            Path(chr(65 + i) + ":/")
            for i in range(26)
            if mask & (1 << i) and ctypes.windll.kernel32.GetDriveTypeW(chr(65 + i) + ":/") in (2, 3)
        ]
    elif Path("/proc/mounts").exists():
        paths = [
            Path(line.split()[1].replace("\\040", " "))
            for line in Path("/proc/mounts").read_text().splitlines()
            if len(line.split()) > 2 and line.split()[2] in ("msdos", "vfat", "exfat")
        ]
    for path in paths:
        if (path / ".openmv_disk").is_file():
            raise ValueError("Eject the OpenMV storage volume before serial writes: " + str(path))


def switch_vcp(serial, work, restore):
    no_mounted_disk()
    j = load_json(work / "backup.json")
    expected = j["startup_files"]["boot.py"]
    original = (work / "boot.py").read_bytes() if expected is not None else None
    if original is not None and sha(original) != expected:
        raise ValueError("Original USB hook backup changed")
    standard = (APP / "firmware/battery_usb_boot.py").read_bytes()
    known = sha(standard)
    if original not in (None, standard) and any(
        x.strip() and not x.strip().startswith(b"#") for x in original.splitlines()
    ):
        raise ValueError("Unrecognized custom USB startup")
    with connect(serial) as t:
        if t.eval("pyb.usb_mode()") is None:
            raise ValueError("Unrecognized current USB mode")
        current = t.eval("file_digest('/flash/boot.py')")
        prior = t.eval("file_digest('/flash/reggui.usb.saved')")
        if restore:
            if current == known and expected != known:
                if prior != expected:
                    raise ValueError("Original saved USB hook missing or changed")
                t.exec("os.remove('/flash/boot.py');os.sync()")
                current = None
            if current is None and expected is not None and prior == expected:
                t.exec("os.rename('/flash/reggui.usb.saved','/flash/boot.py');os.sync()")
            elif not (current == expected and prior is None):
                raise ValueError("Unexpected USB hook at recovery")
            if t.eval("file_digest('/flash/boot.py')") != expected:
                raise ValueError("USB startup readback mismatch")
        elif current != known:
            if not (current == expected and prior is None or current is None and prior == expected):
                raise ValueError("USB startup changed since backup")
            put_new(t, "/flash/reggui.usb.new", standard)
            if current is not None:
                t.exec("os.rename('/flash/boot.py','/flash/reggui.usb.saved');os.sync()")
            if t.eval("file_digest('/flash/reggui.usb.saved')") != expected:
                raise ValueError("Old USB hook was not saved")
            t.exec("os.rename('/flash/reggui.usb.new','/flash/boot.py');os.sync()")
        if not restore and t.eval("file_digest('/flash/boot.py')") != known:
            raise ValueError("VCP hook readback mismatch")
        reset(t)
    reconnect(serial)
    if not restore:
        with connect(serial) as t:
            try:
                if t.eval("pyb.usb_mode()") not in ("VCP", "CDC"):
                    raise ValueError("Firmware did not enter the required CDC-only mode")
            finally:
                reset(t)
    print("USB startup verified")


def confirmed_startup_restore(serial, work):
    backup = load_json(work / "backup.json")
    with connect(serial) as t:
        verified = t.eval("rom_hash(%d)" % SIZE) == backup["rom_sha256"]
        if (
            not verified
            and (work / "installed.json").exists()
            and (work / "target-fixture.json").exists()
        ):
            plan = load_json(work / "plan.json")
            installed = load_json(work / "installed.json")
            verified = (
                installed.get("serial") == serial
                and installed.get("sha256") == plan["image_sha256"]
                and t.eval("rom_hash(%d)" % plan["image_bytes"]) == plan["image_sha256"]
            )
        if not verified:
            raise ValueError("Recover the ROM first with restore-rom")
    leave_maintenance(serial, work)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action",
        choices=[
            "list",
            "backup",
            "plan",
            "install",
            "verify",
            "restore-rom",
            "restore-startup",
            "enable-vcp",
            "restore-vcp",
        ],
    )
    ap.add_argument("--serial")
    ap.add_argument("--work", type=Path)
    args = ap.parse_args()
    if args.action == "list":
        from serial.tools import list_ports

        print(
            json.dumps(
                [
                    {"port": p.device, "serial": p.serial_number, "product": p.product}
                    for p in list_ports.comports()
                    if (p.vid, p.pid) == (0x2341, 0x045F)
                ],
                indent=2,
            )
        )
        return
    if args.action == "plan":
        if not args.work:
            ap.error("plan needs --work")
        print(json.dumps(make_plan(args.work), indent=2))
        return
    if not args.serial or (not args.work and args.action != "verify"):
        ap.error("physical actions need --serial and a private --work directory (except verify)")
    if (
        args.action in ("restore-startup", "restore-rom", "install", "enable-vcp", "restore-vcp")
        and load_json(args.work / "backup.json")["serial"] != args.serial
    ):
        raise ValueError("Backup belongs to another Nicla")
    from host.nicla_broker import NiclaBroker

    owner = NiclaBroker(serial_number=args.serial)
    desc = owner.discover()
    owner._acquire_port_lock(desc["serial_number"])
    try:
        if args.action == "backup":
            print(json.dumps(backup(args.serial, args.work), indent=2))
        elif args.action == "verify":
            with connect(args.serial) as t:
                try:
                    print(json.dumps(golden(t), indent=2))
                finally:
                    reset(t)
        elif args.action == "restore-startup":
            confirmed_startup_restore(args.serial, args.work)
        elif args.action in ("enable-vcp", "restore-vcp"):
            switch_vcp(args.serial, args.work, args.action == "restore-vcp")
        else:
            install_or_restore(args.serial, args.work, args.action == "restore-rom")
    finally:
        owner._release_port_lock()


if __name__ == "__main__":
    main()
