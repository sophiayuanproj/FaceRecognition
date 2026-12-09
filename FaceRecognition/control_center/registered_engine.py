"""One opt-in physical USB owner for the registered face model, with bounded frame storage."""

import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone

from control_center.registered_protocol import decode_capture, initialize_mode


def open_transport(device):
    from mpremote.transport_serial import SerialTransport

    t = SerialTransport(device, timeout=10)
    try:
        t.serial.rts = False
        t.serial.dtr = True
        t.use_raw_paste = False
        t.enter_raw_repl(soft_reset=True)
        return t
    except BaseException:
        t.close()
        raise


class RegisteredCamera:
    def __init__(self, broker_getter, transport_factory=open_transport):
        self.broker_getter = broker_getter
        self.transport_factory = transport_factory
        self.lock = threading.RLock()
        self.worker = None
        self.cancel = threading.Event()
        self.viewer = None
        self.lease_expires = 0
        self.phase = "idle"
        self.error = None
        self.latest = None
        self.images = OrderedDict()
        self.completed = 0
        self.started = 0
        self.restored = None
        self.device = None
        self.profile = "registered"
        self.restarts = []
        self.planned_resets = 0

    def state(self, viewer=None):
        with self.lock:
            return {
                "phase": self.phase,
                "error": self.error,
                "latest": self.latest,
                "completed": self.completed,
                "profile": self.profile,
                "restarts": list(self.restarts),
                "planned_resets": self.planned_resets,
                "device": self.device,
                "owns_session": bool(viewer and viewer == self.viewer),
                "compact_reset_sent": self.restored,
            }

    def heartbeat(self, viewer):
        with self.lock:
            if self.viewer != viewer:
                raise PermissionError("This tab does not own the registered camera.")
            self.lease_expires = time.monotonic() + 30
            return self.state(viewer)

    def start(self, viewer, profile="registered"):
        if profile not in ("registered", "adaptive", "mirrored"):
            raise ValueError("Choose Registered ID or Adaptive ID.")
        with self.lock:
            if self.worker and self.worker.is_alive():
                if self.viewer == viewer:
                    if profile != self.profile:
                        raise RuntimeError("Stop the active camera before changing identity modes.")
                    return self.state(viewer)
                raise PermissionError("Another tab is using the registered camera.")
            broker = self.broker_getter()
            if not broker:
                raise RuntimeError("The physical serial broker is unavailable.")
            status = broker.status(viewer)
            auth = status.get("controller_authority") or {}
            if auth.get("owner_viewer_id") not in (None, viewer) and not auth.get("expired"):
                raise PermissionError("Another tab controls the body camera.")
            if status.get("connected") or status.get("serial_open"):
                if (status.get("applied_state") or {}).get("trial_active"):
                    raise RuntimeError(
                        "Finish the active measurement trial before changing camera modes."
                    )
                if broker.video_status().get("state") in {
                    "recording",
                    "starting",
                    "saving",
                    "stopping",
                }:
                    raise RuntimeError("Finish the current video before changing camera modes.")
                broker.disconnect()
            self.viewer = viewer
            self.profile = profile
            self.restarts = []
            self.planned_resets = 0
            self.cancel = threading.Event()
            self.phase, self.error, self.latest, self.restored = "connecting", None, None, None
            self.device = None
            self.images.clear()
            self.completed = 0
            self.started = time.monotonic()
            self.lease_expires = self.started + 30
            self.worker = threading.Thread(
                target=self._run, args=(broker,), name="registered-nicla-camera", daemon=True
            )
            self.worker.start()
            return self.state(viewer)

    def stop(self, viewer):
        with self.lock:
            if self.viewer and self.viewer != viewer:
                raise PermissionError("Another tab controls this session.")
            if self.worker and self.worker.is_alive():
                self.phase = "stopping"
                self.cancel.set()
            return self.state(viewer)

    def close(self):
        with self.lock:
            self.cancel.set()
            worker = self.worker
        if worker:
            worker.join(timeout=15)

    def image(self, key, asset):
        with self.lock:
            result = self.images.get(key)
            if result is None or asset not in ("frame", "crop"):
                raise KeyError("This camera frame has expired.")
            data = result[0 if asset == "frame" else 1]
            if data is None:
                raise KeyError("The detector did not produce a crop on this frame.")
            return data

    def _run(self, normal):
        from host.nicla_broker import NiclaBroker

        ownership = NiclaBroker(
            port=normal.requested_port,
            serial_number=normal.requested_serial_number,
            lock_path=normal.lock_path,
        )
        t = None
        try:
            desc = ownership.discover()
            ownership._acquire_port_lock(desc["serial_number"])
            with self.lock:
                self.device = desc["device"]
            t = self.transport_factory(desc["device"])
            try:
                initialize_mode(t, self.profile)
            except Exception as error:
                raise RuntimeError(
                    "The registered model package on this Nicla could not be verified. "
                    + str(error)[:260]
                ) from error
            previous_fault = False
            completed_in_vm = 0
            while not self.cancel.is_set():
                with self.lock:
                    if time.monotonic() >= self.lease_expires:
                        break
                    self.phase = "capturing"
                if self.profile == "adaptive" and completed_in_vm >= 5:
                    t.enter_raw_repl(soft_reset=True)
                    initialize_mode(t, self.profile)
                    completed_in_vm = 0
                    with self.lock:
                        self.planned_resets += 1
                frame_id = uuid.uuid4().hex
                begin = time.monotonic()
                if self.profile == "adaptive":
                    command = "wdt.feed();gc.collect();cascade_shot(%r);wdt.feed()" % frame_id
                else:
                    command = "wdt.feed();gc.collect();one_shot(%r,'F',True);wdt.feed()" % frame_id
                payload, err = t.exec_raw(command, timeout=45)
                if err:
                    if (
                        not previous_fault
                        and len(self.restarts) < 3
                        and (b"allocate tensors" in err or b"MemoryError" in err)
                    ):
                        with self.lock:
                            self.phase = "recovering"
                            self.restarts.append(
                                {"failed_frame": frame_id, "reason": "device_allocation_failure"}
                            )
                        t.enter_raw_repl(soft_reset=True)
                        initialize_mode(t, self.profile)
                        previous_fault = True
                        completed_in_vm = 0
                        continue
                    raise RuntimeError(err.decode(errors="replace").strip()[-360:])
                previous_fault = False
                completed_in_vm += 1
                row, frame, crop = decode_capture(payload, frame_id, self.profile)
                row["round_trip_ms"] = round((time.monotonic() - begin) * 1000, 1)
                row["utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                with self.lock:
                    self.completed += 1
                    row["number"] = self.completed
                    self.images[frame_id] = (frame, crop)
                    while len(self.images) > 3:
                        self.images.popitem(last=False)
                    self.latest = row
        except Exception as error:
            with self.lock:
                self.error = str(error)[:470]
        finally:
            if t is not None:
                try:
                    t.exec_raw_no_follow("import machine;machine.reset()")
                    with self.lock:
                        self.restored = True
                except Exception:
                    with self.lock:
                        self.restored = False
                finally:
                    try:
                        t.close()
                    except OSError:
                        pass
            ownership._release_port_lock()
            with self.lock:
                self.phase = "error" if self.error else "idle"
                self.viewer = None
