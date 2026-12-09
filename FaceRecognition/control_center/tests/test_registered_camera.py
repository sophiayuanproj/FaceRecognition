import base64
import hashlib
import io
import json
import random
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image
from control_center.registered_engine import RegisteredCamera
from control_center.registered_protocol import (
    ADAPTIVE_PROGRAM_SHA,
    REGISTERED_PROGRAM_SHA,
    COMPACT_ID,
    MODEL_ID,
    decode_capture,
    initialize_mode,
)

KEY = "1" * 32


def hashes(x):
    return hashlib.sha256(x).hexdigest()


def encode(frame, crop, row):
    lines = []
    for tag, value in (("P04_FRAME", frame), ("P04_CROP", crop)):
        for n in range(0, len(value), 768):
            block = base64.b64encode(value[n : n + 768]).decode()
            lines.append(f"{tag} {n} {block}")
    return ("\n".join(lines) + "\nP04_ROW " + json.dumps(row)).encode()


def fixture(seed=0, key=KEY, known=True):
    r = random.Random(seed)
    frame = r.randbytes(240 * 240)
    crop = r.randbytes(96 * 96) if known else b""
    row = dict(
        frame_id=key,
        frame_shape=[240, 240],
        frame_sha256=hashes(frame),
        policy_id="F",
        sample_kind="one_physical_camera_capture",
        status="KNOWN_IDENTITY" if known else "NO_FACE",
        identity_id="K01" if known else None,
        identity_inference_performed=known,
        face_count=int(known),
        capture_us=25000,
        detect_latency_us=50000,
    )
    if known:
        row.update(
            model_id=MODEL_ID,
            crop_u8_sha256=hashes(crop),
            crop_xywh=[24, 24, 90, 90],
            input_sha256=hashes(bytes(v ^ 128 for v in crop)),
            output_sha256=hashes(b"test fixture"),
            identity_elapsed_us=3100000,
            candidate_score=0.8,
        )
    return frame, crop, row


class RegisteredProtocolTests(unittest.TestCase):
    def test_mirrored_route_verifies_orientation_and_all_eighteen_stages(self):
        for seed in range(10):
            frame, crop, row = fixture(seed)
            original = b''.join(crop[offset:offset+96][::-1] for offset in range(0,len(crop),96))
            row.update(crop_orientation='horizontal_mirror', unmirrored_crop_sha256=hashes(original),
                       stage_records_model_arena_heap_elapsed_us=[{} for _ in range(18)])
            result, _, _ = decode_capture(encode(frame,crop,row), KEY, 'mirrored')
            self.assertEqual(result['route'], 'mirrored_registered')
            with self.assertRaises(ValueError):
                decode_capture(encode(frame,crop,{**row,'unmirrored_crop_sha256':hashes(crop)}), KEY, 'mirrored')
            with self.assertRaises(ValueError):
                decode_capture(encode(frame,crop,{**row,'stage_records_model_arena_heap_elapsed_us':[]}), KEY, 'mirrored')

    def test_adaptive_routes_use_one_physical_crop_and_correct_model(self):
        for seed in range(10):
            frame, crop, row = fixture(seed)
            compact = seed % 2 == 0
            row.update(
                route="compact_only" if compact else "compact_then_registered",
                model_id=COMPACT_ID if compact else MODEL_ID,
                small_input_sha256=row["input_sha256"],
                small_output_sha256=(
                    row["output_sha256"] if compact else hashes(b"small")
                ),
                cascade_elapsed_us=25000 if compact else 3100000,
            )
            result, _, _ = decode_capture(encode(frame, crop, row), KEY, "adaptive")
            self.assertEqual(result["route"], row["route"])
            self.assertEqual(
                result["timings_ms"]["identity"], row["cascade_elapsed_us"] / 1000
            )
            row["small_input_sha256"] = "f" * 64
            with self.assertRaises(ValueError):
                decode_capture(encode(frame, crop, row), KEY, "adaptive")

    def test_sends_exact_physically_exercised_camera_programs(self):
        for mode, expected in (
            ("registered", REGISTERED_PROGRAM_SHA),
            ("adaptive", ADAPTIVE_PROGRAM_SHA),
        ):
            with self.subTest(mode=mode):
                transport = Mock()
                transport.exec_raw.return_value = (b"", b"")
                initialize_mode(transport, mode)
                self.assertEqual(hashes(transport.exec_raw.call_args.args[0]), expected)
                self.assertTrue(transport.use_raw_paste)
                self.assertEqual(
                    [call[0] for call in transport.method_calls],
                    ["exec", "enter_raw_repl", "exec_raw"],
                )

    def test_native_pixels_and_model_input_ten_seeds(self):
        for seed in range(10):
            frame, crop, row = fixture(seed, known=seed % 2 == 0)
            result, f_png, c_png = decode_capture(encode(frame, crop, row), KEY)
            self.assertEqual(Image.open(io.BytesIO(f_png)).tobytes(), frame)
            if crop:
                self.assertEqual(Image.open(io.BytesIO(c_png)).tobytes(), crop)
                self.assertEqual(result["name"], "George W. Bush")
            else:
                self.assertIsNone(c_png)
                self.assertIsNone(result["name"])

    def test_modified_bindings_refused(self):
        frame, crop, row = fixture()
        for key, val in (
            ("frame_id", "2" * 32),
            ("frame_sha256", "bad"),
            ("crop_u8_sha256", "bad"),
            ("input_sha256", "bad"),
            ("output_sha256", "bad"),
            ("model_id", "earlier"),
            ("identity_id", "OTHER"),
            ("identity_inference_performed", False),
            ("frame_shape", [120, 120]),
            ("policy_id", "unknown"),
            ("sample_kind", "host"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                decode_capture(encode(frame, crop, {**row, key: val}), KEY)
        with self.assertRaises(ValueError):
            decode_capture(
                encode(frame, crop, row).replace(b"P04_FRAME 768", b"P04_FRAME 900", 1),
                KEY,
            )
        with self.assertRaises(ValueError):
            decode_capture(b"x" * 150001, KEY)

    def test_reject_never_labeled_as_a_person(self):
        frame, crop, row = fixture()
        row.update(status="OTHER", identity_id=None, candidate_identity_id="K01")
        result, _, _ = decode_capture(encode(frame, crop, row), KEY)
        self.assertIsNone(result["name"])
        self.assertTrue(result["identity_ran"])


class RegisteredWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.broker = Mock(
            requested_port=None,
            requested_serial_number=None,
            lock_path=Path(self.temp.name) / "lock",
        )
        self.broker.status.return_value = {
            "connected": True,
            "controller_authority": {"owner_viewer_id": "owner-tab"},
        }
        self.broker.video_status.return_value = {"state": "idle"}
        self.transport = Mock()
        self.engine = RegisteredCamera(lambda: self.broker, lambda p: self.transport)
        self.addCleanup(self.engine.close)
        self.descriptor = patch(
            "host.nicla_broker.NiclaBroker.discover",
            return_value={"device": "test-port", "serial_number": "test"},
        )
        self.descriptor.start()
        self.addCleanup(self.descriptor.stop)

    def test_exclusive_owner_frame_retrieval_and_reset(self):
        entered = threading.Event()
        go = threading.Event()

        def capture(command, timeout):
            if isinstance(command, bytes):
                return b"", b""
            entered.set()
            go.wait(2)
            key = command.split("'")[1]
            data = fixture(key=key)
            self.engine.cancel.set()
            return encode(*data), b""

        self.transport.exec_raw.side_effect = capture
        self.engine.start("owner-tab")
        self.assertTrue(entered.wait(2))
        with self.assertRaises(PermissionError):
            self.engine.start("second-tab")
        with self.assertRaises(PermissionError):
            self.engine.stop("second-tab")
        with self.assertRaises(PermissionError):
            self.engine.heartbeat("second-tab")
        self.engine.heartbeat("owner-tab")
        go.set()
        self.engine.close()
        state = self.engine.state("owner-tab")
        self.assertEqual(state["phase"], "idle")
        self.assertTrue(state["compact_reset_sent"])
        self.assertEqual(state["completed"], 1)
        self.assertTrue(
            self.engine.image(state["latest"]["frame_id"], "crop").startswith(
                b"\x89PNG"
            )
        )
        self.broker.disconnect.assert_called_once()
        self.transport.exec_raw_no_follow.assert_called_once()
        self.transport.close.assert_called_once()

    def test_failed_frame_is_recorded_and_fresh_frame_can_succeed(self):
        attempted = []

        def execute(command, timeout):
            if isinstance(command, bytes):
                return b"", b""
            key = command.split("'")[1]
            attempted.append(key)
            if len(attempted) == 1:
                return b"", b"ValueError: Failed to allocate tensors"
            self.engine.cancel.set()
            return encode(*fixture(key=key)), b""

        self.transport.exec_raw.side_effect = execute
        self.engine.start("owner-tab")
        self.engine.worker.join(3)
        state = self.engine.state("owner-tab")
        self.assertEqual(state["latest"]["frame_id"], attempted[1])
        self.assertNotEqual(attempted[0], attempted[1])
        self.assertEqual([x["failed_frame"] for x in state["restarts"]], [attempted[0]])
        self.assertEqual(state["completed"], 1)
        self.assertTrue(state["compact_reset_sent"])

    def test_repeated_tensor_failure_cannot_loop(self):
        def execute(command, timeout):
            if isinstance(command, bytes):
                return b"", b""
            return b"", b"MemoryError: 10000 bytes"

        self.transport.exec_raw.side_effect = execute
        self.engine.start("owner-tab")
        self.engine.worker.join(3)
        state = self.engine.state("owner-tab")
        self.assertEqual(state["phase"], "error")
        self.assertEqual(len(state["restarts"]), 1)
        self.assertEqual(state["completed"], 0)
        self.assertTrue(state["compact_reset_sent"])

    def test_adaptive_restarts_vm_after_five_completed_captures(self):
        seen = []

        def execute(command, timeout):
            if isinstance(command, bytes):
                return b"", b""
            key = command.split("'")[1]
            seen.append(key)
            if len(seen) == 6:
                self.engine.cancel.set()
            return encode(*fixture(key=key, known=False)), b""

        self.transport.exec_raw.side_effect = execute
        self.engine.start("owner-tab", "adaptive")
        self.engine.worker.join(3)
        state = self.engine.state("owner-tab")
        self.assertEqual(state["planned_resets"], 1)
        self.assertEqual(state["completed"], 6)
        self.assertEqual(len(set(seen)), 6)
        self.assertEqual(state["phase"], "idle")
        self.assertTrue(state["compact_reset_sent"])

    def test_changed_model_package_errors_and_restores_boot(self):
        self.transport.exec.side_effect = RuntimeError("registered_asset_hash:gallery")
        self.engine.start("owner-tab")
        self.engine.close()
        state = self.engine.state()
        self.assertEqual(state["phase"], "error")
        self.assertIn("could not be verified", state["error"])
        self.assertIsNone(state["latest"])
        self.assertTrue(state["compact_reset_sent"])

    def test_active_video_or_foreign_controller_preserved(self):
        with self.assertRaises(PermissionError):
            self.engine.start("different-tab")
        self.broker.video_status.return_value = {"state": "recording"}
        with self.assertRaises(RuntimeError):
            self.engine.start("owner-tab")
        self.broker.disconnect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
