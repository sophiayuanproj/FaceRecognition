import json
from http.client import HTTPConnection
from threading import Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock
from control_center.server import ControlCenterHTTPServer, make_handler


class RegisteredRouteTests(TestCase):
    def setUp(self):
        self.camera = Mock()
        self.camera.state.return_value = {"phase": "idle"}
        self.camera.start.return_value = {"phase": "connecting"}
        self.camera.image.return_value = b"test-image"
        app = SimpleNamespace(registered_camera=self.camera, stop_requested=False)
        self.server = ControlCenterHTTPServer(("127.0.0.1", 0), make_handler(app, {}))
        th = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        th.start()
        self.addCleanup(th.join, 2)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        c = HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
        try:
            c.request(method, path, body, headers or {})
            r = c.getresponse()
            return r.status, r.read(), r.getheader("Content-Type")
        finally:
            c.close()

    def test_page_and_read_are_passive(self):
        for path in ("/registered", "/registered.css", "/registered.js", "/api/v2/registered/state"):
            self.assertEqual(self.request("GET", path)[0], 200)
        code, payload, mime = self.request("GET", "/api/v2/registered/" + "f" * 32 + "/frame.png")
        self.assertEqual((code, payload, mime), (200, b"test-image", "image/png"))
        self.camera.start.assert_not_called()

    def test_mutating_requests_require_local_user_tab(self):
        path = "/api/v2/registered/start"
        viewer = "test-viewer"
        body = json.dumps({"viewer_id": viewer})
        headers = {"Content-Type": "application/json", "X-Viewer-ID": viewer}
        self.assertEqual(
            self.request("POST", path, body, {**headers, "Origin": "http://other.example"})[0], 403
        )
        self.assertEqual(
            self.request("POST", path, body, {**headers, "Content-Type": "text/plain"})[0], 415
        )
        self.assertEqual(self.request("POST", path, "{}", headers)[0], 403)
        self.assertEqual(self.request("POST", path, body, headers)[0], 200)
        self.camera.start.assert_called_once_with(viewer)
        self.camera.stop.side_effect = PermissionError("Another tab controls this session.")
        self.assertEqual(self.request("POST", "/api/v2/registered/stop", body, headers)[0], 403)
