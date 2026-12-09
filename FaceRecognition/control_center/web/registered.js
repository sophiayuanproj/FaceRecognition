(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const viewer = sessionStorage.getItem("niclaOperatorTab") || crypto.randomUUID();
  sessionStorage.setItem("niclaOperatorTab", viewer);
  let state = {}, frameId = null, actionPending = false, pollPending = false, heartbeatAt = 0;
  const busy = () => ["connecting", "capturing", "recovering", "stopping"].includes(state.phase);
  const ms = n => Number.isFinite(n) ? (n >= 1000 ? (n / 1000).toFixed(2) + " s" : Math.round(n) + " ms") : "—";
  function message(text, error = false) {
    el("message").textContent = text;
    el("message").dataset.error = error;
  }
  async function request(name, post = false) {
    const options = { cache: "no-store", headers: { "X-Viewer-ID": viewer } };
    if (post) {
      options.method = "POST";
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(name === "start" ? {viewer_id:viewer, profile:el("profile").value} : {viewer_id:viewer});
    }
    const response = await fetch("/api/v2/registered/" + name, options);
    const value = await response.json();
    if (!response.ok) throw Error(value.error || "The dashboard could not complete the request.");
    return value;
  }
  function render(s) {
    state = s;
    const own = !!s.owns_session;
    el("profile").disabled = busy() || actionPending;
    if (busy() && s.profile) el("profile").value = s.profile;
    el("toggle").textContent = busy() ? (s.phase === "stopping" ? "Stopping…" : "Stop camera") : "Start camera";
    el("toggle").disabled = actionPending || (busy() && !own) || s.phase === "stopping";
    if (s.error) message(s.error, true);
    else if (s.phase === "connecting") message("Connecting and verifying the encoder on the Nicla…");
    else if (s.phase === "recovering") message("The last frame exceeded available memory. Restarting the model for a fresh capture…");
    else if (s.phase === "capturing") message(own ? "Live camera · processing on the Nicla" : "Live camera · another tab is operating");
    else if (s.phase === "stopping") message("Finishing the active frame and restarting the regular program…");
    else if (s.compact_reset_sent === true) message("Camera stopped. The Nicla received the restart command for its body-camera program.");
    else if (s.compact_reset_sent === false) message("USB disconnected before the restart command. Reconnect the Nicla.", true);
    else message("Connect the Nicla by USB to begin.");
    const r = s.latest;
    if (!r) {
      frameId = null;
      el("frame").hidden = el("crop").hidden = true; el("roi").setAttribute("hidden", "");
      el("placeholder").hidden = el("cropEmpty").hidden = false;
      el("placeholder").textContent = busy() ? "Waiting for first frame…" : "Camera off";
      el("sequence").textContent = "Awaiting capture";
      el("name").textContent = "Awaiting a face";
      el("detail").textContent = "Ready for a capture";
      for (const id of ["count", "detect", "identify", "duration", "score"]) el(id).textContent = "—";
      el("evidence").textContent = "Frame and model checksums appear after capture.";
      return;
    }
    el("sequence").textContent = (busy() ? "Frame " : "Last frame ") + r.number;
    if (frameId === r.frame_id) return;
    frameId = r.frame_id;
    const path = "/api/v2/registered/" + encodeURIComponent(frameId);
    el("frame").src = path + "/frame.png"; el("frame").hidden = false; el("placeholder").hidden = true;
    const rect = r.crop_xywh;
    if (Array.isArray(rect) && rect.length === 4 && r.crop_sha256) {
      ["x","y","width","height"].forEach((k,i)=>el("roi").setAttribute(k,rect[i]));
      el("roi").removeAttribute("hidden"); el("crop").src = path + "/crop.png";
      el("crop").hidden = false; el("cropEmpty").hidden = true;
    } else {
      el("roi").setAttribute("hidden",""); el("crop").hidden = true; el("cropEmpty").hidden = false;
    }
    const names = { OTHER:"Not enrolled", UNCERTAIN:"Uncertain match", NO_FACE:"No face detected", MULTIPLE_FACES:"Multiple faces" };
    el("name").textContent = r.name || names[r.status] || r.status;
    const routes = {mirrored_registered:"Mirrored crop · registered model on the Nicla", compact_only:"Compact model · on the Nicla", compact_then_registered:"Compact + registered models · on the Nicla"};
    el("detail").textContent = r.identity_ran ? (routes[r.route] || "Registered model · on the Nicla") : "Identity stage skipped";
    el("count").textContent = r.face_count;
    el("detect").textContent = ms(r.timings_ms.detect);
    el("identify").textContent = r.identity_ran ? ms(r.timings_ms.identity) : "Skipped";
    el("duration").textContent = ms(r.round_trip_ms);
    el("score").textContent = Number.isFinite(r.score) ? r.score.toFixed(3) : "—";
    el("evidence").textContent = ["Frame " + r.frame_id, "Sensor SHA-256 " + r.frame_sha256,
      r.input_sha256 && "Input SHA-256 " + r.input_sha256, r.output_sha256 && "Output SHA-256 " + r.output_sha256,
      r.model_id && "Model " + r.model_id, r.reason && "Decision " + r.reason,
      s.restarts?.length && "Memory restarts this session: " + s.restarts.length].filter(Boolean).join("\n");
  }
  async function refresh() {
    if (pollPending || actionPending) return;
    pollPending = true;
    try {
      const pulse = busy() && state.owns_session && Date.now() - heartbeatAt > 4500;
      const result = await request(pulse ? "heartbeat" : "state", pulse);
      if (pulse) heartbeatAt = Date.now();
      render(result);
    } catch (error) { message(error.message, true); } finally { pollPending = false; }
  }
  el("toggle").addEventListener("click", async () => {
    if (actionPending) return;
    actionPending = true; el("toggle").disabled = true;
    try { const next = await request(busy() ? "stop" : "start", true); actionPending = false; render(next); }
    catch (error) { message(error.message, true); }
    finally { actionPending = false; el("toggle").disabled = state.phase === "stopping" || (busy() && !state.owns_session); }
  });
  el("back").addEventListener("click", async event => {
    if (!busy() || !state.owns_session) return;
    event.preventDefault();
    if (actionPending) return;
    actionPending = true;
    try {
      render(await request("stop", true));
      const deadline = Date.now() + 20000;
      while (busy() && Date.now() < deadline) {
        await new Promise(done => setTimeout(done, 300));
        render(await request("state"));
      }
      if (!busy()) window.location.assign("/");
      else message("The Nicla is still finishing its current frame. Try again when it stops.");
    } catch (error) { message(error.message, true); }
    finally { actionPending = false; }
  });
  window.addEventListener("pagehide", () => {
    if (busy() && state.owns_session) fetch("/api/v2/registered/stop", {method:"POST",keepalive:true,
      headers:{"Content-Type":"application/json","X-Viewer-ID":viewer}, body:JSON.stringify({viewer_id:viewer})}).catch(()=>{});
  });
  refresh(); window.setInterval(refresh, 700);
})();
