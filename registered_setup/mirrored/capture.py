"""Run a single-pass mirrored face crop on an already provisioned team Nicla."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import time
import uuid

from mpremote.transport_serial import SerialTransport

HERE=Path(__file__).resolve().parent


def load_program():
    body=(HERE/"nicla_mirror.py").read_bytes()
    expected=json.loads((HERE/"program.json").read_text())["sha256"]
    if sha256(body).hexdigest()!=expected:
        raise ValueError("The camera program differs from the tested file")
    return body


def read_frame(link):
    key=uuid.uuid4().hex
    wire,errors=link.exec_raw("wdt.feed();gc.collect();one_shot(%r,'F',True);wdt.feed()"%key,timeout=60)
    if errors:
        raise RuntimeError(errors.decode(errors="replace"))
    streams={"P04_FRAME":bytearray(),"P04_CROP":bytearray()};rows=[]
    for line in wire.decode().splitlines():
        if line.startswith("P04_ROW "):rows.append(json.loads(line[8:]))
        elif line.startswith(("P04_FRAME ","P04_CROP ")):
            name,pos,blob=line.split()
            if int(pos)!=len(streams[name]):raise ValueError("Frame transport offset mismatch")
            streams[name].extend(base64.b64decode(blob,validate=True))
    if len(rows)!=1 or rows[0]["frame_id"]!=key:raise ValueError("Camera observation was not linked to this capture")
    r=rows[0];full=streams["P04_FRAME"];crop=streams["P04_CROP"]
    if len(full)!=240*240 or sha256(full).hexdigest()!=r["frame_sha256"]:raise ValueError("Camera frame hash mismatch")
    if r["identity_inference_performed"]:
        normal=b"".join(crop[k:k+96][::-1] for k in range(0,len(crop),96))
        if (len(crop)!=9216 or sha256(crop).hexdigest()!=r["crop_u8_sha256"] or
                sha256(normal).hexdigest()!=r["unmirrored_crop_sha256"] or
                sha256(bytes(v^128 for v in crop)).hexdigest()!=r["input_sha256"] or
                len(r["stage_records_model_arena_heap_elapsed_us"])!=18):
            raise ValueError("Incorrect crop orientation or incomplete on-board model")
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--port",required=True);p.add_argument("--frames",default=1,type=int)
    a=p.parse_args()
    if not 1<=a.frames<=50:p.error("Choose 1–50 captures per invocation")
    program=load_program()
    link=SerialTransport(a.port,timeout=10)
    link.serial.rts=False;link.serial.dtr=True
    def initialize():
        link.enter_raw_repl(soft_reset=True);link.use_raw_paste=True
        _,err=link.exec_raw(program,timeout=70)
        if err:raise RuntimeError(err.decode(errors="replace"))
    try:
        initialize()
        for i in range(a.frames):
            recovered=False
            try:r=read_frame(link)
            except RuntimeError as failure:
                if not any(k in str(failure) for k in ("MemoryError","Failed to allocate tensors")):raise
                initialize();recovered=True;r=read_frame(link)
            print(json.dumps({"number":i+1,"frame_id":r["frame_id"],"status":r["status"],"name":r.get("known_name"),
                              "identity_id":r.get("identity_id"),"score":r.get("candidate_score"),"face_count":r["face_count"],
                              "model_ran":r["identity_inference_performed"],"flip_ms":r.get("horizontal_flip_us",0)/1000,
                              "identity_ms":r.get("identity_elapsed_us",0)/1000,"recovered_allocation":recovered}),flush=True)
    finally:
        try:link.exec_raw_no_follow("import machine;machine.reset()")
        finally:link.close()
        time.sleep(7)
if __name__=="__main__":main()
