import sys,machine,gc
sys.path.insert(0,'/flash/staged112')
wdt=machine.WDT(timeout=30000);wdt.feed()
camera_held=None
"""On-board one-shot using the active release's Haar profile and exact extracted camera/crop implementation."""
import binascii
import gc
import hashlib
import json
import os
import time
import csi
import image
from haar_methods import HaarProbe
from identity_contracts import face_box_square_crop,quality_decision
from live_route import StagedIdentityTrial,digest_file

NAMES={'K01':'George W. Bush','K02':'Colin Powell','K03':'Tony Blair',
       'K04':'Donald Rumsfeld','K05':'Gerhard Schroeder'}

def hx(data):return binascii.hexlify(hashlib.sha256(data).digest()).decode()
def current_config():
    with open('/flash/face_runtime.current') as f:root=f.read().strip()
    if not root.startswith('/flash/releases/') or '..' in root.split('/'):raise ValueError('active_pointer')
    with open(root+'/runtime_config.json') as f:cfg=json.load(f)
    if cfg['detection']['backend']!='gray_haar_box':raise ValueError('active_release_must_use_Haar')
    return root,cfg

def acquire(frame_id,policy_id,export_pixels):
    root,cfg=current_config();det=cfg['detection'];camera_cfg=cfg['camera']
    if digest_file(det['cascade_path'])!=det['cascade_sha256']:raise ValueError('Haar_cascade_hash')
    pol=cfg['policies'][policy_id];quality=cfg['identity']['quality']
    if (quality['mean_min_u8'],quality['mean_max_u8'],quality['stdev_min_u8'])!=(12,243,5):
        raise ValueError('trial_requires_known_quality_contract')
    global camera_held
    if camera_held is None:
        cam=csi.CSI();cam.reset();cam.pixformat(csi.GRAYSCALE);cam.auto_rotation(False)
        fs=pol.get('resolution',camera_cfg['initial_framesize']);cam.framesize(getattr(csi,fs));w=camera_cfg['windows'][fs];cam.window((w[2],w[3]));cam.framebuffers(int(camera_cfg['framebuffer_count']))
        cam.hmirror(camera_cfg['hmirror']);cam.vflip(camera_cfg['vflip']);cam.framerate(max(1,min(camera_cfg['max_frame_rate_hz'],1000//max(1,int(pol['interval_ms'])))))
        cam.snapshot(time=int(camera_cfg['exposure_settle_ms']))
        camera_held=cam
    else:cam=camera_held
    detector=HaarProbe();detector.config={'detection':det};detector.haar_cascade=image.HaarCascade(det['cascade_path'])
    detector.haar_wide_input=image.Image(240,240,image.GRAYSCALE) if det.get('wide_contrast_gain') else None
    detector.haar_crop_input=(image.Image(96,96,image.GRAYSCALE,buffer=detector.haar_wide_input.bytearray()) if detector.haar_wide_input is not None else image.Image(96,96,image.GRAYSCALE))
    started=time.ticks_us();frame=cam.snapshot()
    fields={'frame_id':frame_id,'active_release':root,'policy_id':policy_id,'export_exact_inputs':False,'compact_detector_first':bool(pol.get('compact_detector_first',False)),'capture_us':time.ticks_diff(time.ticks_us(),started),'frame_sha256':hx(frame.bytearray()),'frame_shape':[frame.height(),frame.width()],'sample_kind':'one_physical_camera_capture','identity_inference_performed':False}
    hits,count=detector._detect_haar_faces(frame,fields)
    crop=None;mean=None;std=None
    if count!=1:
        fields.update({'status':'NO_FACE' if count==0 else 'MULTIPLE_FACES','identity_id':None})
    else:
        roi,why=face_box_square_crop(hits[0]['rect'],frame.width(),frame.height(),cfg['identity']['crop'].get('face_box_padding_ratio',1.5))
        fields['crop_xywh']=roi
        if roi is None:fields.update({'status':'UNCERTAIN','reason':why,'identity_id':None})
        else:
            # This 9KiB copy separates identity from the 57.6KiB Haar work buffer and original frame.
            crop=detector._copy_identity_crop(frame,roi).copy()
            values=memoryview(crop.bytearray())
            fields['unmirrored_crop_sha256']=hx(values)
            flip_start=time.ticks_us()
            for start in range(0,9216,96):
                for col in range(48):
                    a=start+col;b=start+95-col
                    tmp=values[a];values[a]=values[b];values[b]=tmp
            fields['horizontal_flip_us']=time.ticks_diff(time.ticks_us(),flip_start)
            fields['crop_orientation']='horizontal_mirror'
            del values
            stats=crop.get_statistics();mean=float(stats.mean);std=float(stats.stdev)
            fields.update({'crop_mean_u8':mean,'crop_stdev_u8':std,'crop_u8_sha256':hx(crop.bytearray())})
            if export_pixels:
                pixels=memoryview(crop.bytearray())
                for offset in range(0,len(pixels),768):
                    print('P04_CROP '+str(offset)+' '+binascii.b2a_base64(pixels[offset:offset+768]).decode().strip())
    pixels=memoryview(frame.bytearray())
    for off in range(0,len(pixels),768):
        print('P04_FRAME '+str(off)+' '+binascii.b2a_base64(pixels[off:off+768]).decode().strip())
    return fields,crop,mean,std,cam

def one_shot(frame_id,policy_id='F',export_pixels=False,fixtures='/flash/staged112'):
    if not isinstance(frame_id,str) or not frame_id or len(frame_id)>80:raise ValueError('frame_id')
    trial=verified
    fields,crop,mean,std,cam=acquire(frame_id,policy_id,export_pixels);gc.collect()
    if crop is not None:
        fields['heap_before_identity']=gc.mem_free();timings=[];start=time.ticks_us();last=[start]
        def timed(stage,m,result):
            now=time.ticks_us();timings.append([stage,int(m.ram),gc.mem_free(),time.ticks_diff(now,last[0])]);last[0]=now
        prediction=trial.run_from_crop(crop,frame_id,mean,std,observer=timed);fields.update(prediction)
        fields['identity_elapsed_us']=time.ticks_diff(time.ticks_us(),start);fields['stage_records_model_arena_heap_elapsed_us']=timings
    fields['known_name']=NAMES.get(fields.get('identity_id')) if fields['status']=='KNOWN_IDENTITY' else None
    print('P04_ROW '+json.dumps(fields));return fields

verified=StagedIdentityTrial();verified.verify_assets();wdt.feed()
