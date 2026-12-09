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
            crop=detector._copy_identity_crop(frame,roi).copy();stats=crop.get_statistics();mean=float(stats.mean);std=float(stats.stdev)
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

EXPECTED_SMALL='4fc0be4f44e2b94984b2058ee51d974c68769bf954ac869bec343050c1b4d980'
"""MicroPython implementation of the compact-first, score-gated physical trial."""
import ml
from identity_contracts import PillowBilinearModelInput, gallery_decision

compact_root='/flash/releases/dec05-portrait-balanced/models/deployment-v1/'
compact_path=compact_root+'identity_embedding_a010_int8.tflite'
compact_gallery_path=compact_root+'fixed_roster_gallery.json'
assert digest_file(compact_gallery_path)=='fc4889b5b04df8c20866f2ee103aa9b68f6b1c0e497ba6a9e80e3877a39544ff'
with open(compact_gallery_path) as stream: check_gallery=json.load(stream)
compact_sha=check_gallery['model_sha256']
assert compact_sha==EXPECTED_SMALL and digest_file(compact_path)==compact_sha
assert abs(check_gallery['calibration']['threshold']-.7570824027061462)<1e-6
del check_gallery
gc.collect()

def score_small(crop):
    raw=bytearray(64)
    def take_output(model,inputs,outputs):
        memoryview(raw)[:]=memoryview(outputs[0])
    model=ml.Model(compact_path)
    callback=PillowBilinearModelInput(crop)
    started=time.ticks_us()
    model.predict([callback],callback=take_output)
    elapsed=time.ticks_diff(time.ticks_us(),started)
    scale,zero=model.output_scale[0],model.output_zero_point[0]
    source_sha=callback.input_sha256
    del model,callback
    gc.collect()
    vector=[((b if b<128 else b-256)-zero)*scale for b in raw]
    with open(compact_gallery_path) as stream:gallery=json.load(stream)
    result=gallery_decision(vector,gallery['entries'],gallery['calibration']['threshold'],.025,gallery['model_id'],True)
    result.update({'model_id':gallery['model_id'],'input_sha256':source_sha,'output_sha256':hx(raw),'predict_us':elapsed})
    return result

def cascade_shot(frame_id):
    wdt.feed()
    fields,crop,mean,std,cam=acquire(frame_id,'F',True)
    gc.collect()
    if crop is not None:
        good,why=quality_decision(mean,std)
        if not good:
            fields.update({'status':'UNCERTAIN','identity_id':None,'reason':why,'route':'quality'})
        else:
            started=time.ticks_us()
            small=score_small(crop)
            gc.collect()
            small_elapsed=time.ticks_diff(time.ticks_us(),started)
            score=small.get('candidate_score')
            review=score is not None and (-abs(score-.7570824027061462),score)>=(-.1107301115989685,.8678125143051147)
            result=small
            if review:
                wdt.feed()
                large=verified.run_from_crop(crop,frame_id,mean,std)
                assert large['input_sha256']==small['input_sha256'] and large['identity_inference_performed']
                result=large
            fields.update(result)
            fields.update({'route':'compact_then_registered' if review else 'compact_only',
                'small_output_sha256':small['output_sha256'],'small_input_sha256':small['input_sha256'],
                'small_score':score,'small_identity':small['identity_id'],'small_status':small['status'],
                'small_predict_us':small['predict_us'],'small_identity_elapsed_us':small_elapsed,
                'identity_inference_performed':True,'cascade_elapsed_us':time.ticks_diff(time.ticks_us(),started)})
    fields['known_name']=NAMES.get(fields.get('identity_id')) if fields['status']=='KNOWN_IDENTITY' else None
    print('P04_ROW '+json.dumps(fields))
    wdt.feed()
