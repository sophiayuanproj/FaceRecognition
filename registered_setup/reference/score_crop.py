"""Run the final registered INT8 network on a supplied 96×96 crop or its synthetic fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--crop', type=Path, help='An existing aligned 96×96 grayscale image')
    inputs.add_argument('--synthetic', action='store_true', help='Run the shipped image-free arithmetic input')
    parser.add_argument('--mirror', action='store_true', help='Flip the supplied crop horizontally')
    args = parser.parse_args()
    if args.synthetic and args.mirror:
        parser.error('Use the original orientation for the synthetic parity fixture')
    import numpy as np
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parents[1] / 'FaceRecognition/firmware'))
    from identity_contracts import gallery_decision
    config = json.loads((here.parent/'helpers/source-gallery.json').read_text())
    model = here/'registered-int8.tflite'
    if hashlib.sha256(model.read_bytes()).hexdigest() != config['model_sha256']:
        raise ValueError('Model and enrolled gallery versions differ')
    runtime = Interpreter(model_path=str(model), num_threads=1)
    runtime.allocate_tensors()
    i = runtime.get_input_details()[0]; o = runtime.get_output_details()[0]
    if tuple(i['shape']) != (1,96,96,1) or i['dtype'] != np.int8 or o['dtype'] != np.int8:
        raise ValueError('Unexpected model signature')
    if args.synthetic:
        x = np.frombuffer((here.parent/'helpers/20261101.input.bin').read_bytes(), dtype=np.int8)
    else:
        from PIL import Image
        with Image.open(args.crop) as image:
            if image.size != (96,96) or image.mode != 'L':
                parser.error('Supply a 96×96 grayscale face crop. Full-scene inputs require a detector first.')
            pixels = np.asarray(image, dtype=np.uint8)
        if args.mirror: pixels = pixels[:,::-1]
        x = (pixels.astype(np.int16)-128).astype(np.int8)
    runtime.set_tensor(i['index'], x.reshape(1,96,96,1));runtime.invoke()
    raw=runtime.get_tensor(o['index']).reshape(-1);scale, zero=o['quantization']
    vector=((raw.astype(np.float32)-zero)*scale).tolist()
    result=gallery_decision(vector,config['entries'],config['calibration']['threshold'],.025,config['model_id'],True)
    print(json.dumps({'execution':'host supplied crop','synthetic':args.synthetic,'model_sha256':config['model_sha256'],
        'output_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),'decision':result.get('status'),
        'identity':result.get('identity_id'),'nearest':result.get('candidate_identity_id'),'score':result.get('candidate_score')},indent=2))

if __name__=='__main__':main()
