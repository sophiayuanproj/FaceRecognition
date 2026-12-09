"""Recount the published camera/video results and verify every file in both board payloads."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / 'registered_setup'
EVIDENCE = ROOT / 'evidence/final-camera'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_software():
    for folder, files in read(SETUP / 'manifest.json').items():
        for name, expected in files.items():
            path = SETUP / folder / name
            if sha(path) != expected:
                raise ValueError(f'Changed registered asset: {path.relative_to(ROOT)}')
    sys.path.insert(0, str(ROOT / 'FaceRecognition/tools'))
    import deploy_nicla_runtime as deployment
    original_root = deployment.ROOT
    deployment.ROOT = SETUP / 'compact_profile'
    reference = read(SETUP / 'compact-reference.json')
    try:
        with tempfile.TemporaryDirectory() as work:
            release = '/flash/releases/' + reference['release_id']
            payload = deployment.make_payload(release, work, detector_backend='gray_haar_box', haar_distance_roi=True,
                haar_local_contrast=True, haar_walking_zoom=True, haar_responsive=True, haar_close_face=True,
                haar_fast_live=True, compact=True, enable_battery_sightings=True)
            hashes = {name: sha(path) for name, path in payload.items()}
            if hashes != reference['files']:
                bad = sorted(k for k in set(hashes) | set(reference['files']) if hashes.get(k) != reference['files'].get(k))
                raise ValueError(f'Compact deployment differs from the physical board: {bad}')
    finally:
        deployment.ROOT = original_root
    root = ROOT / 'FaceRecognition/control_center/registered_device'
    mirrored = sha(root / 'mirrored.py')
    if mirrored != read(SETUP/'mirrored/program.json')['sha256'] or mirrored != sha(SETUP/'mirrored/nicla_mirror.py'):
        raise ValueError('Mirrored camera program digest mismatch')


def check_matched_models():
    """Count names returned by each policy on the shared, physically acquired portraits."""
    with (EVIDENCE / 'paired-camera-decisions.csv').open(newline='') as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 540 or len({row['exposure'] for row in rows}) != 540:
        raise ValueError('The matched-model ledger must retain all 540 scheduled exposures')
    portraits = [row for row in rows if row['source_dataset'] == 'LFW']
    enrolled = [row for row in portraits if row['ground_truth'].startswith('K')]
    strangers = [row for row in portraits if row['ground_truth'] == 'OTHER']
    if (len(enrolled), len(strangers)) != (100, 300):
        raise ValueError('Unexpected enrolled or unfamiliar portrait denominator')

    for policy, expected in [('compact', (39, 16)), ('adaptive', (58, 3)), ('registered', (70, 4))]:
        column = policy + '_returned'
        correct = sum(row[column] == row['ground_truth'] for row in enrolled)
        false_names = sum(bool(row[column]) for row in strangers)
        if (correct, false_names) != expected:
            raise ValueError(f'{policy} paired ledger disagrees with the published model comparison')
        print(f'{policy:10} enrolled correct {correct}/100, unfamiliar falsely named {false_names}/300')


def main():
    verify_software()
    mirror = read(EVIDENCE / 'mirror.json')
    with (EVIDENCE / 'mirrored-camera-decisions.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len({r['case'] for r in rows}) or len(rows) != 790:
        raise ValueError('Incomplete or duplicated set of camera exposures')
    if sum(bool(r['input_sha256']) for r in rows) != 558:
        raise ValueError('Incorrect count of model inputs after acquisition')
    counts = {}
    for r in rows:
        if r['native_cutoff_score_margin_le_f32']:
            cut, score, _ = struct.unpack('<fff', bytes.fromhex(r['native_cutoff_score_margin_le_f32']))
            if r['mirror'] != (r['candidate'] if score >= cut else ''):
                raise ValueError(f'Native scoring mismatch for {r["case"]}')
        for mode in ['stock','mirror','mirror_lower_cutoff']:
            key='/'.join((r['case'].split('/')[0],r['dataset'],mode))
            g = counts.setdefault(key, dict(n=0, known=0, correct=0, wrong=0, outside=0, false_name=0))
            known=r['truth'].startswith('K'); name=r[mode]
            g['n']+=1; g['known']+=known; g['outside']+=not known
            g['correct']+=bool(known and name==r['truth']); g['wrong']+=bool(known and name and name!=r['truth'])
            g['false_name']+=bool(not known and name)
    if counts != mirror['counts']:
        raise ValueError('Published recognition totals differ from the per-exposure decisions')
    check_matched_models()
    video = read(EVIDENCE / 'video.json')
    if video['completed_seeds'] != list(range(4051,4061)):
        raise ValueError('A complete ten-block video experiment is required')
    for policy,reported in video['aggregate'].items():
        for field in ('observations','detector_calls','identity_runs','matched_positive_episodes','positive_episodes'):
            if sum(group[policy][field] for group in video['blocks'].values()) != reported[field]:
                raise ValueError(f'Video totals disagree for {policy}: {field}')
    print('Verified both deployable hardware profiles, 790 paired camera decisions and 40 video playbacks.')
    for sample in ('primary','new'):
        for policy in ('stock','mirror'):
            g=counts[f'{sample}/LFW/{policy}'];print(f'{sample:7} {policy:6}  enrolled correct {g["correct"]}/{g["known"]}, wrong {g["wrong"]}, unfamiliar falsely named {g["false_name"]}/{g["outside"]}')


if __name__ == '__main__':
    main()
