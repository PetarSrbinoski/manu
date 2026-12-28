from pathlib import Path
import os
import subprocess
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import torch

from methods.medgemma_sam3.geometry import CT, PET, REFERENCE, Exam
from methods.medgemma_sam3.inference import box_to_prompt, segment_seeds
from methods.medgemma_sam3.models import localize_text, parse_boxes
from methods.medgemma_sam3.run import inventory, main, read_json, run_stage


def test_one_command_handoff(tmp_path):
    launcher = Path(__file__).resolve().parents[1] / 'run-petct.sh'
    data = tmp_path / 'exam data'
    folder = data / 'patient/exam'
    folder.mkdir(parents=True)
    for name in (PET, CT):
        (folder / name).touch()
    env_dir, cache = tmp_path / 'test venv', tmp_path / 'model cache'
    bin_dir = env_dir / 'bin'
    bin_dir.mkdir(parents=True)
    log = tmp_path / 'stages'
    token = tmp_path / 'token'
    stubs = {
        'python3.12': 'exit 0',
        'hf': 'echo login >> "$LOG"; touch "$TOKEN"',
        'python': '''case "$*" in
            *get_token*) test -f "$TOKEN"; exit ;;
            "-m pip install "*) echo install >> "$LOG"; exit ;;
        esac
        [[ "$1 $2" == "-m methods.medgemma_sam3.run" ]] || exit 0
        shift 2
        case "$1" in
            download)
                if [[ "$2" == --local-only ]]; then
                    test -f "$MANU_MODEL_CACHE/$4"
                else
                    echo "download $3" >> "$LOG"
                    mkdir -p "$MANU_MODEL_CACHE"
                    touch "$MANU_MODEL_CACHE/$3"
                fi ;;
            smoke) test "$HF_HUB_OFFLINE" = 1 || exit 3; echo "smoke $3" >> "$LOG" ;;
            localize|segment)
                [[ "$3" == "$PWD_CHECK/exam data" && "$5" == "$PWD_CHECK/work dir" ]] || exit 3
                echo "$1" >> "$LOG"
                [[ "$1" != localize || "$FAIL_LOCALIZE" == 0 ]] || exit 4 ;;
        esac''',
    }
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text(f'#!/usr/bin/env bash\n{body}\n')
        path.chmod(0o755)
    env = {**os.environ, 'PATH': f'{bin_dir}:{os.environ["PATH"]}', 'LOG': str(log), 'TOKEN': str(token),
           'MANU_ENV_DIR': str(env_dir), 'MANU_MODEL_CACHE': str(cache), 'PWD_CHECK': str(tmp_path),
           'FAIL_LOCALIZE': '1'}
    command = ['bash', str(launcher), 'exam data', 'patient/exam', 'work dir']
    first = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20)
    assert first.returncode == 4, first.stderr
    assert log.read_text().splitlines() == [
        'install', 'login', 'download medgemma', 'download sam3', 'smoke medgemma', 'smoke sam3', 'localize',
    ]
    result = subprocess.run(command, cwd=tmp_path, env={**env, 'FAIL_LOCALIZE': '0'},
                            check=True, capture_output=True, text=True, timeout=20)
    assert log.read_text().splitlines()[7:] == ['smoke medgemma', 'smoke sam3', 'localize', 'segment']
    assert str(tmp_path / 'work dir/segment/patient/exam/SEG_pred.nii.gz') in result.stdout


def write_image(path, data, affine):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine)
    image.header.set_xyzt_units('mm')
    nib.save(image, path)


def test_axial_display_round_trip(tmp_path):
    # Permute all native axes and flip superior and posterior.
    affine = np.array([[0, 2, 0, 20], [0, 0, 3, -5], [-4, 0, 0, 30], [0, 0, 0, 1]])
    data = np.arange(3 * 8 * 4).reshape(3, 8, 4)
    for name in (PET, CT):
        write_image(tmp_path / name, data, affine)
    exam = Exam.load(tmp_path)
    display = exam.display(data)
    assert display.shape == (3, 4, 8)
    assert np.array_equal(exam.native(display), data)
    assert box_to_prompt([0, 0, 200, 1000], 4, 8, 2, 0, 8, 1, exam.display_to_native) is None
    prompt = box_to_prompt([250, 750, 500, 1000], 4, 8, 2, 0, 8, 1, exam.display_to_native)
    assert prompt == {'box': [0, 6, 2, 8], 'point': [6, 0], 'native_voxel': [1, 6, 3]}
    assert display[1, 0, 6] == data[1, 6, 3]
    path = tmp_path / 'mask.nii.gz'
    exam.save_mask(path, display > 55)
    loaded = nib.load(path)
    assert loaded.get_data_dtype() == np.uint8
    assert np.array_equal(loaded.affine, affine)
    assert np.array_equal(np.asarray(loaded.dataobj), data > 55)
    write_image(tmp_path / CT, data, np.eye(4))
    with pytest.raises(ValueError, match='aligned'):
        Exam.load(tmp_path)
    wrong_units = nib.Nifti1Image(data.astype(np.float32), affine)
    wrong_units.header.set_xyzt_units('meter')
    nib.save(wrong_units, tmp_path / CT)
    with pytest.raises(ValueError, match='aligned'):
        Exam.load(tmp_path)


@pytest.mark.parametrize('answer', ['oops', '{}', '[{"box_2d":[0,0,NaN,200]}]',
                                    '[{"box_2d":[0,0,200,1001]}]', '[{"box_2d":[200,0,100,200]}]'])
def test_malformed_answers_are_not_empty_detections(answer):
    with pytest.raises(ValueError):
        parse_boxes(answer)


def test_medgemma_adapter_slices_generated_tokens_only():
    from PIL import Image

    image = Image.new('RGB', (8, 8))
    class Inputs(dict):
        def to(self, device):
            assert device == 'cpu'
            return self

    class Processor:
        def apply_chat_template(self, messages, **options):
            assert messages[0]['content'][0]['image'] is image
            assert '{"box_2d": [100, 300, 220, 450]' in messages[0]['content'][1]['text']
            assert not options['enable_thinking']
            return Inputs(input_ids=torch.tensor([[10, 11, 12]]))

        def decode(self, output, **options):
            assert output.tolist() == [13, 14]
            assert not options['skip_special_tokens']
            return 'generated text'

        def parse_response(self, response, *, prefix):
            assert response == 'generated text'
            assert prefix.tolist() == [[10, 11, 12]]
            return {'content': '```json\n[]\n```'}

    model = SimpleNamespace(device='cpu', generate=lambda **_: torch.tensor([[10, 11, 12, 13, 14]]))
    assert parse_boxes(localize_text(model, Processor(), image)) == []


class PointBackend:
    def embed(self, rgb):
        return rgb

    def decode(self, emb, points, height, width):
        x, y = map(int, points[0])
        logits = torch.full((1, height, width), -1.)
        logits[0, y, x] = 1
        return logits, torch.ones(1)


def test_propagation_stops_at_cold_slice():
    suv = np.zeros((5, 4, 8))
    suv[[0, 2, 3, 4], 1, 2] = 8
    mask = segment_seeds(suv, suv, [(2, 2, 1)], PointBackend(),
                         {'max_slices': 1, 'min_suv_fraction': 0.25, 'dilate_pixels': 5})
    assert np.argwhere(mask).tolist() == [[2, 1, 2], [3, 1, 2]]


def test_unlabeled_pipeline_failed_case_retry_and_score(tmp_path):
    data, work = tmp_path / 'data', tmp_path / 'work'
    for patient in ('a', 'b'):
        for name in (PET, CT):
            write_image(data / patient / 'scan' / name, np.ones((8, 4, 3)), np.eye(4))
    args = SimpleNamespace(data_root=data, work_dir=work, cache_dir=tmp_path / 'cache',
                           splits=None, case=None, stride=2, fold=None, role=None, command='localize')
    cases = inventory(args)
    load_attempts = []

    def unavailable(cache):
        load_attempts.append(cache)
        raise RuntimeError('mock missing weights')

    assert run_stage(args, cases, medgemma=unavailable) == 1
    assert load_attempts == [args.cache_dir]
    boxes = '[{"box_2d":[250,125,500,375]},{"box_2d":[500,625,750,875]}]'
    answers = iter([boxes, '[]', 'not JSON'])
    assert run_stage(args, cases, medgemma=lambda _: lambda image: next(answers)) == 1
    assert read_json(work / 'localize/status.json')['cases']['b/scan']['status'] == 'failed'
    a_receipt = work / 'localize/a/scan/receipt.json'
    initial = a_receipt.read_bytes()
    args.command = 'segment'
    with pytest.raises(ValueError, match='Finish localization'):
        run_stage(args, cases)
    args.command = 'localize'
    answers = iter(['[]', '[]'])
    assert run_stage(args, cases, medgemma=lambda _: lambda image: next(answers)) == 0
    assert a_receipt.read_bytes() == initial
    args.command = 'segment'
    prompt_file = work / 'localize/a/scan/prompts.json'
    saved = prompt_file.read_bytes()
    prompt_file.write_bytes(saved + b' ')
    assert run_stage(args, cases, sam3=lambda _: PointBackend()) == 1
    prompt_file.write_bytes(saved)
    assert run_stage(args, cases, sam3=lambda _: PointBackend()) == 0
    mask_a, mask_b = (np.asarray(nib.load(work / 'segment' / p / 'scan/SEG_pred.nii.gz').dataobj)
                      for p in ('a', 'b'))
    assert mask_a.sum() == 6 and mask_b.sum() == 0
    for patient, mask in [('a', mask_a), ('b', mask_b)]:
        write_image(data / patient / 'scan' / REFERENCE, mask, np.eye(4))
    report = tmp_path / 'report'
    prompt_file.write_bytes(saved + b' ')
    with pytest.raises(ValueError, match='Changed localization'):
        main(['score', '--work-dir', str(work), '--output', str(report)])
    prompt_file.write_bytes(saved)
    prediction = work / 'segment/a/scan/SEG_pred.nii.gz'
    original = prediction.read_bytes()
    prediction.write_bytes(original + b' ')
    with pytest.raises(ValueError, match='Changed prediction'):
        main(['score', '--work-dir', str(work), '--output', str(report)])
    prediction.write_bytes(original)
    assert main(['score', '--work-dir', str(work), '--output', str(report)]) == 0
    counts = read_json(report / 'localization.json')
    assert counts[0]['by_size']['small_lt1ml']['hit_by_click'] == 2
    assert counts[1]['prompts'] == 0
    assert read_json(report / 'segmentation/summary.json')['per_exam']['DSC']['mean'] == 1.0
    args.command = 'oracle'
    assert run_stage(args, cases, sam3=lambda _: PointBackend()) == 0
    assert (work / 'oracle/a/scan/SEG_pred.nii.gz').exists()
