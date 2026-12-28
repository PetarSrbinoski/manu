import io
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

import download_lymphoma as downloader


def test_single_exam_download(tmp_path, monkeypatch, capsys):
    metadata = b'Subject ID,File Location,diagnosis\np1,root/p1/e1/file,LYMPHOMA\np2,root/p2/e2/file,LYMPHOMA\n'
    archive = io.BytesIO()
    with ZipFile(archive, 'w', ZIP_DEFLATED) as zipped:
        for case in ('p1/e1', 'p2/e2'):
            for name in downloader.FILES:
                zipped.writestr(f'root/{case}/{name}', f'{case}/{name}')
    payload = archive.getvalue()
    record = {'files': {'entries': {'archive': {'links': {'content': 'zip'}, 'size': len(payload)}}}}

    def open_mock(url, timeout):
        if url == downloader.METADATA:
            return io.BytesIO(metadata)
        assert url == downloader.RECORD
        return io.BytesIO(json.dumps(record).encode())

    def read_range(url, start, length, total):
        assert url == 'zip' and total == len(payload)
        return io.BytesIO(payload[start:start + length])

    monkeypatch.setattr(downloader, 'urlopen', open_mock)
    monkeypatch.setattr(downloader, 'byte_range', read_range)
    root = tmp_path / 'public exams'
    exam = root / 'p1/e1'
    exam.mkdir(parents=True)
    (exam / 'SUV.nii.gz').write_bytes(b'existing scan')
    (exam / 'CTres.nii.gz.part').write_bytes(b'interrupted transfer')

    downloader.main(['--case', 'first', '--output', str(root)])
    assert capsys.readouterr().out == 'p1/e1\n'
    assert (exam / 'SUV.nii.gz').read_bytes() == b'existing scan'
    assert (exam / 'CTres.nii.gz').read_bytes() == b'p1/e1/CTres.nii.gz'
    assert {path.name for path in exam.iterdir()} == {'SUV.nii.gz', 'CTres.nii.gz'}
    assert not (root / 'p2').exists()

    downloader.main(['--case', 'p2/e2', '--output', str(root)])
    assert capsys.readouterr().out == 'p2/e2\n'
    assert sorted(path.name for path in (root / 'p2/e2').iterdir()) == ['CTres.nii.gz', 'SUV.nii.gz']
    with pytest.raises(SystemExit, match='2'):
        downloader.main(['--case', 'unknown/exam', '--output', str(root)])
    assert not (root / 'unknown').exists()
