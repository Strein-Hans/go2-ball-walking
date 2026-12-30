"""Build a standalone minute demo from the repository with only the standard library."""
from pathlib import Path
import argparse
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / 'h145' / 'repro'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, help='New ZIP filename')
    args = p.parse_args()
    files = {f: HERE / f for f in ['SHA256SUMS','run.py','requirements.txt','replay.py','viewer.html',
                                  'README.md','start-windows.cmd']}
    for row in (HERE/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        h, f = row.split('  ',1)
        source = ENGINE/f[7:] if f.startswith('engine/') else HERE/f
        assert hashlib.sha256(source.read_bytes()).hexdigest() == h, f
        files[f] = source
    with ZipFile(args.output, 'x', ZIP_DEFLATED, compresslevel=5) as z:
        for f,path in sorted(files.items()):
            z.write(path, 'Go2-minute/'+f)
    with ZipFile(args.output) as z:
        assert z.testzip() is None
        print('Bundle OK:', len(z.namelist()), 'files', hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
