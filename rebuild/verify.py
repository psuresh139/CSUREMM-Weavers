"""Verify release files against their hashes without rebuilding models."""
import argparse,hashlib,json
from pathlib import Path

def verify(root):
    root=Path(root);manifest=json.loads((root/'artifact_manifest.json').read_text());count=0
    for a in manifest:
        path=root/a['path']
        if not path.resolve().is_relative_to(root.resolve()):raise ValueError('Invalid artifact path')
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        if path.stat().st_size!=a['bytes'] or h.hexdigest()!=a['sha256']:raise ValueError(f'Artifact changed: {a["path"]}')
        count+=1
    validation=json.loads((root/'validation.json').read_text())
    if not validation['passed']:raise ValueError('Release validation failed')
    print(f'{count} artifact hashes verified; {validation["networks"]} networks passed validation.')
    return count
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parents[1]/'workspace'/'rebuild_v2');args=parser.parse_args();verify(args.root)
