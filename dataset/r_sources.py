"""Extract serialized R data through base R; do not require third-party R packages."""
import csv
from pathlib import Path
import shutil
import subprocess
from .io import csv_sheets


def r_sheets(path, scratch):
    runtime=shutil.which('Rscript')
    if not runtime:
        raise RuntimeError('Rscript is required to consolidate serialized R study sources; originals remain untouched.')
    scratch.mkdir(parents=True,exist_ok=True)
    subprocess.run([runtime,'--vanilla',str(Path(__file__).with_name('export_r.R')),str(path),str(scratch)],check=True)
    with (scratch/'objects.csv').open(newline='') as f:
        objects=list(csv.DictReader(f))
    for obj in objects:
        for _, original, names, rows in csv_sheets(scratch/obj['file']):
            yield obj['object_path'],original,names,((row-1,values) for row,values in rows)
    shutil.rmtree(scratch)
