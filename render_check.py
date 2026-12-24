"""Optional exact rendered-figure regression. The reference renderer is PyMuPDF 1.26.6."""
from pathlib import Path
import hashlib, sys
import pymupdf
base=Path(__file__).resolve().parent
folder=Path(sys.argv[1]) if len(sys.argv)>1 else base/'build/figures'
failed=[];counts=0
for line in (base/'render.sha256').read_text().splitlines():
    digest,name=line.split('  ',1)
    f=folder/name
    if f.suffix=='.tex':
        payload=f.read_bytes()
    else:
        with pymupdf.open(f) as doc:
            if len(doc)!=1:raise ValueError(f)
            payload=doc[0].get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False).samples
    if hashlib.sha256(payload).hexdigest()!=digest:failed.append(name)
    counts+=1
if failed:raise SystemExit('Rendering differs. Check renderer, fonts and numerical tables for '+', '.join(failed))
print('Identical RGB at 144 dpi for',counts-1,'PDF assets. Table rows match.')
