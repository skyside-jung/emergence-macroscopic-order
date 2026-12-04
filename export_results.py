"""Verify manifest and archive the exact output tree. Never changes the result files."""
import argparse,hashlib,json,zipfile,sys
from pathlib import Path
from run_all import hashfile

def verify(root):
    m=json.loads((root/'manifest.json').read_text());bad=[]
    for f in m['files']:
        p=root/f['path']
        if not p.is_file() or p.stat().st_size!=f['bytes'] or hashfile(p)!=f['sha256']:bad.append(f['path'])
    if bad:raise RuntimeError('Integrity failure: '+', '.join(bad[:20]))
    return m
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('folder');ap.add_argument('--summary-only',action='store_true');ap.add_argument('--verify-only',action='store_true');ap.add_argument('--output');args=ap.parse_args();root=Path(args.folder).resolve();m=verify(root);status=json.loads((root/'status.json').read_text());print('Verified',len(m['files']),'files,',len(m['completed_cells']),'completed cells; status:',status['status'])
    if args.verify_only:sys.exit(0)
    dst=Path(args.output or root.parent/(root.name+('_summary' if args.summary_only else '_complete')+'.zip')).resolve();assert root not in dst.parents,'Output archive must be outside result folder.'
    include=[];omit=[]
    for f in m['files']:
        path=Path(f['path']);raw=path.suffix in ['.npz','.emc','.bin']
        (omit if args.summary_only and raw else include).append(f)
    with zipfile.ZipFile(dst,'w',allowZip64=True) as z:
        z.write(root/'manifest.json','manifest.json');z.writestr('export_info.json',json.dumps(dict(summary_only=args.summary_only,omitted=[f['path'] for f in omit],status=status),indent=2))
        for f in include:
            p=root/f['path'];z.write(p,f['path'],compress_type=zipfile.ZIP_STORED if p.suffix in ['.npz','.emc'] else zipfile.ZIP_DEFLATED,compresslevel=5)
    print('Archive:',dst, 'bytes:',dst.stat().st_size)
