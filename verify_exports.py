"""Verify exported files against the original Windows-generated manifests."""
import hashlib, json, zipfile, sys
from pathlib import Path
reports=[]
for name in sys.argv[1:]:
    with zipfile.ZipFile(name) as z:
        m=json.loads(z.read('manifest.json'))
        files={a['path'].replace('\\','/'):a for a in m['files']}
        verified=0; bad=[]; unlisted=[]
        for path in z.namelist():
            if path not in files:
                unlisted.append(path); continue
            b=z.read(path); a=files[path]; verified+=1
            if len(b)!=a['bytes'] or hashlib.sha256(b).hexdigest()!=a['sha256']:
                bad.append(path)
        reports.append(dict(archive=Path(name).name, manifest_entries=len(files), exported_entries=len(z.namelist()), verified=verified, mismatches=bad, unlisted=unlisted, completed_cells=len(m['completed_cells'])))
print(json.dumps(reports,indent=2))
if any(r['mismatches'] for r in reports):sys.exit(1)
