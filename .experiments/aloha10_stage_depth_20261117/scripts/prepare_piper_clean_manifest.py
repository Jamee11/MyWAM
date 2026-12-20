"""Select only existing Piper Clean training records; retain the shared training normalization."""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys


def select(manifest):
    rows=[r for r in manifest['episodes'] if r['group']=='robotwin_piper' and r['split']=='train'
          and r.get('selected_for_midtrain',True) and r['domain']=='Clean']
    assert len({r['id'] for r in rows})==len(rows)
    out=dict(manifest)
    out.update(episodes=rows,total_episodes=len(rows),total_windows=sum(r['steps'] for r in rows),
               counts=dict(Counter(r['collection'] for r in rows)),group_counts={'robotwin_piper':len(rows)},split_counts={'train':len(rows)},
               created_utc=datetime.now(timezone.utc).isoformat(),subset_filter={'group':'robotwin_piper','domain':'Clean','split':'train'},
               archive_scope='Piper Clean train only; original files and full-training normalization retained')
    return out


if __name__=='__main__':
    source=Path(sys.argv[1]);target=source.with_name('manifest.clean1988_train_20261116.json')
    data=select(json.loads(source.read_text()));assert data['total_episodes']==1988 and data['total_windows']==291884
    assert len({r['task'] for r in data['episodes']})==35
    for r in data['episodes']:
        for key in ('numeric','media'):assert (source.parent/r[key]).is_file(),r['id']
    stats=source.parent/data['normalization_stats']
    assert hashlib.sha256(stats.read_bytes()).hexdigest()==data['normalization_stats_sha256']
    data['subset_parent_manifest_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    if target.exists():
        old=json.loads(target.read_text());assert old['episodes']==data['episodes'] and old['normalization_stats_sha256']==data['normalization_stats_sha256']
    else:target.write_text(json.dumps(data,indent=2)+'\n')
    print('CLEAN_PIPER_MANIFEST_READY',target,data['total_episodes'],data['total_windows'])
