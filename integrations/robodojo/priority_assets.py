"""Fetch early smoke-test assets without replacing the full download manifest."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

from download import ROOT, fetch_verified

destination = ROOT / 'integrations/robodojo/RoboDojo'
manifest = json.loads((destination / 'download_manifest.json').read_text())
prefixes = ('Assets/Robots/', 'Assets/Object/RoboDojo/Rigid/block/', 'Assets/Room/')
records = [item for item in manifest['files'] if item['path'].startswith(prefixes)]
output = ROOT / 'outputs/robodojo_setup/priority_assets_manifest.json'
result = dict(repo=manifest['repo'], revision=manifest['revision'], files=records,
              note='Priority only; complete asset download continues separately.')
with ThreadPoolExecutor(max_workers=4) as pool:
    pending = [pool.submit(fetch_verified, manifest['repo'], 'dataset', manifest['revision'],
                           destination, item) for item in records]
    for future in as_completed(pending):
        future.result()
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2))
        temporary.replace(output)
