"""Download pinned official artifacts through hf-mirror, then verify LFS hashes."""
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from mirror_network import configure_direct_mirror
configure_direct_mirror()
import requests
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]

def verified_local_manifest(destination):
    manifest = json.loads((destination / 'download_manifest.json').read_text())
    for item in manifest['files']:
        path = destination / item['path']
        if not path.is_file() or not item.get('verified_sha256'):
            raise ValueError('Complete and verify local model artifacts first')
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['verified_sha256']:
            raise ValueError('Local model artifact changed')
    return manifest

def fetch_verified(repo, kind, revision, destination, item):
    print('Downloading', item['path'], item['size'], flush=True)
    path = Path(hf_hub_download(repo, item['path'], repo_type=kind, revision=revision,
                               endpoint=os.environ['HF_ENDPOINT'], local_dir=destination))
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    assert path.stat().st_size == item['size'], path
    if 'lfs' in item:
        assert digest.hexdigest() == item['lfs']['oid'], path
    item['verified_sha256'] = digest.hexdigest()
    print('Verified', item['path'], flush=True)
    return item

def download(repo, kind, revision, prefix, destination, exclude=()):
    api = 'datasets' if kind == 'dataset' else 'models'
    url = f'https://hf-mirror.com/api/{api}/{repo}/tree/{revision}/{prefix}?recursive=true&limit=1000'
    records = []
    while url:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        records.extend(item for item in response.json()
                       if item['type'] == 'file' and item['path'] not in exclude)
        url = response.links.get('next', {}).get('url')
    if prefix == 'data/RoboDojo':
        records.sort(key=lambda item: (not item['path'].endswith('.hdf5'), item['path']))
    destination.mkdir(parents=True, exist_ok=True)
    manifest = dict(repo=repo, revision=revision, endpoint=os.environ['HF_ENDPOINT'], files=records)
    (destination / 'download_manifest.json').write_text(json.dumps(manifest, indent=2))
    def fetch(item):
        return fetch_verified(repo, kind, revision, destination, item)

    workers = int(os.environ.get('ROBODOJO_DOWNLOAD_WORKERS', '4'))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(fetch, item) for item in records]
        for future in as_completed(pending):
            future.result()
            temporary = destination / 'download_manifest.json.tmp'
            temporary.write_text(json.dumps(manifest, indent=2))
            temporary.replace(destination / 'download_manifest.json')

if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'data':
        download('RoboDojo-Benchmark/RoboDojo', 'dataset', '1127bda94f172d757386945af3eb3a6754d1a4e6',
                 'data/RoboDojo', ROOT / 'datasets/robodojo')
    elif sys.argv[1] == 'assets':
        download('RoboDojo-Benchmark/RoboDojo', 'dataset', '1127bda94f172d757386945af3eb3a6754d1a4e6',
                 'Assets', ROOT / 'integrations/robodojo/RoboDojo')
    elif sys.argv[1] == 'model':
        download('OpenWAM/OpenWAM-Alpha-Sim-RoboDojo', 'model', '2c1302294e3ba8319bbdb2c803b7a27de9292d03',
                 '', ROOT / 'assets/OpenWAM-Alpha-Sim-RoboDojo')
    elif sys.argv[1] == 'grounding':
        download('IDEA-Research/grounding-dino-tiny', 'model', 'a2bb814dd30d776dcf7e30523b00659f4f141c71',
                 '', ROOT / 'assets/robodojo_annotation/grounding-dino-tiny',
                 exclude=('pytorch_model.bin',))
    elif sys.argv[1] == 'tracking':
        download('facebook/sam2.1-hiera-tiny', 'model', 'de431c4043854a71d8101e17995dfe596bf101a5',
                 '', ROOT / 'assets/robodojo_annotation/sam2.1-hiera-tiny',
                 exclude=('sam2.1_hiera_tiny.pt',))
    else:
        raise SystemExit('Expected data, model, assets, grounding or tracking')
