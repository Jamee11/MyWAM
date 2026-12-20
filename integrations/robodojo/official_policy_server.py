"""Local-only official policy service for independent native simulation tests."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

from mirror_network import configure_direct_mirror
configure_direct_mirror()
from official_adapter_smoke import HERE, load_official_policy

sys.path.insert(0, str(HERE / 'RoboDojo/XPolicyLab'))
from client_server.ws.model_server import PolicyServer, PolicyServerConfig

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--port', type=int, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)


async def main():
    policy, placement = load_official_policy()
    server = PolicyServer(policy, PolicyServerConfig(host='127.0.0.1', port=args.port))
    await server.start()
    ready = dict(pid=os.getpid(), url=server.url, placement=placement,
                 checkpoint='assets/OpenWAM-Alpha-Sim-RoboDojo',
                 cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                 allow_dummy_policy=False, denoise_steps=10, cfg_scale=1,
                 scope='Pinned official adapter/checkpoint; localhost native simulation only')
    (args.output / 'ready.json').write_text(json.dumps(ready, indent=2) + '\n')
    print(json.dumps(ready, indent=2), flush=True)
    await server.serve_forever()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
