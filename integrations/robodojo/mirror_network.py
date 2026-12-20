"""Process-local mirror routing without inherited user proxy traffic."""
import os

PROXY_VARIABLES = ('ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy',
                   'HTTPS_PROXY', 'https_proxy')


def configure_direct_mirror():
    for name in PROXY_VARIABLES:
        os.environ.pop(name, None)
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    os.environ['HF_HUB_DISABLE_XET'] = '1'
