"""Bounded, direct mirror byte ranges for metadata audits, without full files."""
import io
from threading import Lock
from urllib.parse import urljoin, urlsplit

import requests

from mirror_network import configure_direct_mirror


class RangeBudgetExceeded(RuntimeError):
    pass


class RangeBudget:
    def __init__(self, limit_bytes):
        self.limit_bytes = limit_bytes
        self.reserved_bytes = 0
        self._lock = Lock()

    def reserve(self, size):
        with self._lock:
            if self.reserved_bytes + size > self.limit_bytes:
                raise RangeBudgetExceeded('Shared range-read budget exhausted')
            self.reserved_bytes += size


class MirrorRangeReader(io.RawIOBase):
    """Seekable cached reader; each instance and the entire audit have caps.

    Redirects are limited to the mirror and its previously approved CAS bridge.
    Signed redirect URLs remain private to this object and are never logged.
    Failed requests retain their reservation, making the shared cap conservative.
    """
    _HOSTS = {'hf-mirror.com', 'cas-bridge.xethub.hf.co'}

    def __init__(self, mirror_url, size, budget, limit_bytes=2 * 1024**2):
        super().__init__()
        configure_direct_mirror()
        self._session = requests.Session()
        self._session.trust_env = False
        if urlsplit(mirror_url).hostname != 'hf-mirror.com':
            raise ValueError('Source must originate at hf-mirror.com')
        self._url = mirror_url
        self.size = size
        self.budget = budget
        self.limit_bytes = limit_bytes
        self.reserved_bytes = 0
        self.received_bytes = 0
        self._position = 0
        self._cache = {}
        self._block_size = 32768

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._position

    def seek(self, offset, whence=0):
        origin = {0: 0, 1: self._position, 2: self.size}[whence]
        position = origin + offset
        if position < 0:
            raise ValueError('Negative seek')
        self._position = position
        return position

    def _block(self, index):
        if index in self._cache:
            return self._cache[index]
        start = index * self._block_size
        stop = min(start + self._block_size, self.size)
        size = stop - start
        if self.reserved_bytes + size > self.limit_bytes:
            raise RangeBudgetExceeded('Per-file range-read budget exhausted')
        self.budget.reserve(size)
        self.reserved_bytes += size
        url = self._url
        for _ in range(5):
            parts = urlsplit(url)
            if parts.scheme != 'https' or parts.hostname not in self._HOSTS:
                raise ValueError('Redirect outside approved mirror hosts')
            response = self._session.get(
                url, headers={'Range': f'bytes={start}-{stop - 1}',
                              'Accept-Encoding': 'identity'},
                timeout=30, stream=True, allow_redirects=False)
            try:
                if response.status_code in (301, 302, 303, 307, 308):
                    url = urljoin(url, response.headers['Location'])
                    continue
                if response.status_code != 206:
                    raise ValueError(f'Range response status {response.status_code}')
                expected = f'bytes {start}-{stop - 1}/{self.size}'
                if response.headers.get('Content-Range') != expected:
                    raise ValueError('Unexpected Content-Range')
                if int(response.headers.get('Content-Length', -1)) != size:
                    raise ValueError('Unexpected Content-Length')
                block = response.raw.read(size)
                self.received_bytes += len(block)
                if len(block) != size:
                    raise ValueError('Unexpected range payload length')
                self._url = url
                self._cache[index] = block
                return block
            finally:
                response.close()
        raise ValueError('Too many mirror redirects')

    def read(self, size=-1):
        if size < 0:
            raise ValueError('Whole-file reads are forbidden')
        end = min(self.size, self._position + size)
        chunks = []
        while self._position < end:
            index = self._position // self._block_size
            block = self._block(index)
            offset = self._position % self._block_size
            count = min(end - self._position, len(block) - offset)
            chunks.append(block[offset:offset + count])
            self._position += count
        return b''.join(chunks)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        self._session.close()
        super().close()
