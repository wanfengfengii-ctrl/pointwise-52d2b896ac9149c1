"""测试辅助：线程安全的内存页端口，可模拟中断的半截写。"""

import threading

from foldcard.basis import PAGE_SIZE


class MemCard:
    def __init__(self):
        self._pages = {}
        self._lock = threading.RLock()
        self.torn = False  # 置 True 后，每次 write 只落前若干字节
        self.torn_len = 100

    def pages(self):
        with self._lock:
            return max(self._pages.keys(), default=-1) + 1

    def read(self, idx):
        with self._lock:
            page = self._pages.get(idx, b"\x00" * PAGE_SIZE)
        if len(page) < PAGE_SIZE:
            page = page + b"\x00" * (PAGE_SIZE - len(page))
        return page

    def write(self, idx, page):
        assert len(page) == PAGE_SIZE
        with self._lock:
            if self.torn:
                self._pages[idx] = bytes(page[: self.torn_len])
            else:
                self._pages[idx] = bytes(page)

    def sync(self):
        pass
