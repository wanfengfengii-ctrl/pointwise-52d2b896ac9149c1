"""文件页端口：把整页读写映射到一个二进制文件。

空卡与空洞按零页计；``write`` 覆写整页并可向高页号扩展，返回即持久
（每次写后 fsync）。文件 IO 由一把互斥锁保护，支持两个线程并发读写。

为故障演示提供两个一次性闸门（正常使用时保持 ``None``）：

* ``data_gate``：在对页号 ``gate_page``（缺省为第一个 >= 2 的写页）
  的写入落稳前 2048 字节后阻塞，直到 :meth:`release` 放行；
* ``root_gate``：在下一次根页（页号 0/1）写入前阻塞，由
  :meth:`release_root` 放行。
"""

import os
import threading

from .basis import PAGE_SIZE


class FileCard:
    def __init__(self, path, data_gate=None, root_gate=None, gate_page=None,
                 on_data_gate=None, on_root_gate=None):
        self._path = path
        # RLock：闸门等待需要在持锁线程里临时让出再重新获得。
        self._io = threading.RLock()
        self._data_gate = data_gate
        self._root_gate = root_gate
        self._gate_page = gate_page
        # 到达回调：闸门阻塞的瞬间调用，用于让另一线程知道暂停已发生。
        self._on_data_gate = on_data_gate
        self._on_root_gate = on_root_gate
        self._data_gate_armed = data_gate is not None
        self._root_gate_armed = False  # 根闸门默认不武装，需要时显式打开
        # 文件不存在则创建，存在则原样打开（重开旧卡）。
        self._fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)

    def arm_root_gate(self):
        """武装根闸门：下一次根页写将阻塞，直到 :meth:`release_root`。"""
        if self._root_gate is not None:
            self._root_gate_armed = True

    @property
    def path(self):
        return self._path

    def pages(self):
        with self._io:
            size = os.fstat(self._fd).st_size
        return (size + PAGE_SIZE - 1) // PAGE_SIZE

    def read(self, idx):
        if idx < 0:
            raise IndexError("negative page index")
        with self._io:
            os.lseek(self._fd, idx * PAGE_SIZE, os.SEEK_SET)
            chunk = os.read(self._fd, PAGE_SIZE)
        if len(chunk) < PAGE_SIZE:
            chunk += b"\x00" * (PAGE_SIZE - len(chunk))
        return chunk

    def write(self, idx, page):
        if idx < 0:
            raise IndexError("negative page index")
        if not isinstance(page, (bytes, bytearray)) or len(page) != PAGE_SIZE:
            raise ValueError("write expects one whole 4096-byte page")
        page = bytes(page)
        with self._io:
            if idx in (0, 1):
                if self._root_gate_armed:
                    self._root_gate_armed = False
                    if self._on_root_gate is not None:
                        self._on_root_gate()
                    gate = self._root_gate
                    self._io.release()
                    try:
                        gate.wait()
                    finally:
                        self._io.acquire()
                os.lseek(self._fd, idx * PAGE_SIZE, os.SEEK_SET)
                os.write(self._fd, page)
                os.fsync(self._fd)
                return

            target = self._gate_page
            if target is None:
                target = -1  # 未指定目标页：不拦截任何写。
            if (
                self._data_gate is not None
                and self._data_gate_armed
                and idx == target
            ):
                # 真实的半页写：先落 2048 字节并 fsync，再在锁内等待；
                # 等待期间释放 IO 锁，其它页的读写照常进行。
                self._data_gate_armed = False
                half = PAGE_SIZE // 2
                os.lseek(self._fd, idx * PAGE_SIZE, os.SEEK_SET)
                os.write(self._fd, page[:half])
                os.fsync(self._fd)
                if self._on_data_gate is not None:
                    self._on_data_gate()
                gate = self._data_gate
                self._io.release()
                try:
                    gate.wait()
                finally:
                    self._io.acquire()
                os.lseek(self._fd, idx * PAGE_SIZE + half, os.SEEK_SET)
                os.write(self._fd, page[half:])
            else:
                os.lseek(self._fd, idx * PAGE_SIZE, os.SEEK_SET)
                os.write(self._fd, page)
            os.fsync(self._fd)

    def sync(self):
        with self._io:
            os.fsync(self._fd)

    def release(self):
        """放行半页写闸门（可重复调用）。"""
        if self._data_gate is not None:
            self._data_gate.set()

    def release_root(self):
        """放行根页写闸门（可重复调用）。"""
        if self._root_gate is not None:
            self._root_gate.set()

    def close(self):
        with self._io:
            if self._fd is not None:
                os.fsync(self._fd)
                os.close(self._fd)
                self._fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
