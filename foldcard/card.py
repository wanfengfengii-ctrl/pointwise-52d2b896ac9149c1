"""卡对象：观测登记、一致读取、两站交接与崩溃安全提交。

持久化采用只追加（append-only）布局：每次 RREF 合并产生的新行写入
全新页号，旧行页一个字节都不改写；根页双槽轮转，每个完整根都引用
一组完整可读的行页。因此提交中途的任意截断/半截写只会留下不被任何
根引用的孤儿页，上一次完整提交始终可恢复。
"""

import threading

from . import wire
from .basis import PAGE_SIZE, CHANNELS, FULL_MASK, insert
from .store import (
    ROOT_SLOTS,
    build_header_page,
    build_root_page,
    load_root,
)


def open(card):
    """打开新卡或重开旧卡。空卡（含空洞）得到零状态。"""
    return FoldCard(card)


class FoldCard:
    """通过页端口 ``card`` 持久化的一张观测卡。"""

    def __init__(self, card):
        self._port = card
        # _state 串行化 RREF 合并与根提交；新行页写在锁外进行，不阻塞
        # 其它线程的页写。页号从只增高水位分配，并发提交互不重叠。
        self._state = threading.RLock()
        rows, entries, seq, free, last_slot = load_root(card)
        self._rows = rows              # [(mask, data)]，完整 RREF
        # 物理页池：每个已落盘行有不可变页；根按 (mask, data) 引用。
        # RREF 消元只改逻辑基，永不覆写物理页。
        self._pool = {(mask, data): hidx
                      for (hidx, mask), (m2, data) in zip(entries, rows)}
        self._seq = seq
        self._hwm = free
        self._last_slot = last_slot

    @property
    def _lock(self):
        # 供测试与只读快照使用的状态锁。
        return self._state

    # ------------------------------------------------------------------ put
    def put(self, mask, data):
        """登记一条观测并在持久确认后返回。

        mask 的第 i 位选中通道 i；data 是所选通道原样的逐字节异或。
        上游保证相容且可重复报送，重复（线性相关）报送直接确认返回。
        mask 不是 1..255 的整数或 data 长度不为 4096 时抛 ValueError，
        且不触碰卡上任何字节。
        """
        if isinstance(mask, bool) or not isinstance(mask, int):
            raise ValueError("mask must be an integer in 1..255")
        if not (1 <= mask <= FULL_MASK):
            raise ValueError("mask must be an integer in 1..255")
        if isinstance(data, str) or not isinstance(data, (bytes, bytearray)):
            raise ValueError("data must be 4096 bytes")
        if len(data) != PAGE_SIZE:
            raise ValueError("data length must be 4096 bytes")
        self._commit([(mask, bytes(data))])

    # ----------------------------------------------------------------- read
    def read(self, ids):
        """按给定顺序返回读取结果列表，可重复、可乱序。

        一次读取中的各项取自同一时点（同一基快照）：能唯一确定的通道
        返回完整原样，其余返回 None。通道号取 0..7。
        """
        normalized = []
        for ch in ids:
            if isinstance(ch, bool) or not isinstance(ch, int) or not (
                0 <= ch < CHANNELS
            ):
                raise ValueError("channel ids must be integers in 0..7")
            normalized.append(ch)
        with self._lock:
            snapshot = list(self._rows)
        known = {m: d for m, d in snapshot}
        return [known.get(1 << ch) for ch in normalized]

    # -------------------------------------------------------------- handover
    def offer(self):
        """乙站签发的现况 bytes（至多 128 字节）。"""
        with self._lock:
            masks = [m for m, _d in self._rows]
            seq = self._seq
        return wire.encode_offer(seq, masks)

    def pack(self, snapshot):
        """停采的甲站针对乙站现况回包，只含真正新增的线性无关基行。"""
        seq, masks = wire.decode_offer(snapshot)
        # 用现况掩码重建乙卡行空间（只看掩码，不涉及取值）。
        reachable = {0}
        for m in masks:
            reachable |= {s ^ m for s in reachable}
        with self._lock:
            mine = list(self._rows)
        chosen = []
        for m, d in mine:
            if m in reachable:
                continue
            chosen.append((m, d))
            reachable |= {s ^ m for s in reachable}
        return wire.encode_pack(seq, chosen)

    def accept(self, packet):
        """乙站签收回包并持久化；同一旧包可重复签收。"""
        _seq, rows = wire.decode_pack(packet)
        self._commit(rows)

    # ------------------------------------------------------------- internals
    def _commit(self, observations):
        """把若干观测并入 RREF 并做一次崩溃安全的只追加提交。

        物理页只追加、不可变：已落盘行进入页池并可被后续根反复引用；
        RREF 消元产生的新行才分配新页。阶段一持状态锁合并与预留，
        阶段二锁外写新页（不阻塞其它线程的页写），阶段三持锁切根。
        """
        port = self._port

        while True:
            with self._state:
                base_seq = self._seq
                new_rows = list(self._rows)
                added = False
                for mask, data in observations:
                    if insert(new_rows, mask, data):
                        added = True
                if not added:
                    # 相对当前最新基仍线性相关：幂等确认，不产生任何写。
                    return
                # 需要新页的，只是页池里还没有的行；其余沿用旧物理页。
                fresh = [row for row in new_rows if row not in self._pool]
                reserved_from = self._hwm
                alloc = reserved_from + 2 * len(fresh)
                fresh_plans = []
                cur = reserved_from
                for _m, _d in fresh:
                    fresh_plans.append((cur, cur + 1))
                    cur += 2
                self._hwm = alloc
                # 完整根条目：每条新基行都能在（旧或新的）物理页找到。
                new_pool = dict(self._pool)
                new_pool.update(
                    {row: hidx for row, (hidx, _d2) in zip(fresh, fresh_plans)}
                )
                root_entries = [(new_pool[(mask, data)], mask)
                                for mask, data in new_rows]

            # 锁外：只写全新的行页，旧页一字节不动。
            images = []
            for (hidx, didx), (mask, data) in zip(fresh_plans, fresh):
                images.append((hidx, build_header_page(didx, mask)))
                images.append((didx, data))
            for idx, page in images:
                port.write(idx, page)
            self._sync()

            with self._state:
                if self._seq != base_seq:
                    # 锁外期间赢家已切根：本批成为孤儿页，整体重试。
                    continue
                slot = ROOT_SLOTS[(self._last_slot + 1) % len(ROOT_SLOTS)]
                root = build_root_page(self._seq + 1, alloc, root_entries)
                port.write(slot, root)
                self._sync()
                self._rows = new_rows
                self._pool = new_pool
                self._seq += 1
                self._last_slot = slot
                return

    def _sync(self):
        sync = getattr(self._port, "sync", None)
        if callable(sync):
            sync()
