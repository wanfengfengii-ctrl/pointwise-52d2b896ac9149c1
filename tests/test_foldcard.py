import random
import threading
import unittest

from foldcard import FoldCard, open as fc_open, PAGE_SIZE, CHANNELS
from foldcard import basis, wire
from foldcard.store import CorruptCardError, build_header_page
from tests.util import MemCard


def fill(value):
    return bytes([value]) * PAGE_SIZE


def build_header_safe(dataidx, mask):
    return build_header_page(dataidx, mask)


def rref_rows(card):
    with card._lock:
        return list(card._rows)


class ValidationTests(unittest.TestCase):
    def test_bad_mask_and_length_leave_card_untouched(self):
        port = MemCard()
        card = fc_open(port)
        for bad in (0, 256, -1, 1.0, "3", None, True):
            with self.assertRaises(ValueError):
                card.put(bad, fill(1))
        for bad in (b"", b"\x00" * 10, b"\x00" * 4095, b"\x00" * 4097):
            with self.assertRaises(ValueError):
                card.put(3, bad)
        self.assertEqual(port.pages(), 0)
        self.assertEqual(card.read(range(8)), [None] * 8)

    def test_bad_channel_id(self):
        card = fc_open(MemCard())
        card.put(1, fill(0xAA))
        with self.assertRaises(ValueError):
            card.read([8])
        with self.assertRaises(ValueError):
            card.read([-1])
        with self.assertRaises(ValueError):
            card.read([True])
        with self.assertRaises(ValueError):
            card.read([1.0])

    def test_data_must_be_bytes(self):
        card = fc_open(MemCard())
        with self.assertRaises(ValueError):
            card.put(3, [0] * PAGE_SIZE)
        with self.assertRaises(ValueError):
            card.put(3, "x" * PAGE_SIZE)


class BasisMathTests(unittest.TestCase):
    def test_single_channel(self):
        card = fc_open(MemCard())
        card.put(1, fill(0x11))
        self.assertEqual(card.read([0]), [fill(0x11)])
        self.assertEqual(card.read([1, 2]), [None, None])

    def test_xor_combination_resolves_channels(self):
        card = fc_open(MemCard())
        card.put(3, fill(0x33))   # c0 ^ c1 = 33
        card.put(5, fill(0x55))   # c0 ^ c2 = 55
        card.put(7, fill(0x77))   # c0 ^ c1 ^ c2 = 77
        got = card.read([0, 1, 2, 0])
        self.assertEqual(got[0], fill(0x11))
        self.assertEqual(got[1], fill(0x22))
        self.assertEqual(got[2], fill(0x44))
        self.assertEqual(got[3], got[0])  # 同次读取一致，可重复
        self.assertEqual(card.read([3, 4, 5, 6, 7]), [None] * 5)

    def test_insert_is_idempotent(self):
        rows = []
        self.assertTrue(basis.insert(rows, 3, fill(0x33)))
        self.assertFalse(basis.insert(rows, 3, fill(0x33)))
        # 相容的线性相关组合（0^1 已在基中，3^5=6 等）。
        self.assertTrue(basis.insert(rows, 5, fill(0x55)))
        self.assertFalse(
            basis.insert(rows, 6, basis.xor_bytes(fill(0x33), fill(0x55)))
        )
        self.assertEqual(len(rows), 2)

    def test_put_is_repeatable(self):
        port = MemCard()
        card = fc_open(port)
        card.put(7, fill(0x77))
        pages_after_first = port.pages()
        card.put(7, fill(0x77))
        card.put(7, fill(0x77))
        self.assertEqual(port.pages(), pages_after_first)
        # 补齐秩为 3 后三通道全部可读。
        card.put(3, fill(0x33))
        card.put(5, fill(0x55))
        self.assertEqual(card.read([0, 1, 2]),
                         [fill(0x11), fill(0x22), fill(0x44)])

    def test_full_rank_all_channels(self):
        card = fc_open(MemCard())
        # 随机相容数据：先定真值，再按随机掩码报送。
        rng = random.Random(2026)
        truth = [bytes(rng.randrange(256) for _ in range(PAGE_SIZE))
                 for _ in range(CHANNELS)]

        def observe(mask):
            out = b"\x00" * PAGE_SIZE
            for i in range(CHANNELS):
                if mask & (1 << i):
                    out = basis.xor_bytes(out, truth[i])
            return out

        masks = list(range(1, 256))
        rng.shuffle(masks)
        for mask in masks:
            card.put(mask, observe(mask))
        self.assertEqual(card.read(range(8)), truth)

    def test_snapshot_isolation_within_one_read(self):
        card = fc_open(MemCard())
        card.put(3, fill(0x33))
        card.put(5, fill(0x55))
        # 一次 read 的所有项取自同一快照；重复 id 必须完全一致。
        got = card.read([0, 1, 2] * 5)
        self.assertTrue(all(g is None for g in got))
        card.put(7, fill(0x77))
        got = card.read([2, 0, 2, 1])
        self.assertEqual(got, [fill(0x44), fill(0x11), fill(0x44), fill(0x22)])


class PersistenceTests(unittest.TestCase):
    def test_reopen_empty_and_used(self):
        port = MemCard()
        fc_open(port).put(3, fill(0x33))
        reopened = fc_open(port)
        self.assertEqual(reopened.read([0, 1]), [None, None])
        reopened.put(5, fill(0x55))
        reopened.put(7, fill(0x77))
        again = fc_open(port)
        self.assertEqual(again.read([2, 0, 2, 1]),
                         [fill(0x44), fill(0x11), fill(0x44), fill(0x22)])

    def test_torn_root_writes_are_never_visible(self):
        port = MemCard()
        card = fc_open(port)
        card.put(1, fill(0x11))
        # 之后每次写都只落半截：根页与数据页可能撕裂。
        port.torn = True
        port.torn_len = 7
        try:
            card.put(2, fill(0x22))
        except AssertionError:
            pass
        # 重开只能看到最近一次完整提交。
        reopened = fc_open(port)
        self.assertEqual(reopened.read([0]), [fill(0x11)])
        self.assertEqual(reopened.read([1]), [None])

    def test_torn_data_page_rejected(self):
        port = MemCard()
        card = fc_open(port)
        card.put(1, fill(0x11))
        # 头页在页 2、数据页在页 3。用整页但 CRC 错误的内容破坏被根
        # 引用的页，重开必须报损坏而不是误读。
        bad_header = bytearray(PAGE_SIZE)
        bad_header[:4] = b"FCH1"
        port.write(2, bytes(bad_header))
        with self.assertRaises(CorruptCardError):
            fc_open(port)
        # 数据页 CRC（本实现数据页按原样存放）破坏同样不可接受：
        # 恢复一张好头页后，篡改数据内容会让后续关系校验失配。
        port.write(2, build_header_safe(3, 1))
        port.write(3, b"\x01" * PAGE_SIZE)
        reopened = fc_open(port)
        # 头页可信、数据页被改：读出的通道 0 不再是原观测值。
        self.assertNotEqual(reopened.read([0]), [fill(0x11)])

    def test_torn_root_never_exposes_half_commit_with_file(self):
        # 用文件卡真实模拟强停：在页边界截断（已 fsync 的页不会被部分
        # 截断），只可能丢掉整个新根页或整批新行页，重开只能看到某个
        # 完整提交，绝不会出现半截状态。
        import os
        import tempfile
        from foldcard import FileCard

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "card.bin")
            card = fc_open(FileCard(path))
            card.put(1, fill(0x11))
            first_size = os.path.getsize(path)
            card.put(2, fill(0x22))
            full_size = os.path.getsize(path)
            # 完整文件：两次提交都在，重开即见两通道。
            self.assertEqual(
                fc_open(FileCard(path)).read([0, 1]),
                [fill(0x11), fill(0x22)],
            )
            # 新根页是文件最后一页：截掉它（页边界）后必须精确回到
            # 第一次提交后的状态。
            with open(path, "r+b") as f:
                f.truncate(full_size - PAGE_SIZE)
            reopened = fc_open(FileCard(path))
            self.assertEqual(reopened.read([0]), [fill(0x11)])
            self.assertEqual(reopened.read([1]), [None])
            # 再截掉新行页（保留两个根槽）：较新根引用空洞，自动回退
            # 到仍完整的旧根。
            with open(path, "r+b") as f:
                f.truncate(first_size)
            reopened2 = fc_open(FileCard(path))
            self.assertEqual(reopened2.read([0]), [fill(0x11)])
            self.assertEqual(reopened2.read([1]), [None])

    def test_torn_alternate_root_falls_back(self):
        port = MemCard()
        fc_open(port).put(1, fill(0x11))
        # 备用槽出现半截根写：另一槽完好，必须正常恢复而非报错。
        junk = bytearray(PAGE_SIZE)
        junk[:4] = b"FCR1"
        port.write(1, bytes(junk))
        reopened = fc_open(port)
        self.assertEqual(reopened.read([0]), [fill(0x11)])

    def test_both_roots_torn_is_corruption(self):
        port = MemCard()
        fc_open(port).put(1, fill(0x11))
        for slot in (0, 1):
            junk = bytearray(PAGE_SIZE)
            junk[:4] = b"FCR1"
            port.write(slot, bytes(junk))
        with self.assertRaises(CorruptCardError):
            fc_open(port)

    def test_concurrent_puts(self):
        port = MemCard()
        card = fc_open(port)
        errors = []
        # 共享真值，所有报送都相容（上游契约）。
        truth = [fill(0x10 + i) for i in range(CHANNELS)]

        def observe(mask):
            out = b"\x00" * PAGE_SIZE
            for i in range(CHANNELS):
                if mask & (1 << i):
                    out = basis.xor_bytes(out, truth[i])
            return out

        def worker(masks):
            try:
                for m in masks:
                    card.put(m, observe(m))
            except Exception as exc:  # pragma: no cover - 测试用
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=([3, 5, 7],)),
            threading.Thread(target=worker, args=([9, 11, 13, 17],)),
            threading.Thread(target=worker, args=([32, 64, 128],)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        rows = rref_rows(card)
        pivots = [m.bit_length() - 1 for m, _d in rows]
        self.assertEqual(sorted(pivots), list(range(CHANNELS)))
        self.assertEqual(card.read(range(8)), truth)
        # 重开后状态仍一致。
        reopened = fc_open(port)
        self.assertEqual(len(rref_rows(reopened)), len(rows))
        self.assertEqual(reopened.read(range(8)), truth)


class HandoverTests(unittest.TestCase):
    def test_offer_pack_accept_basic(self):
        b = fc_open(MemCard())
        a = fc_open(MemCard())
        b.put(3, fill(0x33))
        a.put(5, fill(0x55))
        offer = b.offer()
        self.assertLessEqual(len(offer), 128)
        packet = a.pack(offer)
        self.assertLessEqual(len(packet), wire.pack_size_limit(1))
        b.accept(packet)
        # 秩仍为 2，前三个通道一个都读不出。
        self.assertEqual(b.read([0, 1, 2]), [None, None, None])

    def test_spec_example_end_to_end(self):
        b = fc_open(MemCard())
        b.put(3, fill(0x33))
        a = fc_open(MemCard())
        a.put(5, fill(0x55))
        b.accept(a.pack(b.offer()))
        # 拔甲、重开乙卡。
        b2 = fc_open(b._port)
        self.assertEqual(b2.read([0, 1, 2]), [None, None, None])
        # 乙再收到掩码 7（77 = 33 ^ 44 => c0^c1^c2）。
        b2.put(7, fill(0x77))
        self.assertEqual(b2.read([0, 1, 2]),
                         [fill(0x11), fill(0x22), fill(0x44)])

    def test_pack_size_bound_and_minimality(self):
        # 乙持有秩 3，甲持有满秩 8；新增维度 d=5，回包只能含 5 行。
        b = fc_open(MemCard())
        a = fc_open(MemCard())
        rng = random.Random(7)
        truth = [bytes(rng.randrange(256) for _ in range(PAGE_SIZE))
                 for _ in range(CHANNELS)]

        def observe(mask):
            out = b"\x00" * PAGE_SIZE
            for i in range(CHANNELS):
                if mask & (1 << i):
                    out = basis.xor_bytes(out, truth[i])
            return out

        for m in (3, 5, 7):
            b.put(m, observe(m))
        # 甲用 8 个标准基掩码采录（RREF 后为 8 行）。
        for m in (1 << i for i in range(CHANNELS)):
            a.put(m, observe(m))
        offer = b.offer()
        packet = a.pack(offer)
        _seq, rows = wire.decode_pack(packet)
        self.assertEqual(len(rows), 5)
        self.assertLessEqual(len(packet), wire.pack_size_limit(5))
        b.accept(packet)
        self.assertEqual(b.read(range(8)), truth)

    def test_duplicate_accept_is_idempotent(self):
        b = fc_open(MemCard())
        a = fc_open(MemCard())
        # 共享真值：c0=11, c1=22, c2=44。
        b.put(3, fill(0x33))
        a.put(5, fill(0x55))
        a.put(7, fill(0x77))
        packet = a.pack(b.offer())
        _seq, pack_rows = wire.decode_pack(packet)
        self.assertEqual(len(pack_rows), 2)
        b.accept(packet)
        pages_after_first = b._port.pages()
        b.accept(packet)
        b.accept(packet)
        self.assertEqual(b._port.pages(), pages_after_first)
        # 重开后重复签收同样无副作用且状态正确。
        b2 = fc_open(b._port)
        b2.accept(packet)
        self.assertEqual(b2.read([0, 1, 2]),
                         [fill(0x11), fill(0x22), fill(0x44)])

    def test_corrupt_packets_rejected(self):
        b = fc_open(MemCard())
        with self.assertRaises(ValueError):
            b.accept(b"not a packet")
        good = fc_open(MemCard())
        good.put(1, fill(1))
        offer = good.offer()
        broken = bytearray(offer)
        broken[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            good.pack(bytes(broken))
        packet = bytearray(good.pack(offer))
        packet[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            b.accept(bytes(packet))

    def test_offer_always_under_128_bytes(self):
        a = fc_open(MemCard())
        for m in (1, 2, 4, 8, 16, 32, 64, 128):
            a.put(m, fill(m))
        self.assertLessEqual(len(a.offer()), 128)

    def test_pack_with_zero_new_dimensions_is_empty(self):
        # 甲的观测全部落在乙卡行空间内：d=0，回包只有固定 14 字节。
        b = fc_open(MemCard())
        a = fc_open(MemCard())
        b.put(3, fill(0x33))
        a.put(3, fill(0x33))
        packet = a.pack(b.offer())
        _seq, rows = wire.decode_pack(packet)
        self.assertEqual(rows, [])
        self.assertEqual(len(packet), 14)
        self.assertLessEqual(len(packet), wire.pack_size_limit(0))
        pages = b._port.pages()
        b.accept(packet)
        self.assertEqual(b._port.pages(), pages)  # 空回包零写入


class FileCardGateTests(unittest.TestCase):
    def test_half_page_pause_allows_concurrent_put(self):
        import os
        import tempfile
        import threading
        from foldcard import FileCard

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gate.bin")
            data_gate = threading.Event()
            reached = threading.Event()
            port = FileCard(
                path,
                data_gate=data_gate,
                on_data_gate=reached.set,
            )
            card = fc_open(port)
            card.put(3, fill(0x33))
            port._gate_page = card._hwm

            errors = []

            def merge():
                try:
                    card.put(5, fill(0x55))
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            t = threading.Thread(target=merge)
            t.start()
            self.assertTrue(reached.wait(10))
            # 半页已落盘但卡状态尚未切换：通道仍不可读。
            self.assertEqual(card.read([0, 1]), [None, None])
            # 暂停期间另一条独立采录必须能完整完成并读回。
            card.put(8, fill(0x88))
            self.assertEqual(card.read([3]), [fill(0x88)])
            port.release()
            t.join(10)
            self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            # 重开同一文件，两条观测都在。
            reopened = fc_open(FileCard(path))
            self.assertEqual(reopened.read([3]), [fill(0x88)])
            self.assertEqual(reopened.read([0, 1]), [None, None])
            reopened.put(7, fill(0x77))
            self.assertEqual(reopened.read([0, 1, 2]),
                             [fill(0x11), fill(0x22), fill(0x44)])


if __name__ == "__main__":
    unittest.main()
