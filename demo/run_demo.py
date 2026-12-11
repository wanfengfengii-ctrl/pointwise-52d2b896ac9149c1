"""端到端故障演示入口。

复现题目要求的完整交接现场：

1. 甲卡持有掩码 6（66）、7（77），乙卡持有掩码 3（33）、5（55），
   两站只交换 offer/pack 两件 bytes；
2. 乙站子进程里合盘线程在首个行页写落稳前 2048 字节后真实暂停，
   采录线程在暂停期间完成掩码 8（88）的 put 并读回；
3. 合盘走到切根前的第二闸门时，父进程 SIGKILL 强停子进程；
4. 冷开同一目录：已确认的 88 仍在，未答的包整包无效；
5. 重送原包完成交接，按 [2,0,2,1] 读回 44/11/44/22 四页。

每一步都做断言，任何不符即以非零退出。
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foldcard import FoldCard, FileCard, wire
from foldcard.basis import PAGE_SIZE, xor_bytes

HERE = os.path.dirname(os.path.abspath(__file__))


def fill(value):
    return bytes([value]) * PAGE_SIZE


def waveform(page):
    """整页波形摘要：首字节、末字节、不同字节种数。"""
    distinct = len(set(page))
    return f"0x{page[0]:02x}..0x{page[-1]:02x}/{distinct}种字节"


def wait_state(path, phase, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with open(path, encoding="utf-8") as f:
                state = json.load(f)
            if state.get("phase") == phase:
                return state
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(0.02)
    raise RuntimeError(f"timed out waiting for phase {phase!r}")


def main():
    with tempfile.TemporaryDirectory(prefix="foldcard-demo-") as workdir:
        card_a = os.path.join(workdir, "card-a.bin")
        card_b = os.path.join(workdir, "card-b.bin")
        packet_path = os.path.join(workdir, "packet.bin")
        state_path = os.path.join(workdir, "worker-state.json")

        # --- 甲站：独立采录 6/7，并按乙站现况回包 ---------------------
        a = FoldCard(FileCard(card_a))
        a.put(6, fill(0x66))
        a.put(7, fill(0x77))

        # 乙站卡由子进程建库；这里先签发现况（空卡 offer）。
        offer_seed = FoldCard(FileCard(card_b)).offer()
        packet = a.pack(offer_seed)
        _seq, pack_rows = wire.decode_pack(packet)
        with open(packet_path, "wb") as f:
            f.write(packet)

        print(f"[交接] offer 现况 {len(offer_seed)} 字节（上限 128）")
        print(f"[交接] pack 回包 {len(packet)} 字节，"
              f"含 {len(pack_rows)} 条新增独立观测；"
              f"128+4096*d 上限 = {wire.pack_size_limit(len(pack_rows))}")
        assert len(offer_seed) <= 128
        assert len(packet) <= wire.pack_size_limit(len(pack_rows))

        # --- 子进程：半页写暂停 + 并发采录 + 根前强停 -----------------
        worker = subprocess.Popen(
            [sys.executable, "-B", os.path.join(HERE, "worker.py"), workdir]
        )
        try:
            paused = wait_state(state_path, "paused")
            assert paused["readback_channel3_is_88"]
            assert paused["merge_thread_alive"]
            print(f"[暂停] 合盘首个行页写落稳前 2048 字节后挂起；"
                  f"采录线程已完成掩码 8 的 put 并读回通道 3 = 整页 88")

            root_gate = wait_state(state_path, "root_gate")
            assert root_gate["readback_channel3_is_88"]
            assert root_gate["channels_012_still_unreadable"]
            assert root_gate["reader_saw_consistent_snapshots"]
            assert root_gate["merge_errors"] == []
            print("[暂停] 行页已落稳、根页未切换；期间所有 read 只见"
                  "整包生效前/后的一致快照，通道 0/1/2 仍不可读")

            # --- 强停：SIGKILL，子进程没有任何清理机会 ----------------
            worker.send_signal(signal.SIGKILL)
            worker.wait(timeout=10)
            assert worker.returncode != 0
            print(f"[强停] 子进程被 SIGKILL 杀死（退出码 {worker.returncode}），"
                  "回包尚未切根")
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()

        # --- 冷开同一目录：已确认采录有效，失答包整包无 ---------------
        cold = FoldCard(FileCard(card_b))
        cold_read = cold.read([0, 1, 2, 3])
        print("[冷开] read([0,1,2,3]) =",
              [None if p is None else waveform(p) for p in cold_read])
        assert cold_read[:3] == [None, None, None]
        assert cold_read[3] == fill(0x88)

        # --- 重送原包：同一 bytes 可重复签收，交接完成 ----------------
        with open(packet_path, "rb") as f:
            same_packet = f.read()
        cold.accept(same_packet)
        final = cold.read([2, 0, 2, 1])
        print("[重送] read([2,0,2,1]) =",
              [None if p is None else waveform(p) for p in final])
        expected = [fill(0x44), fill(0x11), fill(0x44), fill(0x22)]
        assert final == expected, "重送后读回波形与题目给定值不符"

        # 再验一次内部一致性：44 = 33 ^ 77、11 = 33 ^ 22、22 = 11 ^ 33。
        assert xor_bytes(fill(0x33), fill(0x77)) == fill(0x44)
        # 重开同一目录，状态持久。
        reopened = FoldCard(FileCard(card_b))
        assert reopened.read([2, 0, 2, 1]) == expected

        print("[完成] 拔走甲卡后，乙卡单独保有双方观测能证明的全部关系")
        return 0


if __name__ == "__main__":
    sys.exit(main())
