"""演示工作子进程：在两张文件卡上跑采录线程与合盘线程。

确定性时序（两个闸门把窗口钉死，不依赖调度运气）：

1. 合盘线程对乙卡的第一次行页写在落稳前 2048 字节后停在数据闸门；
2. 主线程在此窗口完成掩码 8 的采录 ``put`` 并读回，同时忙轮询 read；
3. 主线程先武装根闸门、再放行数据闸门，于是合盘写完行页后必然停在
   根页写之前，不存在“武装太晚、合盘已切根”的竞态；
4. 主线程发布状态后挂起，由父进程 SIGKILL 强停，制造“失答的包整包
   有或无”的现场。

进程间用工作目录下的 JSON 文件交换状态。
"""

import json
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foldcard import FoldCard, FileCard
from foldcard.basis import PAGE_SIZE


def fill(value):
    return bytes([value]) * PAGE_SIZE


def main(workdir):
    state_path = os.path.join(workdir, "worker-state.json")

    def publish(state):
        tmp = state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f)
        os.replace(tmp, state_path)

    card_b = os.path.join(workdir, "card-b.bin")
    packet_path = os.path.join(workdir, "packet.bin")
    with open(packet_path, "rb") as f:
        packet = f.read()

    data_gate = threading.Event()
    root_gate = threading.Event()
    data_reached = threading.Event()
    root_reached = threading.Event()
    port = FileCard(
        card_b,
        data_gate=data_gate,
        root_gate=root_gate,
        on_data_gate=data_reached.set,
        on_root_gate=root_reached.set,
    )
    card = FoldCard(port)

    # 乙卡原有掩码 3（33）、5（55）。
    card.put(3, fill(0x33))
    card.put(5, fill(0x55))

    # 半页写闸门定向到合盘线程的首个新页，种子采录不受影响。
    port._gate_page = card._hwm

    merge_errors = []

    def merge_worker():
        try:
            card.accept(packet)          # 首次签收：依次过两个闸门
            card.accept(packet)          # 闸门已用尽，幂等无副作用
        except Exception as exc:        # pragma: no cover - 演示用
            merge_errors.append(repr(exc))

    merger = threading.Thread(target=merge_worker, name="merge", daemon=True)
    merger.start()

    # 窗口一：等合盘首个行页写落稳前半页并暂停。
    if not data_reached.wait(timeout=30):
        raise RuntimeError("data-page gate was never reached")

    # 暂停期间采录线程放行前必须完成 put 并读回。
    card.put(8, fill(0x88))
    readback = card.read([3])
    assert readback == [fill(0x88)], readback

    visible_during_pause = []
    stop = threading.Event()

    def reader():
        # 忙轮询：每次 read 都只能看到整包生效前或生效后的一致状态。
        while not stop.is_set():
            got = card.read([0, 1, 2, 3])
            assert got[3] == fill(0x88)          # 已确认采录始终可见
            assert got[0] is None and got[1] is None and got[2] is None
            visible_during_pause.append(tuple(g is not None for g in got))

    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()

    publish({
        "phase": "paused",
        "readback_channel3_is_88": readback == [fill(0x88)],
        "merge_thread_alive": merger.is_alive(),
    })

    # 根闸门等待时会持有库状态锁，因此所有 read 结论在武装前取好。
    snapshot = {
        "readback_channel3_is_88": card.read([3]) == [fill(0x88)],
        "channels_012_still_unreadable": card.read([0, 1, 2]) == [None] * 3,
        "reader_saw_consistent_snapshots": len(visible_during_pause) > 0,
    }
    stop.set()
    reader_thread.join(timeout=5)

    # 先武装根闸门，再放行数据闸门：合盘恢复后必然停在根页写之前。
    port.arm_root_gate()
    port.release()
    if not root_reached.wait(timeout=30):
        raise RuntimeError("root-page gate was never reached")

    publish({
        "phase": "root_gate",
        **snapshot,
        "merge_errors": merge_errors,
    })

    # 刻意不返回、不释放 root_gate：等父进程 SIGKILL 强停。
    threading.Event().wait()


if __name__ == "__main__":
    main(sys.argv[1])
