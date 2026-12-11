"""八通道 GF(2) 线性关系：约化阶梯基（RREF）。

每张观测由掩码 ``mask``（8 位）与一段 4096 字节的逐字节异或结果组成，
可理解为 GF(2) 上一个行向量 + 一个取值。所有相容观测构成一个线性空间；
本模块以约化阶梯形（reduced row echelon form）维护其基。

基行按主元（pivot，即掩码最高置位通道）升序存放，且每个主元列在
其余行中全部为 0。因此：

* 通道 ``i`` 能被唯一确定，当且仅当基中存在掩码恰为 ``1 << i`` 的行，
  该行的取值即通道 ``i`` 的完整原样；
* 插入一条观测是幂等的：线性相关的观测不会改变基。
"""

PAGE_SIZE = 4096
CHANNELS = 8
FULL_MASK = (1 << CHANNELS) - 1


def xor_bytes(a, b):
    """两段等长 bytes 逐字节异或。"""
    return (int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).to_bytes(
        len(a), "big"
    )


def insert(rows, mask, data):
    """把观测 ``(mask, data)`` 插入基行列表，原地维护 RREF。

    ``rows`` 按主元升序排列。返回 True 表示基增加了一行（观测线性无关），
    False 表示该观测已可由现有基张成、无任何变化。

    标准 RREF 增量算法：先用现有主元行消去新行中的对应列；若仍非零，
    新行带着新主元加入，随后双向消元——高主元行消去该新列、新行消去
    低主元列——保持“每个主元列只在自己的主元行中为 1”。
    """
    cur_m = mask
    cur_d = data

    # 阶段一：向上消元（与现有主元行做异或），直到 cur 为空或成为
    # 一个当前没有主元的新行。
    while cur_m:
        pivot = cur_m.bit_length() - 1
        match = None
        for m, d in rows:
            if m.bit_length() - 1 == pivot:
                match = (m, d)
                break
        if match is None:
            break
        m, d = match
        cur_m ^= m
        cur_d = xor_bytes(cur_d, d)
    if cur_m == 0:
        return False
    pivot = cur_m.bit_length() - 1

    # 阶段二：先用低主元行把新行的低位列消净。
    for m, d in rows:
        p = m.bit_length() - 1
        if p < pivot and (cur_m & (1 << p)):
            cur_m ^= m
            cur_d = xor_bytes(cur_d, d)

    # 再按主元序插入；高主元行消去新主元列，保证主元列唯一。
    new_rows = []
    placed = False
    for m, d in rows:
        p = m.bit_length() - 1
        if not placed and p > pivot:
            new_rows.append((cur_m, cur_d))
            placed = True
        if p > pivot and (m & (1 << pivot)):
            m ^= cur_m
            d = xor_bytes(d, cur_d)
        new_rows.append((m, d))
    if not placed:
        new_rows.append((cur_m, cur_d))
    rows[:] = new_rows
    return True


def span_masks(rows):
    """返回基行张成的全部非零掩码（行空间），按整数升序。"""
    reachable = {0}
    for m, _d in rows:
        reachable |= {s ^ m for s in reachable}
    return sorted(reachable - {0})
