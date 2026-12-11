"""页端口上的物理布局与崩溃恢复。

页 0、1 是两个轮转的根页槽，每次提交写其中一个并把序列号加一；
其余页从页 2 起分配，每条基行占两页：一个头页 + 一个 4096 字节
数据页。所有结构页带 CRC32，重开时只承认校验完整的根页，因此
中断留下的任意长度半截写都不可能被当成有效状态。

根页（4096）::

    "FCR1" | ver u8 | seq u32 | free u32 | n u8 | rsv 3
    n * (hidx u32 | mask u8 | rsv u8*3)
    补零 ... | crc u32（页尾四字节）

头页（4096）::

    "FCH1" | ver u8 | dataidx u32 | mask u8 | rsv u8*2
    补零 ... | crc u32（页尾四字节）
"""

import struct
import zlib

from .basis import PAGE_SIZE, CHANNELS

ROOT_MAGIC = b"FCR1"
HDR_MAGIC = b"FCH1"
VERSION = 1
ROOT_SLOTS = (0, 1)
FIRST_DATA_PAGE = 2


class CorruptCardError(RuntimeError):
    """卡上存在无法解释的非零损坏页（非普通半截写）。"""


def _crc(body):
    return zlib.crc32(body) & 0xFFFFFFFF


def build_root_page(seq, free, entries):
    """构造根页。entries 为 ``(header_idx, mask)`` 序列。"""
    n = len(entries)
    head = struct.pack(">4sBIIB3x", ROOT_MAGIC, VERSION, seq, free, n)
    body = bytearray(head)
    for hidx, mask in entries:
        body += struct.pack(">IB3x", hidx, mask)
    if len(body) > PAGE_SIZE - 4:
        raise CorruptCardError("root page overflow")
    page = bytes(body) + b"\x00" * (PAGE_SIZE - 4 - len(body))
    return page + struct.pack(">I", _crc(page))


def parse_root_page(page):
    """校验并解析根页，返回 ``(seq, free, entries)``。"""
    page = _fix_len(page)
    if not any(page):
        return None
    if page[:4] != ROOT_MAGIC:
        raise CorruptCardError("bad root magic")
    if _crc(page[:-4]) != struct.unpack(">I", page[-4:])[0]:
        # CRC 失败：典型的半截根页写，调用方应回退另一槽。
        return None
    ver, seq, free, n = struct.unpack(">BIIB", page[4:14])
    if ver != VERSION or n > CHANNELS:
        raise CorruptCardError("unsupported root format")
    entries = []
    pos = 17
    for _ in range(n):
        hidx, mask = struct.unpack(">IB3x", page[pos:pos + 8])
        pos += 8
        if hidx < FIRST_DATA_PAGE or not (1 <= mask <= 255):
            raise CorruptCardError("invalid root entry")
        entries.append((hidx, mask))
    if free < FIRST_DATA_PAGE:
        raise CorruptCardError("invalid free pointer")
    return seq, free, entries


def build_header_page(dataidx, mask):
    body = struct.pack(">4sBIB2x", HDR_MAGIC, VERSION, dataidx, mask)
    if len(body) > PAGE_SIZE - 4:
        raise CorruptCardError("header page overflow")
    page = bytes(body) + b"\x00" * (PAGE_SIZE - 4 - len(body))
    return page + struct.pack(">I", _crc(page))


def parse_header_page(page):
    """校验并解析头页，返回 ``(dataidx, mask)``。"""
    page = _fix_len(page)
    if not any(page) or page[:4] != HDR_MAGIC:
        raise CorruptCardError("bad header page")
    parsed = _try_parse_header(page)
    if parsed is None:
        raise CorruptCardError("torn header page")
    return parsed


def _try_parse_header(page):
    """CRC/格式通过返回 ``(dataidx, mask)``，撕裂（CRC 错）返回 None。"""
    if _crc(page[:-4]) != struct.unpack(">I", page[-4:])[0]:
        return None
    ver = page[4]
    if ver != VERSION:
        raise CorruptCardError("unsupported header format")
    dataidx = struct.unpack(">I", page[5:9])[0]
    mask = page[9]
    if dataidx < FIRST_DATA_PAGE or not (1 <= mask <= 255):
        raise CorruptCardError("invalid header entry")
    return dataidx, mask


def _fix_len(page):
    if len(page) == PAGE_SIZE:
        return page
    if len(page) > PAGE_SIZE:
        raise CorruptCardError("page larger than 4096 bytes")
    return bytes(page) + b"\x00" * (PAGE_SIZE - len(page))


def _read_page(port, idx):
    """读整页；超出文件末尾的空洞按零页返回，并标注是空洞。"""
    if idx >= port.pages():
        return b"\x00" * PAGE_SIZE, True
    return _fix_len(port.read(idx)), False


def load_root(port):
    """重开卡：在两个根槽中选序列号最大的有效根并装载全部基行。

    截断/半截写会让某个根引用的行页变成空洞或 CRC 失配；该根整体
    作废并回退另一槽。返回
    ``(rows, entries, seq, free, last_slot)``；空卡返回
    ``([], [], 0, FIRST_DATA_PAGE, 1)``（下次写槽 0）。
    """
    candidates = []
    nonzero_garbage = False
    for slot in ROOT_SLOTS:
        page, _hole = _read_page(port, slot)
        if not any(page):
            continue
        parsed = parse_root_page(page)
        if parsed is None:
            nonzero_garbage = True  # 半截根写，靠另一槽恢复。
            continue
        candidates.append((slot, parsed))
    if not candidates:
        if nonzero_garbage:
            raise CorruptCardError("no intact root page")
        return [], [], 0, FIRST_DATA_PAGE, 1
    if len(candidates) == 2 and candidates[0][1][0] == candidates[1][1][0]:
        raise CorruptCardError("ambiguous root slots")

    # 高水位必须超过任何结构完整的根所声明的 free：截断回退到旧根后，
    # 新分配的页绝不能覆写旧根仍在引用的行页。
    hwm = max((parsed[1] for _slot, parsed in candidates),
              default=FIRST_DATA_PAGE)

    # 从序列号最高的根开始；引用页缺失/撕裂则依次回退较旧的根。
    for slot, (seq, free, entries) in sorted(
        candidates, key=lambda c: c[1][0], reverse=True
    ):
        rows = []
        seen_idx = set()
        used = set()
        ok = True
        for hidx, mask in entries:
            if hidx in seen_idx:
                raise CorruptCardError("duplicate header index")
            seen_idx.add(hidx)
            hpage, header_hole = _read_page(port, hidx)
            if header_hole or not any(hpage):
                ok = False  # 截断造成的空洞：本根整体回退。
                break
            if hpage[:4] != HDR_MAGIC:
                # 非头页魔数：内容被别的页覆写，属硬损坏。
                raise CorruptCardError("bad header page")
            parsed_hdr = _try_parse_header(hpage)
            if parsed_hdr is None:
                ok = False  # 魔数对但 CRC 错：撕裂头页，回退另一根。
                break
            dataidx, hmask = parsed_hdr
            if hmask != mask:
                raise CorruptCardError("header/root mask mismatch")
            dpage, data_hole = _read_page(port, dataidx)
            if data_hole:
                ok = False
                break
            rows.append((mask, dpage))
            used.add(hidx)
            used.add(dataidx)
        if not ok:
            continue
        _validate_rref(rows)
        if used and max(used) >= free:
            raise CorruptCardError("free pointer does not cover rows")
        return rows, list(entries), seq, hwm, slot

    # 两个根的结构都在，但引用的行页全部缺失：文件被截断到只剩根区。
    raise CorruptCardError("root rows missing after truncation")

def _validate_rref(rows):
    pivots = []
    for mask, data in rows:
        if not (1 <= mask <= 255) or len(data) != PAGE_SIZE:
            raise CorruptCardError("invalid stored row")
        pivots.append(mask.bit_length() - 1)
    if len(set(pivots)) != len(pivots) or pivots != sorted(pivots):
        raise CorruptCardError("stored basis is not RREF")
    for i, (mask, _d) in enumerate(rows):
        p = pivots[i]
        for j, (m2, _d2) in enumerate(rows):
            if i != j and (m2 & (1 << p)):
                raise CorruptCardError("stored basis is not reduced")
