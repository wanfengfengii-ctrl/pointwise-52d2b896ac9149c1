"""交接线路格式：offer 现况与 pack 回包，均为自校验的紧凑 bytes。

所有多字节整数采用大端序，尾部带 CRC32（zlib 校验和，覆盖除 CRC 外
的全部字节）。两件报文都很短：现况至多 128 字节；回包只包含相对乙卡
行空间真正新增的线性无关基行，满足 ``128 + 4096*d`` 的体积约束。

offer 布局::

    magic "FCOF" | version u8=1 | seq u32 | n u8 | mask[n] u8 | crc u32

pack 布局::

    magic "FCPK" | version u8=1 | seq u32 | n u8
    重复 n 次: mask u8 | data 4096
    crc u32
"""

import struct
import zlib

from .basis import PAGE_SIZE

OFFER_MAGIC = b"FCOF"
PACK_MAGIC = b"FCPK"
VERSION = 1
OFFER_LIMIT = 128
PACK_FIXED_BYTES = 128


class WireError(ValueError):
    """交接报文格式或校验不合法。"""


def _crc(body):
    return struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def encode_offer(seq, masks):
    """编码乙站现况。``masks`` 为乙卡当前 RREF 基的掩码列表。"""
    if len(masks) > 8 or any(not (1 <= m <= 255) for m in masks):
        raise WireError("invalid offer basis")
    body = (
        OFFER_MAGIC
        + struct.pack(">BIB", VERSION, seq & 0xFFFFFFFF, len(masks))
        + bytes(masks)
    )
    packet = body + _crc(body)
    if len(packet) > OFFER_LIMIT:
        raise WireError("offer packet too large")
    return packet


def decode_offer(packet):
    """解码现况，返回 ``(seq, masks)``。"""
    if not isinstance(packet, (bytes, bytearray)):
        raise WireError("offer must be bytes")
    if len(packet) < 10 or packet[:4] != OFFER_MAGIC:
        raise WireError("bad offer header")
    body, crc = packet[:-4], packet[-4:]
    if _crc(body) != crc:
        raise WireError("offer checksum mismatch")
    version, seq, n = struct.unpack(">BIB", body[4:10])
    if version != VERSION:
        raise WireError("unsupported offer version")
    if len(body) != 10 + n or len(packet) != 14 + n:
        raise WireError("truncated or invalid offer")
    masks = list(body[10:10 + n])
    if any(not (1 <= m <= 255) for m in masks):
        raise WireError("invalid offer mask")
    return seq, masks


def encode_pack(seq, rows):
    """编码甲站回包。``rows`` 为 ``(mask, data)`` 列表，逐行新增。"""
    if len(rows) > 8:
        raise WireError("too many pack rows")
    parts = [PACK_MAGIC, struct.pack(">BIB", VERSION, seq & 0xFFFFFFFF, len(rows))]
    for mask, data in rows:
        if not (1 <= mask <= 255) or len(data) != PAGE_SIZE:
            raise WireError("invalid pack row")
        parts.append(struct.pack(">B", mask))
        parts.append(bytes(data))
    body = b"".join(parts)
    return body + _crc(body)


def decode_pack(packet):
    """解码回包，返回 ``(seq, rows)``，每行 ``(mask, data)``。"""
    if not isinstance(packet, (bytes, bytearray)):
        raise WireError("pack must be bytes")
    header = 4 + 6
    if len(packet) < header + 4 or packet[:4] != PACK_MAGIC:
        raise WireError("bad pack header")
    body, crc = packet[:-4], packet[-4:]
    if _crc(body) != crc:
        raise WireError("pack checksum mismatch")
    version, seq, n = struct.unpack(">BIB", body[4:10])
    if version != VERSION:
        raise WireError("unsupported pack version")
    rows = []
    pos = 10
    for _ in range(n):
        if pos + 1 + PAGE_SIZE > len(body):
            raise WireError("truncated pack row")
        mask = body[pos]
        pos += 1
        data = body[pos:pos + PAGE_SIZE]
        pos += PAGE_SIZE
        if not (1 <= mask <= 255):
            raise WireError("invalid pack mask")
        rows.append((mask, bytes(data)))
    if pos != len(body):
        raise WireError("trailing bytes in pack")
    return seq, rows


def pack_size_limit(d):
    """题目给定的回包体积上界。"""
    return PACK_FIXED_BYTES + PAGE_SIZE * d
