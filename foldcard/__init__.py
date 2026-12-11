"""foldcard — 射电接收站观测卡的线性关系存储与交接库。

公开接口：

* :func:`open` 打开（新建或重开）一张卡；
* :meth:`FoldCard.put` / :meth:`FoldCard.read` 登记与读取观测；
* :meth:`FoldCard.offer` / :meth:`FoldCard.pack` / :meth:`FoldCard.accept`
  完成两站之间仅交换两件 ``bytes`` 的交接。

卡只通过页端口对象持久化（``pages()/read(i)/write(i, page)``），
每页 4096 字节，空卡与空洞按零页计。
"""

from .card import FoldCard, open
from .store import CorruptCardError
from .filecard import FileCard
from .basis import PAGE_SIZE, CHANNELS

__all__ = [
    "FoldCard",
    "FileCard",
    "CorruptCardError",
    "open",
    "PAGE_SIZE",
    "CHANNELS",
]
