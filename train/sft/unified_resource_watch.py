"""只读记录本轮控制器拥有的GPU进程；控制器退出后自动结束。"""

import time
from pathlib import Path

from train.sft.unified_v2_protocol import LOCAL, dump, load
from train.sft.unified_v2_verify import record_owned, starttime


def main():
    pid = load(LOCAL / 'controller.json')['pid']
    proc = Path(f'/proc/{pid}')
    if b'train.sft.unified_v2_control' not in (proc / 'cmdline').read_bytes().split(b'\0'):
        raise ValueError('控制器身份不符')
    expected = b'STS2_UNIFIED_ROOT=' + str(LOCAL).encode()
    if expected not in (proc / 'environ').read_bytes().split(b'\0'):
        raise ValueError('控制器目录不符')
    tick = starttime(pid)
    if tick is None:
        raise ValueError('控制器已退出')
    dump(LOCAL / 'resource-watch.json', {'pid': pid, 'starttime': tick, 'read_only': True})
    while starttime(pid) == tick:
        record_owned(pid)
        time.sleep(15)
    dump(LOCAL / 'resource-watch-done.json', {'pid': pid, 'finished': time.time()})


if __name__ == '__main__':
    main()
