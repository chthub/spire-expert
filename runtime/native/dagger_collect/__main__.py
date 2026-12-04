"""纠偏采集入口；标签使用整屏奖励编译器，帮助命令不加载网络或游戏。"""
import argparse
import os
import runpy
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['collect', 'relabel', 'filter'])
    p.add_argument('--job', help='角色、进阶、种子、key的JSON文件')
    p.add_argument('--out', help='采集输出目录')
    p.add_argument('--endpoint', help='使用者提供的OpenAI兼容服务/v1地址')
    p.add_argument('--key-file', help='服务授权文件路径；不输出内容')
    a = p.parse_args()
    if a.action == 'collect':
        if not all([a.job, a.out, a.endpoint, a.key_file]):
            p.error('collect需要--job、--out、--endpoint、--key-file')
        os.environ['DAGGER_KEY_FILE'] = a.key_file
        sys.argv = ['fixed_collect', a.job, a.out, a.endpoint]
        runpy.run_module('runtime.native.dagger_collect.fixed_collect', run_name='__main__')
    elif a.action == 'relabel':
        if not a.job:
            p.error('relabel需要--job；历史检查点由STS2_DAGGER_WORK指定')
        sys.argv = ['fix_relabel', a.job]
        runpy.run_module('runtime.native.dagger_collect.fix_relabel', run_name='__main__')
    else:
        runpy.run_module('runtime.native.dagger_collect.fix_training_entry', run_name='__main__')


if __name__ == '__main__':
    main()
