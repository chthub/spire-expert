"""写入评测文档的独立区块，不改动已有报告。"""
import argparse
import re
from pathlib import Path

BEGIN = '<!-- 27B 推理时加算力：自动汇总开始 -->'
END = '<!-- 27B 推理时加算力：自动汇总结束 -->'
LOG = Path('log/game_harness跑通一场战斗.md')


def replace_section(old, report):
    block=f'{BEGIN}\n\n{report.strip()}\n\n{END}'
    if BEGIN not in old and END not in old:
        return old.rstrip()+'\n\n'+block+'\n'
    if old.count(BEGIN)!=1 or old.count(END)!=1 or old.index(BEGIN)>old.index(END):
        raise ValueError('报告区块标记不完整')
    return re.sub(re.escape(BEGIN)+r'.*?'+re.escape(END),lambda _:block,old,flags=re.DOTALL)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('report',type=Path)
    cli.add_argument('--target',type=Path,default=LOG)
    args=cli.parse_args()
    old=args.target.read_text()
    result=replace_section(old,args.report.read_text())
    tmp=args.target.with_suffix('.thinking.tmp')
    tmp.write_text(result)
    if args.target.read_text()!=old:
        tmp.unlink()
        raise RuntimeError('文档有并发改动，保留独立报告')
    tmp.replace(args.target)


if __name__=='__main__':
    main()
