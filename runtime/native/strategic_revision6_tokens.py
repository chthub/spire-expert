"""27B训练分词器逐房统计revision5与revision6的全部实际对话。"""
import argparse
import json
from pathlib import Path

from strategic_token_report import measure, tokenizer


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('old',type=Path)
    parser.add_argument('new',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    tok=tokenizer()
    print('27B tokenizer loaded',flush=True)
    result={'tokenizer':'Qwen3.8-27B','scope':'正文为各版本每房全部user/assistant/tool/auto真实原文换行连接；含system/schema与模板另列，对照两版统一使用当前revision6八工具声明','revision5':measure(args.old,tok),'revision6':measure(args.new,tok)}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lines=['|房型|房间数 revision5/revision6|revision5 最小/P25/中位/P75/P90/最大|revision6 最小/P25/中位/P75/P90/最大|','|---|---|---|---|']
    for kind in sorted(result['revision6']['by_type']):
        columns=[]
        counts=[]
        for version in ('revision5','revision6'):
            row=result[version]['by_type'].get(kind)
            counts.append(str(row['n']) if row else '0')
            columns.append('/'.join(str(row[key]) for key in ('min','p25','median','p75','p90','max')) if row else '—')
        lines.append('|'+kind+'|'+'/'.join(counts)+'|'+'|'.join(columns)+'|')
    args.output.with_suffix('.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
