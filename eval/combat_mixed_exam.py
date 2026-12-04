"""独立、可续跑的本地知识闭卷与开放问答；模型只收到题面。"""

from release_config import path as release_path
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import APIConnectionError, APIStatusError, OpenAI

from datagen.combat_tools.collect import rows, write_line
from eval.combat_mixed_internal import grade
from eval.knowledge_exam import build_messages, grade_question, load_questions


def messages(suite, item):
    if suite == 'knowledge':
        return build_messages(item)
    return [{'role': 'system', 'content': '闭卷回答《杀戮尖塔2》v0.111.0 规则。请简洁写明触发时机、效果对象和具体数值（如有）。'},
            {'role': 'user', 'content': f'「{item["term"]}」是什么，有什么效果？'}]


def one(client, model, suite, item):
    for attempt in range(3):
        try:
            completion = client.chat.completions.create(
                model=model, messages=messages(suite, item), temperature=0, max_tokens=768,
                extra_body={'chat_template_kwargs': {'enable_thinking': False}})
        except (APIConnectionError, APIStatusError) as exc:
            if attempt == 2 or (isinstance(exc, APIStatusError) and exc.status_code not in {408, 429, 500, 502, 503, 504}):
                raise RuntimeError(f'本地推理请求失败：{type(exc).__name__}') from None
            time.sleep(4 * (attempt + 1))
        else:
            break
    choice = completion.choices[0]
    text = choice.message.content or ''
    complete = choice.finish_reason == 'stop'
    result = {'id': item['id'], 'response': text, 'finish_reason': choice.finish_reason}
    if suite == 'knowledge':
        strict = grade_question(text, item)
        return result | {'correct': complete and bool(strict['correct']), 'detail': strict}
    return score_internal(result, item)


def score_internal(result, item):
    grades = [grade(result['response'], rubric) for rubric in item['rubrics']]
    hit = result['finish_reason'] == 'stop' and any(ok for ok, _ in grades) if grades else None
    return result | {'term': item['term'], 'correct': hit, 'fact_hits': [x[1] for x in grades]}


def load_done(path, ids):
    if not path.exists():
        return set()
    found = set()
    with path.open('rb+') as f:
        while True:
            start = f.tell()
            raw = f.readline()
            if not raw:
                break
            if not raw.endswith(b'\n'):
                f.truncate(start)
                break
            key = json.loads(raw)['id']
            if key not in ids or key in found:
                raise ValueError('已有结果题号与本次评测不一致')
            found.add(key)
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('suite', choices=('knowledge', 'internal'))
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--model', required=True)
    p.add_argument('--gpu', type=int, choices=(0, 1, 4, 7), required=True)
    p.add_argument('--workers', type=int, default=40)
    p.add_argument('--limit', type=int)
    p.add_argument('--key-file', type=Path, default=release_path('COMBAT_MIXED_EXAM_OUTPUTS_COMBAT_TOOLS_SERVICE_API_KEY', 'outputs/combat-tools/service/api-key'))
    a = p.parse_args()
    tasks = load_questions(a.input) if a.suite == 'knowledge' else list(rows(a.input))
    if a.limit:
        tasks = tasks[:a.limit]
    ids = {x['id'] for x in tasks}
    assert len(ids) == len(tasks)
    processed = load_done(a.output, ids)
    with OpenAI(base_url=f'http://127.0.0.1:{18160+a.gpu}/v1', api_key=a.key_file.read_text().strip(),
                timeout=300, max_retries=0) as client, ThreadPoolExecutor(max_workers=a.workers) as pool, a.output.open('a') as f:
        pending = [r for r in tasks if r['id'] not in processed]
        for start in range(0, len(pending), 500):
            fs = [pool.submit(one, client, a.model, a.suite, r) for r in pending[start:start+500]]
            for future in as_completed(fs):
                write_line(f, future.result())
            print(f'{a.suite} {len(processed)+min(start+500, len(pending))}/{len(tasks)}', flush=True)
    answers = list(rows(a.output))
    assert {x['id'] for x in answers} == ids
    print(f'{a.suite} 命中 {sum(x["correct"] is True for x in answers)}/{len(answers)}；'
          f'无可核对金标 {sum(x["correct"] is None for x in answers)}', flush=True)


if __name__ == '__main__':
    main()
