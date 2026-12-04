"""本机流程假服务：重放已有合法工具调用，不加载语言模型，不评价决策能力。"""
import argparse
import json
from pathlib import Path

import uvicorn
from starlette.responses import JSONResponse
from starlette.routing import Route

from eval.room_env import server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actions', type=Path, required=True, help='脚本局events.json，须与验证局角色/进阶/种子一致')
    p.add_argument('--port', type=int, default=18766)
    a = p.parse_args()
    actions = json.loads(a.actions.read_text())
    cursor = 0

    async def completion(request):
        nonlocal cursor
        await request.json()
        if cursor >= len(actions):
            return JSONResponse({'error':{'message':'假服务动作带已用完'}}, status_code=409)
        action = actions[cursor]
        cursor += 1
        call = dict(id=f'fixture-{cursor}', type='function', function=dict(name=action['name'].removeprefix('strategic_'), arguments=json.dumps(action['arguments'], ensure_ascii=False)))
        return JSONResponse(dict(id=f'fixture-{cursor}', object='chat.completion', model='fixture-replay-no-model', choices=[dict(index=0, finish_reason='tool_calls', message=dict(role='assistant', content=None, tool_calls=[call]))], usage=dict(prompt_tokens=12, completion_tokens=3, total_tokens=15)))

    server.application.routes.insert(0, Route('/v1/chat/completions', completion, methods=['POST']))
    uvicorn.run(server.application, host='127.0.0.1', port=a.port, log_level='warning')


if __name__ == '__main__':
    main()
