"""同一房间续接的局外工具循环，离线示范与模型客户端共用。"""
from __future__ import annotations

import json

from eval.strategic_tool_conversation import ToolRoomConversation
from sim.strategic_auto import single_action_is_automatic
from sim.strategic_presentation import changes, inline
from sim.strategic_tools import TOOLS, dispatch

SYSTEM_PROMPT='你在玩《杀戮尖塔2》。根据当前公开状态，先比较具体利弊，再用工具行动。列表按序执行；收到停点后依据更新的界面重新决定。查询不推进游戏。未知房间不展开。'


class StrategicToolHarness:
    tools=TOOLS

    def __init__(self,game,token_count,limit,max_output):
        self.game=game
        self.conversation=ToolRoomConversation(token_count,limit,max_output,system_prompt=SYSTEM_PROMPT)
        self.trace=[]
        self.call_number=0

    def automatic(self):
        """只记录公开结果；自动步骤不出现决策页。"""
        for _ in range(100):
            before=self.game.surface()
            if before.terminal or before.phase=='combat':
                return
            planned=self.game.follow_plan()
            if planned is not None:
                payload={'自动结果':changes(before.snapshot,planned.result)}
                self.trace.append({'role':'auto','text':'自动：'+(inline(payload['自动结果']) or '当前界面已结算'),'native_steps':planned.native_steps})
                continue
            candidates=before.actions if before.rewards else [action for action in before.actions if action['action']!='discard_potion']
            if not single_action_is_automatic(candidates,before.target_roots):
                return
            action=candidates[0]
            if action['action']=='claim_reward' and action.get('idx') is None:
                item=next((item for item in before.rewards if item['slot']==action['slot']),None)
                if item and item.get('kind') in {'CardReward','cards'}:
                    return
            steps=self.game.submit(action)
            after=self.game.surface()
            payload={'自动结果':changes(before.snapshot,after.snapshot)}
            self.trace.append({'role':'auto','text':'自动：'+(inline(payload['自动结果']) or '当前界面已结算'),'native_steps':steps})
        raise RuntimeError('局外自动执行超过100步，需核对是否发生循环')

    def request(self):
        self.automatic()
        surface=self.game.surface()
        if surface.terminal or surface.phase=='combat':
            return None
        messages,metrics=self.conversation.prepare(surface.room,{'公开局面':surface.snapshot})
        self.trace.append({'role':'user','text':messages[-1]['content'],'native_steps':[]})
        return {'messages':messages,'tools':self.tools,'metrics':metrics}

    def call(self,name,args,*,arguments=None,call_id=None):
        arguments=json.dumps(args,ensure_ascii=False,separators=(',',':')) if arguments is None else arguments
        if json.loads(arguments)!=args:
            raise ValueError('调用原文与解码参数不一致')
        self.call_number+=1
        call_id=call_id or f'strategic_{self.call_number}'
        self.conversation.tool_call(name,arguments,call_id)
        text=json.dumps({'name':name,'arguments':json.loads(arguments)},ensure_ascii=False,separators=(',',':'))
        self.trace.append({'role':'assistant','text':text,'native_steps':[]})
        result=dispatch(self.game,name,args)
        self.conversation.observed(self.game.surface().snapshot)
        self.conversation.tool_result(result.text(),call_id)
        self.trace.append({'role':'tool','text':result.text(),'native_steps':result.native_steps})
        return result
