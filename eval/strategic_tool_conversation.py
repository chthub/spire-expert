"""工具会话：下一决定只在user中出现，工具仅返回本次变化。"""
from eval.compact_conversation import CompactRoomConversation
from sim.compact_view import format_compact_text, parse_compact_text
from sim.strategic_presentation import visible_snapshot
from strategic_prompt import USER_INPUT_HEADER


class ToolRoomConversation(CompactRoomConversation):
    def __init__(self,*args,**kwargs):
        # 同房间只在实际上下文预算不足时重发完整锚点。
        kwargs.setdefault('round_limit',1_000_000)
        super().__init__(*args,**kwargs)
        self.map_acts=set()

    def prepare(self,room,full,*,repair=''):
        state=visible_snapshot(full['公开局面'])
        # 子页未提供新候选时沿用同房已公开候选；回地图页时按新值替换。
        if self.room==room:
            previous_state=self.payload.get('公开局面',{})
            for key in ('路线候选','路线候选（本幕完整地图）','路线候选（从当前位置可达）'):
                if key not in state and key in previous_state:
                    state[key]=previous_state[key]
        if '本幕完整地图' in state:
            act=room[0] if isinstance(room,tuple) else room
            if act in self.map_acts:
                state.pop('本幕完整地图')
            else:
                self.map_acts.add(act)
        messages,metrics=super().prepare(room,{**full,'公开局面':state},repair=repair)
        body=messages[-1]['content'].split(USER_INPUT_HEADER+'\n',1)[-1]
        wire=parse_compact_text(body)
        if repair:
            wire['纠错']=repair
            body=format_compact_text(wire)
        # 当前决定整页续接，避免把内部差量协议写入模型可见文本。
        assert parse_compact_text(body)==wire
        messages[-1]['content']=body
        self.messages=messages
        metrics['input_tokens']=self.token_count(messages)
        return messages,metrics

    def observed(self,snapshot):
        """工具已报告资源变化；下一user只发新决定与未报告的字段。"""
        if not self.payload:
            return
        current=visible_snapshot(snapshot)
        old=self.payload['公开局面']
        for key in ('概要','玩家','稀有牌概率','药水掉落概率'):
            if key in current:
                old[key]=current[key]
