// 固定两行system；在最终提供方payload导出developer正文与additional_tools。
import fs from 'node:fs';
const SYSTEM = '你在打《杀戮尖塔2》，用工具行动。\n每次调用一个工具，读结果再继续。';
export default function(pi: any) {
  pi.on('before_agent_start', () => ({systemPrompt: SYSTEM}));
  pi.on('tool_result', (event: any, ctx: any) => {
    const text = (event.content ?? []).map((c:any)=>c.text ?? '').join('\n');
    if (text.includes('停点: 房间结束') || text.includes('本局结束') || text === '本房间已结束') void ctx.abort();
  });
  pi.on('before_provider_request', (event: any, ctx: any) => {
    const p = event.payload;
    const input = p.input ?? p.messages ?? [];
    const system = p.instructions ?? p.system ?? input.filter((m:any)=>(m.role==='developer'||m.role==='system') && m.content !== undefined).map((m:any)=>typeof m.content==='string'?m.content:m.content.map((c:any)=>c.text??'').join('\n')).join('\n');
    const tools = p.tools ?? input.filter((m:any)=>m.type==='additional_tools').flatMap((m:any)=>m.tools);
    const dir = process.env.ROOM_EVIDENCE!;
    const prefix = dir + '/' + process.pid;
    fs.writeFileSync(prefix + '-system.tmp', typeof system === 'string' ? system : JSON.stringify(system));
    fs.renameSync(prefix + '-system.tmp', dir + '/actual-system.txt');
    fs.writeFileSync(prefix + '-tools.tmp', JSON.stringify(tools, null, 2));
    fs.renameSync(prefix + '-tools.tmp', dir + '/actual-tools.json');
    fs.appendFileSync(dir + '/request-audit.jsonl', JSON.stringify({session:ctx.sessionManager.getSessionFile(), system, tools})+'\n');
    if (system !== SYSTEM || tools.length !== 8) throw new Error('实际system或工具数量不符合评测设置');
  });
}
