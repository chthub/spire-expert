(() => {
  const CH = { Ironclad: "铁甲战士", Silent: "静默猎手", Defect: "故障机器人", Regent: "储君", Necrobinder: "亡灵契约师" };
  const ROOM = { monster: "普通", elite: "精英", boss: "首领" };
  const $ = (s) => document.querySelector(s);
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
  const outcomeOf = (f) => f.outcome === "win" ? "win" : (f.outcome === "loss" || f.outcome === "death") ? "loss" : "open";
  const OUT = { win: "胜利", loss: "阵亡", open: "未打完" };
  let fights = [], current = null;

  // ---------- 页面与工具返回的着色 ----------
  const STOP = [[/不合法/, "bad"], [/战斗结束：胜利/, "win"], [/战斗结束/, "end"], [/需要选择|抽到新牌/, "wait"], [/./, "ok"]];
  function intent(text) {
    const s = el("span", "intent");
    text.split(/( \+ )/).forEach((part) => s.append(el("span", /攻击/.test(part) ? "atk" : part === " + " ? "dim" : "oth", part)));
    return s;
  }
  function bar(parts, cls) {
    const row = el("div", "ln " + cls);
    parts.forEach((p, i) => { if (i) row.append(el("span", "sep", "|")); row.append(p); });
    return row;
  }
  function unit(line, m) {            // 玩家 / 敌N / 友N 行
    const [, tag, name, rest] = m;
    const cells = rest.split("|");
    const parts = [];
    const head = el("span", "who " + (tag.startsWith("敌") ? "foe" : tag.startsWith("友") ? "ally" : "me"), tag);
    const first = el("span");
    first.append(head);
    if (name) first.append(el("span", "nm", " " + name.trim()));
    parts.push(first);
    cells.forEach((c, i) => {
      c = c.trim();
      if (i === 0 && /^\d+\/\d+/.test(c)) parts.push(el("span", "hp", c));
      else if (/^\d+挡$/.test(c)) parts.push(el("span", c === "0挡" ? "dim" : "blk", c));
      else if (c.startsWith("意图:")) { const s = el("span"); s.append(el("span", "key", "意图 "), intent(c.slice(3).trim())); parts.push(s); }
      else if (c.startsWith("上回合:")) parts.push(el("span", "dim", c));
      else parts.push(el("span", c === "无" ? "dim" : "st", c));
    });
    return bar(parts, "unit");
  }
  function route(text) {
    const row = el("div", "ln route");
    row.append(el("span", "key", "计划路线 "));
    text.split("→").forEach((r, i) => {
      if (i) row.append(el("span", "arrow", "→"));
      const cur = /^\[.*\]$/.test(r.trim());
      const t = r.trim().replace(/^\[|\]$/g, "");
      const kind = t.startsWith("首领") ? "boss" : t.startsWith("精") ? "elite" : t.startsWith("火") ? "fire" : t.startsWith("店") ? "shop" : t.startsWith("宝") ? "chest" : t.startsWith("?") ? "unk" : "mon";
      row.append(el("span", `room ${kind}${cur ? " cur" : ""}`, t));
    });
    return row;
  }
  function card(m) {
    const [, no, name, meta, desc] = m;
    const row = el("div", "ln card");
    row.append(el("span", "no", no), el("span", "cn" + (/\+$/.test(name.trim()) ? " up" : ""), name.trim()));
    if (meta) row.append(el("span", /不可打出/.test(meta) ? "cost off" : "cost", meta));
    if (desc) row.append(el("span", "desc", desc.trim()));
    return row;
  }
  function render(text) {
    const box = el("div", "page");
    let section = "";
    (text || "").split("\n").forEach((line) => {
      let m;
      if (!line.trim()) return;
      if (/^v\d+\.\d+\.\d+\|/.test(line)) {
        const cells = line.split("|"), row = el("div", "ln head");
        cells.slice(0, 4).forEach((c) => row.append(el("span", "chip", c)));
        if (cells[4]) { const r = el("div", "relics"); r.append(el("span", "key", "遗物 ")); cells.slice(4).join("|").split(", ").forEach((x) => { const mm = x.match(/^(.*)_(\d+)$/); const s = el("span", "relic", mm ? mm[1] : x); if (mm) s.append(el("sub", "", mm[2])); r.append(s); }); row.append(r); }
        return box.append(row);
      }
      if (line.startsWith("计划路线:")) return box.append(route(line.slice(5).trim()));
      if (/^第\d+回合/.test(line)) { const [a, b] = line.split("|"); const row = el("div", "ln turn"); row.append(el("strong", "", a)); if (b) row.append(el("span", "dim", "  " + b)); return box.append(row); }
      if ((m = line.match(/^(玩家|敌\d+|友\d+)([^:]*):\s*(.*)$/)) && section !== "结果" && section !== "敌方行动") return box.append(unit(line, m));
      if ((m = line.match(/^(能量|药水[^:]*|充能球[^:]*|遗物计数|本回合[^:]*|本场计数|牌堆|抽牌堆[^:]*|弃牌堆[^:]*|消耗堆[^:]*|灵魂|未执行):\s*(.*)$/))) {
        const row = el("div", "ln kv " + (m[1].startsWith("能量") ? "energy" : /堆|计数|本回合/.test(m[1]) ? "quiet" : ""));
        row.append(el("span", "key", m[1] + " "), el("span", "val", m[2]));
        return box.append(row);
      }
      if ((m = line.match(/^敌方攻击合计:\s*(.*)$/))) { const row = el("div", "ln kv"); row.append(el("span", "key", "敌方攻击合计 "), el("span", m[1] === "0" ? "dim" : "incoming", m[1])); return box.append(row); }
      if ((m = line.match(/^停在:\s*(.*)$/))) { const cls = STOP.find(([re]) => re.test(m[1]))[1]; const row = el("div", "ln stop"); row.append(el("span", "pill " + cls, m[1])); return box.append(row); }
      if ((m = line.match(/^(结果|敌方行动|手牌|战斗开始|回合开始|选择[^:]*):\s*(.*)$/))) { section = m[1].startsWith("选择") ? "选择" : m[1]; const row = el("div", "ln sec"); row.append(el("span", "", m[1])); if (m[2]) row.append(el("span", "secnote", " " + m[2])); return box.append(row); }
      if (/^\s*→ 触发/.test(line)) return box.append(el("div", "ln trig", line.trim()));
      if ((section === "手牌" || section === "选择") && (m = line.match(/^(\d+)\.\s*([^（]+)(（[^）]*）)?(.*)$/))) return box.append(card(m));
      if ((m = line.match(/^(\d+)\.\s*(.*)$/))) { const row = el("div", "ln act"); row.append(el("span", "no", m[1]), el("span", /阵亡|不合法/.test(m[2]) ? "acttext hot" : "acttext", m[2])); return box.append(row); }
      box.append(el("div", "ln plain", line));
    });
    return box;
  }

  // ---------- 一场战斗 ----------
  const fmt = (n) => n == null ? "—" : Number(n).toLocaleString("en-US");
  function callText(step) {
    if (!step.call) return step.raw_calls ? JSON.stringify(step.raw_calls) : "（没有可解析的工具调用）";
    const [name, args] = step.call;
    const a = args || {};
    if (name === "出牌") return `出牌 ${JSON.stringify(a["序列"] ?? [])}${a["结束回合"] ? " ＋结束回合" : ""}`;
    const rest = Object.keys(a).length ? " " + Object.entries(a).map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`).join("  ") : "";
    return name + rest;
  }
  function details(title, node, open) { const d = el("details", "fold"); if (open) d.open = true; d.append(el("summary", "", title), node); return d; }
  function show(data, f) {
    const main = $("#main"); main.replaceChildren();
    const h = data.header, r = data.result || {};
    const top = el("header", "top");
    const title = el("div", "title");
    title.append(el("h1", "", `${CH[h.character] || h.character} · ${ROOM[h.room] || h.room}战`), el("span", "entry", `${h.entry} · 世界种子 ${h.world_seed}`));
    const o = outcomeOf(f);
    title.append(el("span", "badge " + o, OUT[o] + (o === "open" && r.stop ? `（${r.stop}）` : "")));
    top.append(title);
    const tot = { input: 0, output: 0, reasoning: 0, cached: 0, sec: 0, n: 0 };
    data.turns.forEach((t) => t.steps.forEach((s) => { tot.n++; tot.sec += s.seconds || 0; for (const k of ["input", "output", "reasoning", "cached"]) tot[k] += s.usage[k] || 0; }));
    const stats = el("div", "stats");
    [["模型", `${h.model || h.policy}${h.reasoning_effort ? " · " + h.reasoning_effort : ""}`], ["生命", r.hp_start != null ? `${r.hp_start} → ${r.hp_end}` : "—"], ["敌方造成掉血", fmt(r.enemy_loss)], ["自伤", fmt(r.self_loss)], ["回合", fmt(r.rounds ?? data.turns.length)], ["请求", fmt(tot.n)],
      ["输入 token", `${fmt(tot.input)}（缓存 ${fmt(tot.cached)}）`], ["输出 token", `${fmt(tot.output)}（推理 ${fmt(tot.reasoning)}）`], ["模型耗时", `${tot.sec.toFixed(0)} 秒`]]
      .forEach(([k, v]) => { const c = el("div", "stat"); c.append(el("span", "k", k), el("span", "v", v)); stats.append(c); });
    if (data.search_steps?.length) {
      top.append(el("p", "", `诚实 MCTS · ${r.rounds} 回合 · ${data.search_steps.length} 步 · 生命 ${r.hp_start} → ${r.hp_end} · 敌方造成掉血 ${r.enemy_loss}`));
      main.append(top);
      let page = h.opening_page || "", round, section;
      for (const [i, s] of data.search_steps.entries()) {
        const label = s.ledger?.round || "回合未记录";
        if (label !== round) {
          section = el("section", "turnbox"); section.append(el("h2", "", label));
          if (page) section.append(details("行动前局面", render(page), true));
          main.append(section); round = label;
        }
        const [kind, slot, target] = s.applied;
        const hand = page.split("手牌:")[1]?.split(/\n(?:抽牌堆|牌堆|弃牌堆)/)[0] || "";
        const card = n => hand.split("\n").find(l => l.startsWith((n+1)+". "))?.split("（")[0] || `牌号 ${n+1}`;
        const action = kind === "play" ? "打出 " + card(slot) + (target == null ? "" : ` → 敌${target+1}`) : kind === "end_turn" ? "结束回合" : kind === "choose" ? "选择 " + slot.map(n => n+1).join("、") + " 号" : JSON.stringify(s.applied);
        section.append(details(`第 ${i+1} 步 · ${action}（展开看执行后局面）`, render(s.page)));
        page = s.page;
      }
      main.scrollTop = 0; return;
    }
    top.append(stats);
    const sys = el("div", "sys"); sys.append(el("pre", "", data.system || ""));
    if (data.tools) sys.append(el("pre", "", data.tools.map((t) => JSON.stringify(t)).join("\n")));
    top.append(details("首次请求的系统消息与工具定义", sys));
    main.append(top);
    data.turns.forEach((t, ti) => {
      const sec = el("section", "turnbox");
      const bad = t.steps.filter((s) => /不合法/.test(s.return || "") || s.error).length;
      const hd = el("div", "turnhead"); hd.append(el("h2", "", `新对话 ${ti + 1} · 开始于${t.round || "未知回合"}`), el("span", "dim", `${t.steps.length} 次调用${bad ? ` · ${bad} 次不合法` : ""}`)); sec.append(hd);
      const pg = el("div", "bubble pagebubble"); pg.append(el("div", "who-label", "新对话开始 · 模型收到的局面（user 消息）"), render(t.page)); sec.append(pg);
      t.steps.forEach((s, si) => {
        const a = el("div", "bubble model");
        const lab = el("div", "who-label"); lab.append(el("span", "", `请求 ${s.number} · ${s.round || "回合未记录"} · ${si ? "沿用本对话" : "新对话首条"}`), el("span", "meta", `入 ${fmt(s.usage.input)} · 出 ${fmt(s.usage.output)}${s.usage.reasoning ? ` · 推理 ${fmt(s.usage.reasoning)}` : ""} · ${s.seconds}s`)); a.append(lab);
        const input = el("div", "sys");
        const view = details("查看模型作答前实际收到的上下文", input);
        view.addEventListener("toggle", () => {
          if (!view.open || input.childElementCount) return;
          for (const m of s.messages || []) {
            input.append(el("b", "", m.role), el("pre", "", JSON.stringify(m, null, 2)));
          }
          if (!s.messages) input.append(el("p", "", "本请求未记录消息"));
          if (s.tools) input.append(details("本请求可用工具", el("pre", "", JSON.stringify(s.tools, null, 2))));
        });
        a.append(view, el("div", "who-label", "模型本次输出"));
        if (s.reasoning) a.append(details("推理摘要", el("div", "reasoning", s.reasoning), true));
        if (s.text && s.text.trim()) a.append(el("div", "say", s.text.trim()));
        a.append(el("div", "call" + (s.call ? "" : " nocall"), callText(s)));
        if (s.error) a.append(el("div", "err", "协议错误：" + (typeof s.error === "string" ? s.error : JSON.stringify(s.error))));
        sec.append(a);
        if (s.return != null) { const b = el("div", "bubble tool" + (/不合法/.test(s.return) ? " illegal" : "")); const next = t.steps[si + 1] || data.turns[ti + 1]?.steps[0];
          const sent = next?.messages?.some(m => (m.role === "tool" || m.role === "user") && m.content === s.return);
          const label = !next ? "此后无模型请求" : !next.messages ? "下一请求的输入未记录" : sent ? `已发给请求 ${next.number}` : `未作为消息发给请求 ${next.number}`;
          b.append(el("div", "who-label", "执行后的工具返回 · " + label), render(s.return)); sec.append(b); }
      });
      main.append(sec);
    });
    if (data.result) { const end = el("div", "final " + outcomeOf(f)); end.textContent = `终局：${OUT[outcomeOf(f)]} · 生命 ${r.hp_start} → ${r.hp_end} · 敌方造成掉血 ${fmt(r.enemy_loss)} · ${fmt(r.rounds)} 回合 · ${fmt(r.requests)} 次请求`; main.append(end); }
    main.scrollTop = 0; window.scrollTo(0, 0);
  }


  // ---------- 局外对局 ----------
  let runs = [], mode = "fight", currentRun = null;
  const kindOf = (t) => { t = (t || "").trim(); return t.startsWith("首领") ? "boss" : t.startsWith("精") ? "elite" : t.startsWith("火") ? "fire" : t.startsWith("店") ? "shop" : t.startsWith("宝") ? "chest" : t.startsWith("先古") ? "ancient" : t.startsWith("?") ? "unk" : "mon"; };
  const KIND = { mon: "普通战", elite: "精英", boss: "首领", fire: "篝火", shop: "商店", chest: "宝箱", unk: "问号", ancient: "先古" };
  function listItems(text, cls) {
    const box = el("div", cls);
    text.split(", ").forEach((x) => { const m = x.match(/^(.*)_(\d+)$/); const s = el("span", "relic", m ? m[1] : x); if (m) s.append(el("sub", "", m[2])); box.append(s); });
    return box;
  }
  function renderStrategic(text, chosen) {
    const box = el("div", "page strat");
    (text || "").split("\n").forEach((raw) => {
      const depth = raw.match(/^ */)[0].length, line = raw.trim();
      let m;
      if (!line || line === "公开局面:") return;
      if (/^v\d+\.\d+\.\d+\|/.test(line)) {
        const c = line.split("|"), row = el("div", "ln head");
        c.slice(0, 6).forEach((x) => row.append(el("span", "chip", x)));
        if (c[6]) { const r = listItems(c[6], "relics"); r.prepend(el("span", "key", "遗物 ")); row.append(r); }
        if (c[7]) { const d = listItems(c.slice(7).join("|"), "relics deck"); d.prepend(el("span", "key", "牌组 ")); row.append(d); }
        return box.append(row);
      }
      if (line.startsWith("计划路线:")) return box.append(route(line.slice(5).trim()));
      if ((m = line.match(/^玩家:\s*(.*)$/))) { const c = m[1].split("|"), row = el("div", "ln unit"); row.append(el("span", "who me", "玩家"), el("span", "hp", " " + c[0]), el("span", "sep", "|"), el("span", "gold", c[1] || ""), el("span", "sep", "|"), el("span", "st", c.slice(2).join("|"))); return box.append(row); }
      if ((m = line.match(/^当前房间:\s*(.*)$/))) { const c = m[1].split("|"), row = el("div", "ln kv"); row.append(el("span", "key", "当前房间 "), el("span", "room " + kindOf(c[0]), c[0])); c.slice(1).forEach((x) => row.append(el("span", "sep", "|"), el("span", /掉血[1-9]/.test(x) ? "hp" : "dim2", x))); return box.append(row); }
      if ((m = line.match(/^当前决策:\s*(.*)$/))) { const row = el("div", "ln sec"); row.append(el("span", "", "当前决策 "), el("span", "secnote", m[1])); return box.append(row); }
      if ((m = line.match(/^- (\d+): (.*)$/)) && depth >= 6) { const [body, tally] = m[2].split(" | "); const row = el("div", "ln act cand"); row.append(el("span", "no", m[1])); const r = el("span", "route"); body.split("→").forEach((x, i) => { if (i) r.append(el("span", "arrow", "→")); r.append(el("span", "room " + kindOf(x.replace(/^\(/, "")), x)); }); row.append(r); if (tally) row.append(el("span", "tallyc", tally)); return box.append(row); }
      if ((m = line.match(/^- (\d+): (.*)$/))) { const row = el("div", "ln act" + (String(chosen) === m[1] ? " picked" : "")); row.append(el("span", "no", m[1]), el("span", "acttext", m[2])); return box.append(row); }
      if ((m = line.match(/^- (.*)$/))) { const row = el("div", "ln act off"); row.append(el("span", "no", "·"), el("span", "acttext", m[1])); return box.append(row); }
      if ((m = line.match(/^(稀有牌概率|药水掉落概率|药水概率)[:：]\s*(.*)$/))) { const row = el("div", "ln kv quiet"); row.append(el("span", "key", m[1] + " "), el("span", "val", m[2])); return box.append(row); }
      if (/[:：]$/.test(line)) return box.append(el("div", depth <= 2 ? "ln sec" : "ln sub", line.replace(/[:：]$/, "")));
      box.append(el("div", "ln plain", line));
    });
    return box;
  }
  function probs(p) {
    const rows = Object.entries(p || {}).sort((a, b) => b[1] - a[1]);
    if (!rows.length) return null;
    const box = el("div", "probs");
    rows.slice(0, 12).forEach(([k, v]) => { const r = el("div", "prow"); const barw = el("span", "pbar"); barw.style.width = Math.max(1, v * 100) + "%"; r.append(el("span", "plabel", k), el("span", "ptrack")); r.lastChild.append(barw); r.append(el("span", "pval", (v * 100).toFixed(v < 0.01 ? 2 : 1) + "%")); box.append(r); });
    if (rows.length > 12) box.append(el("div", "dim", `另有 ${rows.length - 12} 个候选`));
    return box;
  }
  function showRun(data) {
    const main = $("#main"); main.replaceChildren();
    const m = data.meta || {}, rooms = data.rooms || [];
    const top = el("header", "top"), title = el("div", "title");
    title.append(el("h1", "", `${CH[m.character] || m.character || m.key} · 局外对局`), el("span", "entry", `${m.key}${m.ascension != null ? " · 进阶 " + m.ascension : ""}${m.actor ? " · " + m.actor : ""}`));
    if (m.outcome) { const o = m.outcome === "win" ? "win" : "loss"; title.append(el("span", "badge " + o, (o === "win" ? "通关" : "阵亡") + (m.final_floor != null ? ` · 第 ${m.final_floor} 层` : ""))); }
    top.append(title);
    const legend = el("div", "legend"); Object.entries(KIND).forEach(([k, v]) => legend.append(el("span", "swatch k-" + k, v))); top.append(legend);
    const jump = el("div", "jump"); rooms.forEach((r, i) => { const a = el("a", "room " + kindOf(r.room_type || r.room), r.room); a.href = "#room-" + i; a.title = `第 ${r.act ?? "?"} 幕 · 层 ${r.floor ?? "?"}`; jump.append(a); }); top.append(details(`房间索引（${rooms.length} 个）`, jump, true));
    main.append(top);
    let act = null;
    rooms.forEach((r, i) => {
      if (r.act != null && r.act !== act) { act = r.act; main.append(el("div", "actmark", `第 ${act} 幕`)); }
      const k = kindOf(r.room_type || r.room), sec = el("section", "turnbox roombox k-" + k); sec.id = "room-" + i;
      const hd = el("div", "turnhead"); hd.append(el("span", "roomtag k-" + k, KIND[k]), el("h2", "", r.room), el("span", "dim", `层 ${r.floor ?? "—"} · ${r.turns.filter((t) => t.role === "assistant").length} 次决定`)); sec.append(hd);
      r.turns.forEach((t, ti) => {
        if (t.role === "auto") return sec.append(el("div", "autoline", "自动执行 · " + t.text));
        if (t.role === "assistant") { const a = el("div", "bubble model"); a.append(el("div", "who-label", "示范动作" + (t.actor ? " · " + t.actor : "")), el("div", "call", t.text)); const pb = probs(t.probs); if (pb) a.append(details("老师给各候选的概率（不属于模型输入）", pb)); return sec.append(a); }
        const next = r.turns[ti + 1], pick = next && next.role === "assistant" ? (next.number ?? (next.text.match(/^(\d+)[：:]/) || [])[1]) : null;
        const b = el("div", "bubble pagebubble tint k-" + k + (t.role === "tool" ? " tool" : ""));
        const lab = el("div", "who-label", t.role === "tool" ? "工具返回" : ti ? "同一对话 · 后续页面" : "新对话 · 模型收到的页面");
        if (t.role !== "tool") { const q = el("button", "askbtn", "带这个局面去问模型"); q.onclick = () => { chat.context = { title: `${CH[m.character] || m.character || ""} ${m.ascension != null ? "进阶 " + m.ascension + " · " : ""}${r.room}`, page: t.text, teacher: next && next.role === "assistant" ? next.text : "" }; chat.turns = []; setMode("chat"); }; lab.append(q); }
        b.append(lab, renderStrategic(t.text, pick)); sec.append(b);
      });
      main.append(sec);
    });
    window.scrollTo(0, 0);
  }
  function listRuns() {
    $("#tally").textContent = `${runs.length} 份 · 来自 AlphaDefect 的局外示范翻译`;
    const nav = $("#list"); nav.replaceChildren();
    let group = null;
    runs.forEach((r) => {
      if (r.group !== group) { group = r.group; nav.append(el("div", "grouphead", group)); }
      const b = el("button", "item" + (currentRun === r.path ? " on" : "")), o = r.outcome === "win" ? "win" : r.outcome ? "loss" : "open";
      const l1 = el("div", "l1"); l1.append(el("span", "dot " + o), el("span", "", CH[r.character] || r.character || r.key));
      b.append(l1, el("div", "l2", `${r.key} · ${r.rooms} 个房间 · ${r.decisions} 次决定`));
      b.onclick = async () => { currentRun = r.path; listRuns(); showRun(await (await fetch("/api/run?p=" + encodeURIComponent(r.path))).json()); };
      nav.append(b);
    });
    if (!runs.length) nav.append(el("p", "empty", "没有局外对局数据。"));
  }
  // ---------- 对话 ----------
  const chat = { context: null, turns: [], models: [], model: "", thinking: false, busy: false };
  const STARTERS = ["给铁甲战士设计一张新的稀有牌，写出费用和效果，再说它强在哪、弱在哪。", "故障机器人进阶 10，第一幕该优先拿什么样的牌？为什么？", "评价一下「飞溅」这张牌：什么牌组里强，什么时候不该拿？"];
  function chatMessages() {
    const out = chat.turns.filter((t) => t.role !== "error").map((t) => ({ role: t.role, content: t.content }));
    if (chat.context && out.length) out[0] = { role: "user", content: `当前局面：\n${chat.context.page}\n\n${out[0].content}` };
    out.unshift({ role: "system", content: "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答；未另行说明时没有其他加成。" });   // 知识训练时用的原句
    return out;
  }
  async function sendChat(text) {
    if (chat.busy || !text.trim()) return;
    chat.turns = chat.turns.filter((t) => t.role !== "error"); chat.turns.push({ role: "user", content: text.trim() }); chat.busy = true; showChat();
    try {
      const r = await (await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ messages: chatMessages(), model: chat.model, thinking: chat.thinking }) })).json();
      if (r.error) { chat.turns.pop(); chat.turns.push({ role: "error", content: r.error, retry: text }); }
      else chat.turns.push({ role: "assistant", content: r.content, reasoning: r.reasoning, model: chat.model, usage: r.usage });
    } catch (e) { chat.turns.pop(); chat.turns.push({ role: "error", content: String(e), retry: text }); }
    chat.busy = false; showChat();
  }
  function showChat() {
    const main = $("#main"), draft = ($("#chat-input") || {}).value || ""; main.replaceChildren();
    const top = el("header", "top"), title = el("div", "title");
    title.append(el("h1", "", "和模型对话"), el("span", "entry", "不带工具，模型只能用文字回答；说的话不代表它实际会这么选"));
    const bar = el("div", "chatbar"), sel = el("select");
    chat.models.forEach((k) => { const o = el("option", "", k); o.value = k; sel.append(o); }); sel.value = chat.model; sel.onchange = () => { chat.model = sel.value; };
    const think = el("label", "check"), box = el("input"); box.type = "checkbox"; box.checked = chat.thinking; box.onchange = () => { chat.thinking = box.checked; }; think.append(box, "先思考再答");
    const clear = el("button", "ghost", "清空对话"); clear.onclick = () => { chat.turns = []; showChat(); };
    bar.append(el("span", "dim2", "回答的模型"), sel, think, clear); top.append(title, bar);
    if (!chat.models.length) top.append(el("div", "err", "浏览服务启动时没有配置推理服务，暂时不能对话。"));
    main.append(top);
    if (chat.context) {
      const c = el("div", "bubble pagebubble tint k-unk ctx"), lab = el("div", "who-label", "附带的局面 · " + chat.context.title), drop = el("button", "askbtn", "不带局面");
      drop.onclick = () => { chat.context = null; showChat(); }; lab.append(drop);
      c.append(lab, details("展开模型会看到的页面", renderStrategic(chat.context.page, null)));
      if (chat.context.teacher) c.append(el("div", "dim2 teacherline", "老师在这里的做法（模型看不到）：" + chat.context.teacher));
      main.append(c);
    }
    chat.turns.forEach((t) => {
      if (t.role === "error") { const e = el("div", "bubble tool illegal"); const again = el("button", "askbtn", "重试"); again.onclick = () => sendChat(t.retry); e.append(el("div", "err", "没有得到回答：" + t.content), again); return main.append(e); }
      const b = el("div", "bubble " + (t.role === "user" ? "mine" : "model"));
      b.append(el("div", "who-label", t.role === "user" ? "你" : (t.model || "模型") + (t.usage ? ` · 输出 ${t.usage.completion_tokens} token` : "")));
      if (t.reasoning) b.append(details("思考过程", el("div", "reasoning", t.reasoning), !t.content));
      b.append(el("div", t.content ? "say" : "say dim", t.content || (t.reasoning ? "（模型写完思考就停了，没有另外给出回答；它想说的都在上面的思考里）" : "（空回答）"))); main.append(b);
    });
    if (chat.busy) main.append(el("div", "bubble model dim", "正在回答…"));
    if (!chat.turns.length && !chat.context) { const s = el("div", "starters"); s.append(el("div", "dim2", "可以从这些问起，也可以到「局外对局」里点某个页面上的「带这个局面去问模型」：")); STARTERS.forEach((q) => { const b = el("button", "starter", q); b.onclick = () => sendChat(q); s.append(b); }); main.append(s); }
    if (!chat.turns.length && chat.context) { const s = el("div", "starters"); ["这里你会怎么选？说出理由。", chat.context.teacher ? `有人在这里的做法是：${chat.context.teacher}。你同意吗？为什么？` : null, "这个局面下我的牌组最缺什么？"].filter(Boolean).forEach((q) => { const b = el("button", "starter", q); b.onclick = () => sendChat(q); s.append(b); }); main.append(s); }
    const form = el("div", "composer"), ta = el("textarea"), go = el("button", "send", "发送");
    ta.id = "chat-input"; ta.rows = 3; ta.placeholder = "输入问题，Ctrl/⌘ + Enter 发送"; ta.value = draft; go.disabled = chat.busy || !chat.models.length;
    const fire = () => { const v = ta.value; ta.value = ""; sendChat(v); };
    go.onclick = fire; ta.onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); fire(); } };
    form.append(ta, go); main.append(form);
    if (chat.turns.length) form.scrollIntoView({ block: "end" }); else window.scrollTo(0, 0);
    ta.focus();
  }
  function setMode(next) {
    mode = next;
    $("#tab-fight").classList.toggle("on", mode === "fight"); $("#tab-run").classList.toggle("on", mode === "run"); $("#tab-chat").classList.toggle("on", mode === "chat");
    document.querySelector(".filters").hidden = mode !== "fight";
    document.title = mode === "run" ? "局外对局" : mode === "chat" ? "和模型对话" : "战斗轨迹";
    $("#tally").hidden = $("#list").hidden = mode === "chat";
    if (mode === "chat") return showChat();
    list();
  }

  // ---------- 列表 ----------
  function list() {
    if (mode === "run") return listRuns();
    const g = $("#f-group").value, room = $("#f-room").value, out = $("#f-out").value;
    const rows = fights.filter((f) => (!g || f.group === g) && (!room || f.room === room) && (!out || outcomeOf(f) === out));
    const t = { win: 0, loss: 0, open: 0 }; rows.forEach((f) => t[outcomeOf(f)]++);
    $("#tally").textContent = `${rows.length} 场 · 胜 ${t.win} · 亡 ${t.loss} · 未打完 ${t.open}`;
    const nav = $("#list"); nav.replaceChildren();
    rows.forEach((f) => {
      const b = el("button", "item" + (current === f.path ? " on" : ""));
      const o = outcomeOf(f);
      const l1 = el("div", "l1"); l1.append(el("span", "dot " + o), el("span", "", `${CH[f.character] || f.character} · ${ROOM[f.room] || f.room}`), el("span", "loss", f.enemy_loss != null ? `−${f.enemy_loss}` : ""));
      b.append(l1, el("div", "l2", `${f.entry} · 种子${f.world_seed} · ${f.requests} 次请求${f.done ? "" : " · 进行中"}`));
      b.onclick = async () => { current = f.path; list(); show(await (await fetch("/api/fight?p=" + encodeURIComponent(f.path))).json(), f); };
      nav.append(b);
    });
  }
  async function load() {
    if (mode === "chat") return;
    fetch("/api/runs").then((r) => r.json()).then((x) => { runs = x; if (mode === "run") list(); }).catch(() => {});
    fights = await (await fetch("/api/fights")).json();
    const sel = $("#f-group"), keep = sel.value;
    sel.replaceChildren(el("option", "", "全部分组")); sel.firstChild.value = "";
    [...new Set(fights.map((f) => f.group))].forEach((g) => { const o = el("option", "", `${g}（${fights.filter((f) => f.group === g).length}）`); o.value = g; sel.append(o); });
    sel.value = keep; list();
    const linked = !current && fights.find(f => f.path === new URLSearchParams(location.search).get("fight"));
    if (linked) {
      current = linked.path; sel.value = linked.group; list();
      show(await (await fetch("/api/fight?p=" + encodeURIComponent(linked.path))).json(), linked);
    }
  }
  ["#f-group", "#f-room", "#f-out"].forEach((s) => $(s).addEventListener("change", list));
  $("#tab-fight").onclick = () => { setMode("fight"); load(); }; $("#tab-run").onclick = () => { setMode("run"); load(); }; $("#tab-chat").onclick = () => setMode("chat");
  const want = new URLSearchParams(location.search).get("view"); if (want === "run" || want === "chat") mode = want;
  fetch("/api/chat-info").then((r) => r.json()).then((x) => { chat.models = x.models || []; chat.model = chat.models[0] || ""; if (mode === "chat") showChat(); }).catch(() => {});
  setMode(mode); if (mode === "chat") { mode = "run"; load(); mode = "chat"; } else load(); setInterval(load, 30000);
})();
