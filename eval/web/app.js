"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const ui = {
    list: $("run-list"), count: $("run-count"), hint: $("run-hint"),
    title: $("run-title"), description: $("run-description"), status: $("run-status"),
    header: $("header-run"), model: $("model-label"), metrics: $("metrics"),
    notice: $("dataset-notice"), conversation: $("conversation"), search: $("search"),
    summary: $("search-summary"), position: $("decision-position"),
    previous: $("previous-decision"), next: $("next-decision"),
    menu: $("menu-toggle"), scrim: $("sidebar-scrim"), system: $("system-context"),
  };
  const state = {
    runs: [], model: "Qwen3-4B-Instruct-2507", selected: null, detail: null,
    controller: null, requestId: 0, query: "", decisions: [], active: -1,
    scrollFrame: null, searchTimer: null,
  };
  const numberFormat = new Intl.NumberFormat("zh-CN");
  const present = (value) => value !== null && value !== undefined && value !== "";
  const display = (value) => {
    if (!present(value)) return "—";
    if (typeof value === "object") return JSON.stringify(value, null, 2);
    return String(value);
  };
  const numeric = (value) => typeof value === "number" && Number.isFinite(value);
  const formatNumber = (value) => numeric(value) ? numberFormat.format(value) : display(value);
  const normalize = (value) => String(value ?? "").normalize("NFKC").toLocaleLowerCase("zh-CN");
  const statusKind = (run) => {
    if (run?.status === "victory" || run?.won === true) return "victory";
    if (["death", "defeat", "loss", "dead"].includes(run?.status) || (!present(run?.status) && run?.won === false)) return "defeat";
    return "other";
  };
  const statusLabel = (run) => {
    const kind = statusKind(run);
    if (kind === "victory") return "胜利";
    if (kind === "defeat") return "战败";
    const labels = { error: "异常", budget_exhausted: "预算耗尽", running: "未结束", incomplete: "未结束" };
    return labels[run?.status] || (present(run?.status) ? display(run.status) : "未结束");
  };
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = display(text);
    return node;
  }
  function rawDetails(label, value) {
    const details = el("details", "raw-details");
    details.append(el("summary", "", label));
    // Long raw inputs are attached only when opened; all log content remains plain text.
    details.addEventListener("toggle", () => {
      if (details.open && details.childElementCount === 1) {
        const pre = el("pre", "raw-content", value);
        pre.tabIndex = 0;
        details.append(pre);
      }
    });
    return details;
  }
  // ---- 紧凑布局输入的着色视图：只影响本页显示，日志与模型输入不变 ----
  const ROOM_CLASS = { "火": "fire", "精": "elite", "店": "shop", "宝": "chest", "?": "unknown", "？": "unknown", "战": "fight", "首领": "boss", "先古": "ancient" };
  const ROOM_RE = /(先古|首领|战|精|火|店|宝|\?|？)(\(\d+,\d+\))?/g;
  const COUNT_RE = /(火|精|店|问|怪)(\d+(?:[–-]\d+)?)/g;
  const COUNT_CLASS = { "火": "fire", "精": "elite", "店": "shop", "问": "unknown", "怪": "fight" };
  const isCompactInput = (text) => typeof text === "string" && (/(^|\n)\s*v\d+\.\d+\.\d+\|/.test(text) || text.includes("路线候选（") || (text.includes("局面更新:") && /\n\s*- \d+: /.test(text)));
  function piece(parent, className, text) {
    if (text === undefined || text === null || text === "") return null;
    const node = document.createElement("span");
    if (className) node.className = className;
    node.textContent = String(text);
    parent.append(node);
    return node;
  }
  function appendMatches(parent, text, regex, onMatch) {
    let last = 0;
    for (const match of text.matchAll(regex)) {
      piece(parent, "cv-dim", text.slice(last, match.index));
      onMatch(match);
      last = match.index + match[0].length;
    }
    piece(parent, "cv-dim", text.slice(last));
  }
  function appendRoute(parent, text) {
    appendMatches(parent, text, ROOM_RE, (match) => {
      const room = piece(parent, `cv-room cv-${ROOM_CLASS[match[1]]}`, match[1]);
      piece(room, "cv-coord", match[2]);
    });
  }
  function appendCounts(parent, text) {
    appendMatches(parent, text, COUNT_RE, (match) => {
      const count = piece(parent, `cv-count cv-${COUNT_CLASS[match[1]]}`, match[1]);
      piece(count, "cv-count-number", match[2]);
    });
  }
  function appendItems(parent, text) {
    // 牌组／遗物／药水列表：名称、升级号、_附魔或_计数、×张数分开着色。
    text.split(/,\s*/).forEach((item, index) => {
      if (index) piece(parent, "cv-dim", ", ");
      const match = item.match(/^(.*?)(\+)?(?:_([^×]+))?(?:×(\d+))?$/);
      if (!match) { piece(parent, "cv-item", item); return; }
      const node = piece(parent, "cv-item", match[1]);
      if (!node) { piece(parent, "cv-item", item); return; }
      piece(node, "cv-upgrade", match[2]);
      if (match[3]) piece(node, "cv-suffix", `_${match[3]}`);
      if (match[4]) piece(node, "cv-times", `×${match[4]}`);
    });
  }
  function appendPlain(parent, text) {
    appendMatches(parent, text, /\$\d+|->/g, (match) => piece(parent, match[0] === "->" ? "cv-arrow" : "cv-gold", match[0]));
  }
  function compactLine(raw, context) {
    const indent = raw.length - raw.trimStart().length;
    const text = raw.trim();
    const line = document.createElement("div");
    line.className = "cv-line";
    line.style.paddingLeft = `${indent}ch`;
    if (!text) { line.classList.add("cv-blank"); return line; }
    const header = text.split("|");
    if (/^v\d+\.\d+\.\d+\|/.test(text) && header.length === 8) {
      line.classList.add("cv-header");
      const top = document.createElement("div");
      header.slice(0, 5).forEach((part) => piece(top, "cv-chip", part));
      const boss = piece(top, "cv-chip cv-boss", "首领 ");
      piece(boss, "", header[5]);
      const relics = document.createElement("div");
      piece(relics, "cv-key", "遗物 ");
      appendItems(relics, header[6]);
      const deck = document.createElement("div");
      piece(deck, "cv-key", "牌组 ");
      appendItems(deck, header[7]);
      line.append(top, relics, deck);
      return line;
    }
    if (text.startsWith("玩家:")) {
      line.classList.add("cv-player");
      text.slice(3).trim().split("|").forEach((part, index) => {
        if (index) piece(line, "cv-dim", " | ");
        if (index === 0) { piece(line, "cv-key", "玩家 "); piece(line, "cv-hp", part); return; }
        if (part.startsWith("金币")) { piece(line, "cv-gold", part); return; }
        const colon = part.indexOf(":");
        if (colon < 0) { piece(line, "", part); return; }
        piece(line, "cv-key", part.slice(0, colon + 1) + " ");
        appendItems(line, part.slice(colon + 1).trim());
      });
      return line;
    }
    if (text.startsWith("路线候选")) { context.section = "candidates"; line.classList.add("cv-section"); piece(line, "", text); return line; }
    if (text.startsWith("当前决策")) { context.section = "decision"; line.classList.add("cv-section"); piece(line, "", text); return line; }
    if (text.startsWith("本步规则")) { context.section = ""; line.classList.add("cv-rule"); piece(line, "", text); return line; }
    if (/^(前半程|后半程|起步段|中段)[:：]?$/.test(text)) { line.classList.add("cv-subsection"); piece(line, "", text); return line; }
    const option = text.match(/^- (\d+): (.*)$/);
    if (option) {
      line.classList.add("cv-option");
      piece(line, "cv-badge", option[1]);
      const body = document.createElement("span");
      body.className = "cv-option-body";
      const bar = option[2].lastIndexOf(" | ");
      if (option[2].includes("→") && bar > 0) {
        appendRoute(body, option[2].slice(0, bar));
        piece(body, "cv-dim", " | ");
        appendCounts(body, option[2].slice(bar + 3));
      } else if (option[2].includes("→") || /前往 /.test(option[2])) appendRoute(body, option[2]);
      else appendPlain(body, option[2]);
      line.append(body);
      return line;
    }
    const colon = text.indexOf(":");
    if (colon > 0 && colon < 12) {
      const key = text.slice(0, colon);
      const value = text.slice(colon + 1).trim();
      piece(line, "cv-key", `${key}: `);
      if (key === "计划路线" || key === "当前房间") appendRoute(line, value);
      else if (key === "稀有牌概率") piece(line, "cv-odds", value);
      else appendPlain(line, value);
      return line;
    }
    appendPlain(line, text);
    return line;
  }
  function compactView(text) {
    const view = document.createElement("div");
    view.className = "compact-view";
    const context = { section: "" };
    for (const raw of text.split("\n")) view.append(compactLine(raw, context));
    return view;
  }
  function statePanel(target, title, message, retry, loading = false) {
    const panel = el("div", "state-panel");
    if (loading) panel.append(el("span", "spinner"));
    panel.append(el("h2", "", title), el("p", "", message));
    if (retry) {
      const button = el("button", "retry-button", "重新加载");
      button.type = "button";
      button.addEventListener("click", retry);
      panel.append(button);
    }
    target.replaceChildren(panel);
  }
  async function fetchJson(path, signal) {
    const response = await fetch(path, { signal, headers: { Accept: "application/json" }, cache: "no-store" });
    if (!response.ok) throw new Error(`读取失败（HTTP ${response.status}）`);
    try { return await response.json(); }
    catch { throw new Error("服务返回的内容不是有效 JSON。"); }
  }
  function setMenu(open) {
    document.body.classList.toggle("menu-open", open);
    ui.menu.setAttribute("aria-expanded", String(open));
    ui.menu.setAttribute("aria-label", open ? "关闭对局列表" : "打开对局列表");
    ui.scrim.hidden = !open;
  }
  function renderRunList() {
    const fragment = document.createDocumentFragment();
    for (const run of state.runs) {
      const button = el("button", "run-button");
      button.type = "button";
      button.dataset.runId = String(run.id);
      button.setAttribute("aria-current", String(run.id === state.selected));
      button.setAttribute("aria-label", `种子 ${display(run.seed)}，${statusLabel(run)}，${formatNumber(run.requests)} 次模型请求`);
      const line = el("span", "run-button-line");
      line.append(el("span", "run-seed", `Seed ${display(run.seed).padStart(2, "0")}`), el("span", `run-result ${statusKind(run)}`, `${statusKind(run) === "victory" ? "● " : ""}${statusLabel(run)}`));
      button.append(line, el("span", "run-subtitle", `${formatNumber(run.requests)} 次请求 · 第 ${display(run.floor)} 层`));
      button.addEventListener("click", () => {
        setMenu(false);
        if (state.selected !== run.id || !state.detail) loadRun(run.id);
      });
      fragment.append(button);
    }
    ui.list.replaceChildren(fragment);
  }
  function renderOverview(run) {
    ui.header.textContent = `Seed ${display(run.seed).padStart(2, "0")}`;
    ui.title.textContent = `种子 ${display(run.seed).padStart(2, "0")} · ${statusLabel(run)}`;
    ui.status.textContent = statusLabel(run);
    ui.status.className = `status-badge ${statusKind(run)}`;
    ui.status.hidden = false;
    const wins = state.runs.filter((item) => statusKind(item) === "victory").length;
    const denominator = state.runs.length;
    if (statusKind(run) === "victory" && wins === 1) {
      ui.description.textContent = `当前展示 ${denominator} 局中的唯一胜局（1/${denominator}）；可在左侧查看其他对局。`;
    } else {
      ui.description.textContent = `本批次胜利 ${wins}/${denominator} 局。当前为${statusLabel(run)}记录，按真实执行顺序展示。`;
    }
    const metrics = [["模型请求", run.requests, "次"], ["执行步数", run.steps, "步"], ["自动执行", run.auto_steps ?? 0, "步"], ["到达层数", run.floor, "层"]];
    ui.metrics.replaceChildren(...metrics.map(([label, value, unit]) => {
      const node = el("div", "metric");
      const number = el("span", "metric-value", formatNumber(value));
      number.append(el("span", "metric-unit", unit));
      node.append(el("span", "metric-label", label), number);
      return node;
    }));
  }
  function message(type, avatar, name, label) {
    const row = el("div", `message ${type}-message`);
    const icon = el("div", "avatar", avatar);
    icon.setAttribute("aria-hidden", "true");
    const body = el("div", "message-body");
    const heading = el("div", "message-label");
    heading.append(el("strong", "", name));
    if (label) heading.append(el("span", "", label));
    const bubble = el("div", "bubble");
    body.append(heading, bubble);
    row.append(icon, body);
    return { row, bubble };
  }
  function actionDescription(action) {
    if (action && typeof action === "object") {
      const id = action["动作"] ?? action.action;
      const description = action["说明"] ?? action.description;
      if (present(description)) return `${present(id) ? `动作 ${display(id)} · ` : ""}${display(description)}`;
      return display(action);
    }
    return display(action);
  }
  function contextLabel(event) {
    const mode = { independent: "独立输入", conversation: "连续对话" };
    const parts = [`输入模式：${mode[event.input_mode] || event.input_mode || "独立输入"}`];
    if (present(event.conversation_segment)) parts.push(`对话段：${display(event.conversation_segment)}`);
    if (present(event.context_reset)) parts.push(`上下文重开：${display(event.context_reset)}`);
    if (present(event.context_reset_reason)) parts.push(`重开原因：${display(event.context_reset_reason)}`);
    return parts.join(" · ");
  }
  function renderInput(event) {
    const { row, bubble } = message("input", "局", "用户 / 局面输入", "本次新增用户消息");
    bubble.append(el("p", "source-label", contextLabel(event)));
    const compact = isCompactInput(event.input);
    if (!compact) {
    bubble.append(el("h3", "phase-title", event.phase || "战略决策"));
    const tags = el("div", "state-tags");
    const fields = [
      ["health", "HP", present(event.hp) ? `${display(event.hp)} / ${display(event.max_hp)}` : null],
      ["gold", "金币", event.gold], ["", "幕", event.act], ["", "层", event.floor], ["", "房间", event.room],
    ];
    for (const [cls, label, value] of fields) {
      if (present(value)) tags.append(el("span", cls, `${label} ${display(value)}`));
    }
    if (tags.childElementCount) bubble.append(tags);
    const actions = Array.isArray(event.actions) ? event.actions : [];
    bubble.append(el("div", "action-heading", `当步合法动作 · ${actions.length} 项（仅展示，不可执行）`));
    if (actions.length) {
      const list = el("ul", "actions");
      for (const action of actions) {
        const item = el("li");
        if (action && typeof action === "object") {
          item.append(el("span", "action-id", action["动作"] ?? action.action ?? "·"), el("span", "action-text", action["说明"] ?? action.description ?? action));
        } else item.append(el("span", "action-text", action));
        list.append(item);
      }
      bubble.append(list);
    } else bubble.append(el("p", "reply-text muted", "日志未记录合法动作列表。"));
    }
    if (compact) bubble.append(compactView(event.input));
    if (present(event.input)) bubble.append(rawDetails(isCompactInput(event.input) ? "展开原始文本（模型实际收到的内容）" : "展开本次新增用户消息", event.input));
    else bubble.append(el("p", "reply-text muted", "日志未记录本次用户消息。"));
    if (present(event.snapshot)) bubble.append(rawDetails("展开当前完整公开局面", event.snapshot));
    return row;
  }
  function parseReply(content) {
    if (typeof content !== "string") return content;
    try { return JSON.parse(content); } catch { /* Preserve non-JSON replies verbatim below. */ }
    const fenced = content.trim().match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
    if (fenced) {
      try { return JSON.parse(fenced[1]); } catch { /* No inferred reply on invalid JSON. */ }
    }
    return null;
  }
  function renderReply(reply, index, inputShown) {
    const { row, bubble } = message("model", "Q", "Qwen 模型回复", `第 ${display(reply.attempt ?? index + 1)} 次尝试`);
    const parsed = parseReply(reply.content);
    let reason = parsed && typeof parsed === "object" ? (parsed["理由"] ?? parsed.reason ?? parsed.explanation) : null;
    if (!present(reason)) reason = present(reply.content) ? reply.content : "日志未记录回复正文。";
    const selected = parsed && typeof parsed === "object" ? (parsed["动作"] ?? parsed.action) : null;
    bubble.append(el("p", `reply-text${present(reply.content) ? "" : " muted"}`, reason));
    if (present(selected)) bubble.append(el("div", "reply-selection", `模型选择 · ${display(selected)}`));
    const metadata = el("div", "reply-meta");
    if (present(reply.usage?.prompt_tokens)) metadata.append(el("span", "", `输入 ${formatNumber(reply.usage.prompt_tokens)} tokens`));
    if (present(reply.usage?.completion_tokens)) metadata.append(el("span", "", `输出 ${formatNumber(reply.usage.completion_tokens)} tokens`));
    if (present(reply.latency_seconds)) metadata.append(el("span", "", `${numeric(reply.latency_seconds) ? reply.latency_seconds.toFixed(2) : display(reply.latency_seconds)} s`));
    if (present(reply.finish_reason) && reply.finish_reason !== "stop") metadata.append(el("span", "", `结束原因 ${display(reply.finish_reason)}`));
    if (metadata.childElementCount) bubble.append(metadata);
    if (present(reply.content)) bubble.append(rawDetails("展开原始回复 / JSON", reply.content));
    if (reply.input_mode) bubble.append(el("p", "source-label", contextLabel(reply)));
    if (present(reply.input) && reply.input !== inputShown) {
      if (isCompactInput(reply.input)) bubble.append(el("div", "action-heading", "该次新增用户消息"), compactView(reply.input));
      bubble.append(rawDetails("展开该次新增用户消息（含可能的修复提示）", reply.input));
    }
    if (Array.isArray(reply.messages) && reply.messages.length) bubble.append(rawDetails("展开本次实际messages", reply.messages));
    return row;
  }
  function renderExecution(execution) {
    const row = el("div", "execution-message");
    const bubble = el("div", "bubble");
    bubble.append(el("span", "execution-label", "系统实际执行"));
    if (execution && present(execution.selection)) {
      bubble.append(el("span", "execution-text", actionDescription(execution.selection)));
    } else bubble.append(el("span", "execution-text", "日志未记录执行选择"));
    if (present(execution?.source)) {
      const sources = { model: "模型选择", fallback: "合法回退", route_group: "路线计划", teacher: "老师策略" };
      bubble.append(el("div", "source-label", `来源：${sources[execution.source] || display(execution.source)}`));
    }
    row.append(bubble);
    return row;
  }
  function renderDecision(event) {
    const article = el("article", "decision");
    article.dataset.step = display(event.step);
    article.setAttribute("aria-label", `第 ${display(event.step)} 步，${event.phase || "战略决策"}`);
    const heading = el("div", "decision-heading");
    heading.append(el("span", "step-label", `STEP ${display(event.step)}${present(event.floor) ? ` · 第 ${display(event.floor)} 层` : ""}`));
    article.append(heading, renderInput(event));
    const replies = Array.isArray(event.replies) ? event.replies : [];
    replies.forEach((reply, index) => article.append(renderReply(reply, index, event.input)));
    if (!replies.length) {
      const missing = message("model", "Q", "Qwen 模型回复", "");
      missing.bubble.append(el("p", "reply-text muted", "此决策没有已保存的模型回复。"));
      article.append(missing.row);
    }
    article.append(renderExecution(event.execution));
    for (const error of Array.isArray(event.errors) ? event.errors : []) {
      const card = el("div", "error-card", `记录中的异常：${display(error?.message ?? error)}`);
      if (error.input_mode) card.append(el("p", "source-label", contextLabel(error)));
      if (present(error.input) && error.input !== event.input) card.append(rawDetails("展开该次新增用户消息", error.input));
      if (Array.isArray(error.messages) && error.messages.length) card.append(rawDetails("展开本次实际messages", error.messages));
      article.append(card);
    }
    return article;
  }
  function renderBattle(event) {
    const details = el("details", "battle");
    details.append(el("summary", "", `战斗 MCTS · 第 ${display(event.floor)} 层 · 步骤 ${display(event.start_step)}—${display(event.end_step)} · ${formatNumber(event.count)} 次执行`));
    const body = el("div", "battle-body");
    body.append(el("p", "", "战斗由 MCTS 执行。原日志没有逐卡出牌，以下只展示已记录的步骤，不补造战斗过程。"));
    details.addEventListener("toggle", () => {
      if (!details.open || details.childElementCount > 1) return;
      const steps = el("div", "battle-steps");
      for (const step of Array.isArray(event.steps) ? event.steps : []) {
        steps.append(el("span", "battle-step", `步骤 ${display(step.step)}${present(step.floor) ? ` · 第 ${display(step.floor)} 层` : ""}`));
      }
      if (steps.childElementCount) body.append(steps);
      details.append(body);
    });
    return details;
  }
  function renderAuto(event) {
    const card = el("section", "execution-message");
    const bubble = el("div", "bubble");
    bubble.append(el("strong", "execution-label", `自动执行 · 第 ${display(event.step)} 步 · 第 ${display(event.floor)} 层`),
      el("p", "reply-text", event.description));
    card.append(bubble);
    return card;
  }
  function renderEnd(event) {
    const card = el("section", `end-card ${statusKind(event)}`);
    card.append(el("h2", "", `对局结束 · ${statusLabel(event)}`), el("p", "", `第 ${display(event.floor)} 层 · 共 ${formatNumber(event.steps)} 步 · 原始历史记录`), rawDetails("查看原始结束记录", event));
    return card;
  }
  function searchable(event) {
    if (event.kind === "auto") return normalize(event.description);
    return normalize(JSON.stringify({ phase: event.phase, input: event.input, snapshot: event.snapshot, actions: event.actions,
      replies: event.replies?.map(({ content, input }) => ({ content, input })), execution: event.execution,
      errors: event.errors?.map(({ message, input }) => ({ message, input })) }));
  }
  function renderSystemContext(detail) {
    ui.system.replaceChildren();
    ui.system.hidden = !present(detail.system_prompt);
    if (ui.system.hidden) return;
    const details = rawDetails("固定系统提示 · 展开查看（采集代码提供）", detail.system_prompt);
    const source = el("p", "system-source", `来源：${display(detail.system_prompt_source || "采集代码中的固定提示；日志未逐次重复保存")}。下方逐步展示本次新增用户消息与回复，实际messages可展开查看。界面按钮与折叠说明不属于模型输入。`);
    ui.system.append(details, source);
  }
  function renderEvents() {
    const events = state.detail?.events;
    if (!Array.isArray(events)) return;
    const query = normalize(state.query.trim());
    const fragment = document.createDocumentFragment();
    state.decisions = [];
    state.active = -1;
    let total = 0;
    let autoTotal = 0;
    let autoMatches = 0;
    let hasEnd = false;
    for (const event of events) {
      if (event.kind === "decision") {
        total += 1;
        if (query && !searchable(event).includes(query)) continue;
        const article = renderDecision(event);
        state.decisions.push(article);
        fragment.append(article);
      } else if (event.kind === "auto") {
        autoTotal += 1;
        if (query && !searchable(event).includes(query)) continue;
        autoMatches += 1;
        fragment.append(renderAuto(event));
      } else if (!query && event.kind === "battle") fragment.append(renderBattle(event));
      else if (!query && event.kind === "end") { fragment.append(renderEnd(event)); hasEnd = true; }
      else if (!query && event.kind === "error") fragment.append(el("div", "error-card", `步骤 ${display(event.step)} · 异常记录\n${display(event.message)}`));
    }
    if (!query && !hasEnd && state.detail.end) fragment.append(renderEnd(state.detail.end));
    if (!query && state.detail.start) {
      const metadata = el("div", "metadata");
      metadata.append(rawDetails("查看原始开始元数据", state.detail.start));
      fragment.append(metadata);
    }
    ui.conversation.replaceChildren(fragment);
    ui.summary.hidden = !query;
    if (query) ui.summary.textContent = `“${state.query.trim()}” · 匹配 ${state.decisions.length}/${total} 个决策、${autoMatches}/${autoTotal} 个自动执行；搜索覆盖原始局面、动作、模型回复、实际执行及自动执行说明。`;
    if (!events.length) statePanel(ui.conversation, "本局暂无事件", "该日志尚未保存局面或模型回复。");
    else if (query && !state.decisions.length && !autoMatches) statePanel(ui.conversation, "没有找到匹配记录", "试试其他牌名、动作或理由中的关键词，或清空搜索查看整局。");
    if (!query && !state.detail.end && !hasEnd && events.length) {
      ui.conversation.append(el("div", "end-card", "记录到此为止 · 尚无结束记录"));
    }
    if (state.decisions.length) state.active = 0;
    updateNavigation();
  }
  function updateNavigation() {
    ui.position.textContent = state.decisions.length ? `${state.active + 1} / ${state.decisions.length} 决策` : "0 / 0 决策";
    ui.previous.disabled = state.active <= 0;
    ui.next.disabled = state.active < 0 || state.active >= state.decisions.length - 1;
    state.decisions.forEach((node, index) => node.classList.toggle("is-current", index === state.active));
  }
  function navigate(offset) {
    const next = state.active + offset;
    if (next < 0 || next >= state.decisions.length) return;
    state.active = next;
    updateNavigation();
    state.decisions[next].scrollIntoView({ behavior: "instant", block: "start" });
  }
  async function loadRun(id) {
    if (state.searchTimer) clearTimeout(state.searchTimer);
    state.controller?.abort();
    state.controller = new AbortController();
    const requestId = ++state.requestId;
    state.selected = id;
    state.detail = null;
    state.query = "";
    state.decisions = [];
    state.active = -1;
    ui.search.value = "";
    ui.search.disabled = true;
    ui.summary.hidden = true;
    ui.system.hidden = true;
    ui.conversation.setAttribute("aria-busy", "true");
    updateNavigation();
    renderRunList();
    const run = state.runs.find((item) => item.id === id);
    if (run) renderOverview(run);
    window.scrollTo({ top: 0, behavior: "instant" });
    statePanel(ui.conversation, "正在读取对局", "只读取已有日志，不调用模型。", null, true);
    try {
      const data = await fetchJson(`/api/runs/${encodeURIComponent(id)}`, state.controller.signal);
      if (requestId !== state.requestId) return;
      if (!data || !Array.isArray(data.events)) throw new Error("对局详情缺少有效的 events 列表。");
      state.detail = data;
      if (data.run) renderOverview(data.run);
      renderSystemContext(data);
      renderEvents();
      ui.search.disabled = false;
      document.title = `${ui.title.textContent} · 尖塔对局`;
    } catch (error) {
      if (requestId !== state.requestId || error.name === "AbortError") return;
      statePanel(ui.conversation, "对局读取失败", `${error.message}\n可选择其他对局，或重试当前记录。`, () => loadRun(id));
    } finally {
      if (requestId === state.requestId) ui.conversation.setAttribute("aria-busy", "false");
    }
  }
  async function loadRuns() {
    ui.list.setAttribute("aria-busy", "true");
    statePanel(ui.list, "读取对局列表", "", null, true);
    try {
      const data = await fetchJson("/api/runs");
      if (!data || !Array.isArray(data.runs)) throw new Error("服务未返回有效的 runs 列表。");
      state.runs = data.runs;
      state.model = data.model || state.model;
      ui.model.textContent = `${state.model} · 战略决策回放`;
      ui.count.textContent = formatNumber(state.runs.length);
      ui.notice.hidden = !present(data.notice);
      ui.notice.textContent = present(data.notice) ? display(data.notice) : "";
      const wins = state.runs.filter((run) => statusKind(run) === "victory").length;
      ui.hint.textContent = state.runs.length ? `${state.runs.length} 局真实记录 · 胜利 ${wins}/${state.runs.length} 局\n默认展示种子 4 的胜局` : "尚无可读取的对局";
      if (!state.runs.length) {
        ui.list.replaceChildren();
        ui.title.textContent = "暂无历史对局";
        ui.conversation.setAttribute("aria-busy", "false");
        statePanel(ui.conversation, "暂无历史对局", "本地日志列表为空。此界面只读，不会启动新对局。", loadRuns);
        return;
      }
      const defaultRun = state.runs.find((run) => Number(run.seed) === 4 && statusKind(run) === "victory") || state.runs.find((run) => statusKind(run) === "victory") || state.runs[0];
      ui.hint.textContent = `${state.runs.length} 局真实记录 · 胜利 ${wins}/${state.runs.length} 局${statusKind(defaultRun) === "victory" ? ` · 默认胜局种子 ${display(defaultRun.seed)}` : ""}`;
      await loadRun(defaultRun.id);
    } catch (error) {
      ui.hint.textContent = "无法读取对局列表";
      ui.title.textContent = "历史记录暂时不可用";
      ui.conversation.setAttribute("aria-busy", "false");
      statePanel(ui.list, "读取失败", error.message, loadRuns);
      statePanel(ui.conversation, "无法连接日志服务", `${error.message}\n请通过本地 HTTP 日志服务访问本页；无需模型服务。`, loadRuns);
    } finally { ui.list.setAttribute("aria-busy", "false"); }
  }
  ui.menu.addEventListener("click", () => setMenu(!document.body.classList.contains("menu-open")));
  ui.scrim.addEventListener("click", () => { setMenu(false); ui.menu.focus(); });
  ui.previous.addEventListener("click", () => navigate(-1));
  ui.next.addEventListener("click", () => navigate(1));
  ui.search.addEventListener("input", () => {
    if (state.searchTimer) clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(() => {
      state.query = ui.search.value;
      renderEvents();
      // Keep a user who searched near the end of a long run beside the results.
      document.querySelector(".toolbar").scrollIntoView({ block: "start", behavior: "instant" });
    }, 180);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && document.body.classList.contains("menu-open")) {
      setMenu(false); ui.menu.focus();
    }
    const editing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || "") || document.activeElement?.isContentEditable;
    if (event.key === "/" && !editing && !ui.search.disabled && !event.ctrlKey && !event.metaKey && !event.altKey) {
      event.preventDefault(); ui.search.focus();
    }
  });
  window.addEventListener("scroll", () => {
    if (state.scrollFrame !== null || !state.decisions.length) return;
    state.scrollFrame = requestAnimationFrame(() => {
      state.scrollFrame = null;
      let active = 0;
      for (let index = 0; index < state.decisions.length; index++) {
        if (state.decisions[index].getBoundingClientRect().top <= 150) active = index;
        else break;
      }
      if (state.active !== active) { state.active = active; updateNavigation(); }
    });
  }, { passive: true });
  window.matchMedia("(min-width: 761px)").addEventListener("change", (event) => { if (event.matches) setMenu(false); });
  loadRuns();
})();
