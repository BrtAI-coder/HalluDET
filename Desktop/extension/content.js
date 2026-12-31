(() => {
  "use strict";
  const host = location.hostname;
  const source = host.includes("openai.com") || host === "chatgpt.com" ? "ChatGPT"
    : host === "claude.ai" ? "Claude" : host === "gemini.google.com" ? "Gemini" : "DeepSeek";

  const labels = {
    support: ["Destekleniyor", "#65d6ad"],
    contradiction: ["Çelişki saptandı", "#ff8b97"],
    unknown: ["Belirsiz", "#e7bc78"]
  };
  const states = new Map();
  let route = null;
  let initialized = false;
  let routeChangedAt = Date.now();
  let configuration = {paired: false, automatic: true};
  let configAt = 0;
  let scanning = false;
  let pendingPrompt = null;

  const chatgptUser = '[data-chatgpt-search-unit-key$=":user"]';
  const chatgptAssistant = '[data-chatgpt-search-unit-key$=":assistant"][data-chatgpt-assistant-response]';
  const chatgptComposer = '#prompt-textarea, [data-testid="composer-text-input"], [contenteditable="true"][role="textbox"]';

  const css = `
    :host{display:block;margin:14px 0 18px;color-scheme:dark;isolation:isolate}
    *{box-sizing:border-box} .card{font:14px/1.45 "Segoe UI",system-ui,sans-serif;max-width:100%;background:#171c27;color:#edf0f7;border:1px solid #35415a;border-radius:13px;padding:13px 15px}
    .top{display:flex;align-items:center;gap:9px;flex-wrap:wrap}.mark{display:grid;place-items:center;background:#446ce3;width:26px;height:26px;border-radius:8px;color:white;font-weight:800;font-size:15px}
    .brand{font-weight:700;letter-spacing:.05em;font-size:11px;color:#a9bfff}.badge{margin-left:auto;font-weight:700;font-size:13px}
    .status{margin:9px 0 0;color:#a2adbf;overflow-wrap:anywhere;font-size:13px}button{background:#2c416f;color:#ebf2ff;border:1px solid #47619a;border-radius:8px;padding:7px 11px;font:600 12px "Segoe UI",sans-serif;cursor:pointer}
    button:hover{background:#3e5686}button:focus-visible,summary:focus-visible,a:focus-visible{outline:2px solid #83a9ff;outline-offset:2px}
    .counts{display:flex;flex-wrap:wrap;gap:7px;margin:12px 0 8px}.metric{background:#242c3b;border-radius:8px;padding:6px 9px;font-size:12px;font-weight:650}details{margin-top:8px}summary{cursor:pointer;color:#a9bfff;font-size:13px}
    .claim{border-top:1px solid #35415a;margin-top:9px;padding-top:9px;overflow-wrap:anywhere}.claim p{margin:5px 0 4px;font-size:13px}a{display:block;color:#a9bfff;font-size:12px;overflow-wrap:anywhere;text-decoration:underline} .claim strong{font-size:12px}
    .actions{margin-top:10px}.hint{font-size:11px;color:#8897b0;margin:8px 0 0}
  `;

  function text(element) {
    return (element?.innerText || element?.textContent || "").trim();
  }

  function readParts(node, selector) {
    const children = Array.from(node.querySelectorAll(selector)).filter(el =>
      !el.parentElement?.closest(selector));
    return children.length ? children.map(text).filter(Boolean).join("\n\n") : text(node);
  }

  function roleTurns(selector, identify, content) {
    const turns = [];
    for (const node of document.querySelectorAll(selector)) {
      if (!node.isConnected || !node.getClientRects().length || node.closest("[data-halluguard]")) continue;
      const role = identify(node);
      if (!role || (node.parentElement && node.parentElement.closest(selector) && turns.some(t => t.node.contains(node)))) continue;
      const value = content(node, role);
      if (value || role === "assistant") turns.push({node, role, value});
    }
    return turns;
  }

  function getTurns() {
    if (source === "ChatGPT") {
      return roleTurns(`[data-message-author-role='user'],[data-message-author-role='assistant'],${chatgptUser},${chatgptAssistant}`,
        node => node.getAttribute("data-message-author-role") || (node.matches(chatgptUser) ? "user" : "assistant"),
        (node, role) => role === "assistant"
          ? readParts(node, '[data-markdown-text-style="assistant-message"], [data-dil-response], .markdown')
          : readParts(node, node.querySelector(".whitespace-pre-wrap") ? ".whitespace-pre-wrap" : "[data-user-message-bubble]"));
    }
    if (source === "Claude") {
      return roleTurns('[data-testid="user-message"], [data-testid="assistant-message"], .font-claude-response',
        node => node.matches('[data-testid="user-message"]') ? "user" : "assistant",
        (node, role) => role === "assistant" ? readParts(node, ".font-claude-response") : text(node));
    }
    if (source === "Gemini") {
      return roleTurns("user-query, model-response",
        node => node.localName === "user-query" ? "user" : "assistant",
        (node, role) => readParts(node, role === "user" ? ".query-text" : "message-content"));
    }
    // DeepSeek uses both semantic message roles and a markdown renderer.
    return roleTurns('[data-message-author-role="user"], [data-message-author-role="assistant"], [data-testid="user-message"], [data-testid="assistant-message"], .fbb737a4, .ds-markdown',
      node => node.matches('[data-message-author-role="user"], [data-testid="user-message"], .fbb737a4') ? "user" : "assistant",
      (node, role) => role === "assistant" ? readParts(node, ".ds-markdown") : text(node));
  }

  function getPairs() {
    let question = null;
    let questionIndex = -1;
    let responseIndex = 0;
    const pairs = [];
    for (const turn of getTurns()) {
      if (turn.role === "user") {
        question = turn.value;
        questionIndex++;
        responseIndex = 0;
      } else if (question && turn.value) {
        const index = questionIndex + ":" + responseIndex++;
        const messageId = turn.node.getAttribute("data-message-id")
          || turn.node.getAttribute("data-chatgpt-search-unit-key") || turn.node.id || index;
        const incomplete = source === "ChatGPT" && turn.node.matches(chatgptAssistant)
          && !turn.node.hasAttribute("data-final-response");
        pairs.push({question, answer: turn.value, target: turn.node, index: messageId, incomplete});
      }
    }
    return pairs;
  }

  function streaming(includeIncomplete = true) {
    const stop = document.querySelector([
      '[data-testid="stop-button"]', '[data-testid="stop-response-button"]',
      '[data-is-streaming="true"]', '[data-streaming="true"]',
      'button[aria-label*="Stop generating" i]', 'button[aria-label*="Stop response" i]',
      'button[aria-label*="Stop streaming" i]', 'button[aria-label*="Yanıtı durdur" i]',
      'button[aria-label*="Oluşturmayı durdur" i]', 'button[title*="Stop generating" i]',
      'button[title*="Stop response" i]', 'button[aria-label="Stop" i]',
      'button[aria-label="Durdur" i]', 'button.stop-button', 'model-response[is-streaming="true"]'
    ].join(","));
    if (stop && (stop.getClientRects().length || stop.matches("[data-is-streaming],[data-streaming]"))) return true;
    if (includeIncomplete && source === "ChatGPT") {
      const current = Array.from(document.querySelectorAll(chatgptAssistant)).filter(node => node.getClientRects().length).at(-1);
      return Boolean(current && !current.hasAttribute("data-final-response"));
    }
    return false;
  }

  function normalizePrompt(value) {
    return value.replace(/\s+/g, " ").trim();
  }

  function rememberChatgptPrompt(target) {
    const composer = target.closest(chatgptComposer) || target.closest("form")?.querySelector(chatgptComposer)
      || document.querySelector(chatgptComposer);
    const value = normalizePrompt(composer?.value || text(composer));
    if (value) pendingPrompt = {value, time: Date.now()};
  }

  if (source === "ChatGPT") {
    // The first response may finish during the navigation from the new-chat
    // page. Remember the submitted prompt so it is not mistaken for history.
    const sendButton = '[data-testid="send-button"], button[aria-label="Send" i], button[aria-label="Send message" i], button[aria-label="Gönder" i]';
    document.addEventListener("pointerdown", event => {
      if (event.target instanceof Element && event.target.closest(sendButton)) rememberChatgptPrompt(event.target);
    }, true);
    document.addEventListener("keydown", event => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.target instanceof Element
        && event.target.closest(chatgptComposer)) rememberChatgptPrompt(event.target);
    }, true);
  }

  function element(tag, value, cls) {
    const item = document.createElement(tag);
    if (value !== undefined) item.textContent = value;
    if (cls) item.className = cls;
    return item;
  }

  function attach(state) {
    if (!state.host) {
      state.host = document.createElement("div");
      state.host.dataset.halluguard = "true";
      state.shadow = state.host.attachShadow({mode: "closed"});
      state.shadow.append(element("style", css));
      state.card = element("div", undefined, "card");
      state.card.setAttribute("aria-live", "polite");
      state.shadow.append(state.card);
    }
    if (state.target.nextElementSibling !== state.host) {
      state.target.insertAdjacentElement("afterend", state.host);
    }
  }

  function addButton(card, title, action) {
    const actions = element("div", undefined, "actions");
    const button = element("button", title);
    button.type = "button";
    button.addEventListener("click", action);
    actions.append(button);
    card.append(actions);
  }

  function render(state) {
    const view = JSON.stringify([state.busy, state.error, state.job, configuration.paired, state.eligible]);
    if (view === state.view) return;
    state.view = view;
    const card = state.card;
    card.replaceChildren();
    const top = element("div", undefined, "top");
    top.append(element("span", "H", "mark"), element("span", "HALLUGUARD · YANIT DENETİMİ", "brand"));
    card.append(top);
    const job = state.job;
    if (job?.status === "done" && job.result) {
      const report = job.result;
      const [name, color] = labels[report.verdict] || labels.unknown;
      const badge = element("span", name, "badge");
      badge.style.color = color;
      top.append(badge);
      const counts = element("div", undefined, "counts");
      for (const [key, title] of [["support", "Destek"], ["contradiction", "Çelişki"], ["unknown", "Belirsiz"]]) {
        const chip = element("span", (report.counts[key] || 0) + " " + title, "metric");
        chip.style.color = labels[key][1];
        counts.append(chip);
      }
      card.append(counts);
      if (report.uncovered || report.error_count) {
        card.append(element("p", [report.uncovered ? "Yanıtın bir bölümü kapsanmadı." : "",
          report.error_count ? report.error_count + " araştırma hatası raporlandı." : ""].filter(Boolean).join(" "), "status"));
      }
      if (report.claims.length) {
        const details = element("details");
        details.append(element("summary", "İddiaları ve kaynakları göster"));
        for (const claim of report.claims) {
          const section = element("div", undefined, "claim");
          const [title, tone] = labels[claim.label] || labels.unknown;
          const decision = element("strong", title);
          decision.style.color = tone;
          section.append(decision, element("p", claim.text));
          for (const info of claim.sources) {
            if (!/^https?:\/\//i.test(info.url)) continue;
            const link = element("a", info.title);
            link.href = info.url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            section.append(link);
          }
          details.append(section);
        }
        card.append(details);
      }
      card.append(element("p", "Tam rapor masaüstü uygulamasının geçmişine kaydedildi.", "hint"));
    } else if (state.error || job?.status === "failed") {
      const badge = element("span", "Bağlantı / işlem hatası", "badge");
      badge.style.color = "#ff8b97";
      top.append(badge);
      card.append(element("p", state.error || job.error || "Denetim tamamlanamadı.", "status"));
      addButton(card, "Yeniden dene", () => submit(state, true));
    } else if (job || state.busy) {
      const badge = element("span", job?.status === "queued" ? "Sırada" : "İşleniyor", "badge");
      badge.style.color = "#83a9ff";
      top.append(badge);
      card.append(element("p", job?.stage || "Masaüstü uygulamasına gönderiliyor…", "status"));
    } else {
      card.append(element("p", configuration.paired ? "Bu yanıtı web kanıtıyla kontrol et." :
        "Uzantı simgesinden masaüstü uygulamasıyla eşleştir.", "status"));
      addButton(card, "Yanıtı denetle", () => submit(state, false));
    }
  }

  async function request(message) {
    const reply = await chrome.runtime.sendMessage(message);
    if (!reply?.ok) throw new Error(reply?.error || "Uzantı bağlantısı kesildi. Sayfayı yenile.");
    return reply.data;
  }

  async function hash(state) {
    const content = JSON.stringify([source, route, state.index, state.question, state.answer]);
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(content));
    return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
  }

  async function submit(state, retry) {
    if (state.busy) return;
    if (!configuration.paired) {
      state.error = "Önce HalluGuard uzantısı simgesine tıkla ve eşleştirme anahtarını gir.";
      render(state);
      return;
    }
    if (state.incomplete || streaming() && state.latest) {
      state.error = "Modelin yanıtı tamamlandığında yeniden dene.";
      render(state);
      return;
    }
    const version = state.version;
    state.busy = true;
    state.error = null;
    state.attempted = true;
    render(state);
    try {
      const key = await hash(state);
      const job = await request({type: "submit", key, source, question: state.question, answer: state.answer, retry});
      if (state.version === version) state.job = job;
    } catch (error) {
      if (state.version === version) state.error = error.message;
    } finally {
      if (state.version === version) {
        state.busy = false;
        state.pollAt = 0;
        render(state);
      }
    }
  }

  async function lookup(state) {
    const version = state.version;
    state.looked = true;
    state.busy = true;
    try {
      const job = await request({type: "lookup", key: await hash(state)});
      if (state.version === version && job) state.job = job;
    } catch (error) {
      if (state.version === version) state.error = error.message;
    } finally {
      if (state.version === version) {
        state.busy = false;
        render(state);
      }
    }
  }

  async function poll(state) {
    if (state.busy || state.error || !state.job || ["done", "failed"].includes(state.job.status)) return;
    const version = state.version;
    state.busy = true;
    try {
      const job = await request({type: "get", id: state.job.id});
      if (state.version === version) state.job = job;
    } catch (error) {
      if (state.version === version) state.error = error.message;
    } finally {
      if (state.version === version) {
        state.busy = false;
        render(state);
      }
    }
  }

  async function scan() {
    if (scanning) return;
    scanning = true;
    try {
      const now = Date.now();
      if (now - configAt > 2000) {
        const previous = configuration.paired;
        try { configuration = await request({type: "config"}); } catch { return; }
        configAt = now;
        if (!previous && configuration.paired) {
          for (const state of states.values()) {
            state.error = null;
            state.looked = false;
            state.attempted = false;
          }
        }
      }
      if (route !== location.pathname) {
        for (const state of states.values()) state.host?.remove();
        states.clear();
        route = location.pathname;
        initialized = false;
        routeChangedAt = now;
      }
      const pairs = getPairs();
      const active = streaming();
      const activelyGenerating = source === "ChatGPT" ? streaming(false) : active;
      if (!pairs.length) {
        // ChatGPT can render history slowly on reload. Its empty chat is not
        // evidence of a newly submitted prompt, even after a long wait.
        if (source !== "ChatGPT") initialized = initialized || now - routeChangedAt > 2500;
        return;
      }
      for (const pair of pairs) {
        const last = pair === pairs.at(-1);
        let state = states.get(pair.index);
        const matchingPrompt = last && pendingPrompt && now - pendingPrompt.time < 60000
          && normalizePrompt(pair.question) === pendingPrompt.value;
        const justSubmitted = !state && matchingPrompt;
        const matchedPrompt = justSubmitted ? pendingPrompt : state?.matchedPrompt;
        if (matchingPrompt && !pair.incomplete && matchedPrompt === pendingPrompt) pendingPrompt = null;
        const generationRequested = activelyGenerating && (source !== "ChatGPT"
          || (pair.target.matches(chatgptAssistant) ? pair.incomplete : !state));
        const newlyRequested = configuration.paired && last
          && (generationRequested || Boolean(justSubmitted) || (source !== "ChatGPT" && initialized));
        if (!state) {
          state = {...pair, version: 1, changedAt: now, eligible: newlyRequested,
            matchedPrompt, job: null, busy: false, looked: false, attempted: false, error: null, pollAt: 0};
          states.set(pair.index, state);
        } else {
          state.target = pair.target;
          state.incomplete = pair.incomplete;
          if (state.answer !== pair.answer || state.question !== pair.question) {
            state.answer = pair.answer;
            state.question = pair.question;
            state.version++;
            state.changedAt = now;
            state.eligible = configuration.paired && (state.eligible || newlyRequested
              || (source !== "ChatGPT" && last));
            state.job = null;
            state.error = null;
            state.busy = state.looked = state.attempted = false;
          }
        }
        state.latest = last;
        if (newlyRequested) state.eligible = true;
        attach(state);
        render(state);
        const stable = now - state.changedAt > 3200 && !state.incomplete && (!last || !active);
        if (configuration.paired && stable && !state.looked && !state.busy && !state.job && !state.attempted) {
          lookup(state);
        } else if (configuration.paired && configuration.automatic && stable && state.looked &&
          state.eligible && !state.job && !state.attempted && !state.error && !state.busy) {
          submit(state, false);
        }
        if (now > state.pollAt) {
          state.pollAt = now + 2000;
          poll(state);
        }
      }
      initialized = true;
    } finally {
      scanning = false;
    }
  }

  scan();
  setInterval(scan, 800);
})();

