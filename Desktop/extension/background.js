const API = "http://127.0.0.1:8765";
const sites = new Set(["chatgpt.com", "chat.openai.com", "claude.ai", "gemini.google.com", "chat.deepseek.com"]);

chrome.storage.local.setAccessLevel?.({accessLevel: "TRUSTED_CONTEXTS"}).catch(() => {});

async function config() {
  return await chrome.storage.local.get({token: "", automatic: true});
}

async function api(path, options = {}) {
  const {token} = await config();
  if (!token) throw new Error("Önce uzantı simgesinden HalluGuard ile eşleştir.");
  let response;
  try {
    response = await fetch(API + path, {
      ...options, cache: "no-store",
      headers: {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
      signal: AbortSignal.timeout(10000)
    });
  } catch {
    throw new Error("HalluGuard uygulamasına ulaşılamadı. EXE'yi açık tut.");
  }
  const body = await response.json();
  if (!response.ok) {
    const error = new Error(body.error || "Yerel bağlantı hatası.");
    error.status = response.status;
    throw error;
  }
  return body;
}

async function handle(message, sender) {
  const popup = !sender.tab && sender.url?.startsWith(chrome.runtime.getURL(""));
  const content = sender.tab && sites.has(new URL(sender.url).hostname);
  if (!popup && !content) throw new Error("Yetkisiz istek.");
  switch (message.type) {
    case "config": {
      const {token, automatic} = await config();
      return {paired: Boolean(token), automatic};
    }
    case "settings":
      if (!popup) throw new Error("Yetkisiz ayar isteği.");
      await chrome.storage.local.set({token: String(message.token || "").trim(), automatic: Boolean(message.automatic)});
      return {ok: true};
    case "health":
      return await api("/health");
    case "lookup": {
      if (!content || !/^[a-f0-9]{64}$/.test(message.key)) throw new Error("Geçersiz kayıt.");
      const storageKey = "job:" + message.key;
      const record = (await chrome.storage.local.get(storageKey))[storageKey];
      if (!record) return null;
      try {
        return await api("/jobs/" + record);
      } catch (error) {
        if (error.status !== 404) throw error;
        await chrome.storage.local.remove(storageKey);
        return null;
      }
    }
    case "submit": {
      if (!content || !/^[a-f0-9]{64}$/.test(message.key)) throw new Error("Geçersiz denetim isteği.");
      const body = await api("/jobs", {method: "POST", body: JSON.stringify({
        source: message.source, question: message.question, answer: message.answer,
        client_key: message.key, retry: message.retry
      })});
      await chrome.storage.local.set({["job:" + message.key]: body.id});
      return body;
    }
    case "get":
      if (!content || !/^[a-f0-9]{32}$/.test(message.id)) throw new Error("Geçersiz kayıt.");
      return await api("/jobs/" + message.id);
    default:
      throw new Error("Bilinmeyen istek.");
  }
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  handle(message, sender).then(data => reply({ok: true, data}), error => reply({ok: false, error: error.message}));
  return true;
});

