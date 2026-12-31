const token = document.querySelector("#token");
const automatic = document.querySelector("#automatic");
const status = document.querySelector("#status");
const save = document.querySelector("#save");

async function request(message) {
  const reply = await chrome.runtime.sendMessage(message);
  if (!reply?.ok) throw new Error(reply?.error || "Bağlantı hatası.");
  return reply.data;
}

function show(message, type) {
  status.className = "status " + type;
  status.querySelector("span").textContent = message;
}

async function check() {
  try {
    await request({type: "health"});
    show("Masaüstü uygulaması bağlı", "online");
  } catch (error) {
    show(error.message, "error");
  }
}

(async () => {
  const settings = await chrome.storage.local.get({token: "", automatic: true});
  token.value = settings.token;
  automatic.checked = settings.automatic;
  await check();
})();

save.addEventListener("click", async () => {
  save.disabled = true;
  try {
    await request({type: "settings", token: token.value, automatic: automatic.checked});
    await check();
  } catch (error) {
    show(error.message, "error");
  } finally {
    save.disabled = false;
  }
});
