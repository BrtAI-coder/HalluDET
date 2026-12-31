"""Exercise the actual MV3 extension against the desktop app's test data."""
import argparse
import json
from pathlib import Path
import sqlite3
import time
from urllib.request import Request, urlopen

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parents[1]

def wait_for_app(data):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            with sqlite3.connect(data / "history.sqlite3") as db:
                token = db.execute("SELECT value FROM settings WHERE key='token'").fetchone()[0]
            with urlopen(Request("http://127.0.0.1:8765/health", headers={"Authorization": "Bearer " + token}), timeout=2):
                return token
        except (OSError, sqlite3.Error, TypeError):
            time.sleep(1)
    raise RuntimeError("Desktop bridge did not start.")

def main(data, layout="legacy"):
    token = wait_for_app(data)
    print("Desktop bridge online", flush=True)
    with sync_playwright() as p:
        extension = str(HERE / "extension")
        context = p.chromium.launch_persistent_context(
            str(HERE / ".build" / ("test-browser-" + data.name)), channel="chromium", headless=True,
            args=[f"--disable-extensions-except={extension}", f"--load-extension={extension}"])
        try:
            worker = context.service_workers[0] if context.service_workers else context.wait_for_event("serviceworker", timeout=20000)
            worker.evaluate("(token) => chrome.storage.local.set({token, automatic:true})", token)
            page = context.new_page()
            modern = layout != "legacy"
            existing_history = layout == "modern-history"
            start = "https://chatgpt.com/" if modern and not existing_history else "https://chatgpt.com/c/halluguard-smoke"
            markup = ("<textarea id='prompt-textarea'></textarea><button data-testid='send-button'>Gönder</button>"
                      if modern and not existing_history else "")
            page.route("https://chatgpt.com/**", lambda route: route.fulfill(
                content_type="text/html; charset=utf-8", body=f"<html lang='tr'><body><main>{markup}</main></body></html>"))
            page.goto(start)
            page.wait_for_timeout(3800 if existing_history else 1800)
            if modern:
                if not existing_history:
                    page.fill("#prompt-textarea", "Jüpiter Güneş çevresinde kaç yılda döner?")
                    page.click('[data-testid="send-button"]')
                page.evaluate("""(instant) => {
                    history.pushState({}, '', '/c/halluguard-smoke');
                    const main = document.querySelector('main');
                    main.innerHTML = '<div data-chatgpt-search-unit-key="abc:0:user" data-chatgpt-search-message-ids="u1"><div data-user-message-bubble><div class="whitespace-pre-wrap">Jüpiter Güneş çevresinde kaç yılda döner?</div></div></div>'
                      + '<div data-chatgpt-search-unit-key="abc:1:assistant" data-chatgpt-assistant-response data-chatgpt-search-message-ids="a1 a1"><div data-markdown-text-style="assistant-message"><div data-dil-response><p><span data-d-stream-run>Jüpiter Güneş çevresinde</span></p></div></div></div>';
                    if (instant) {
                        document.querySelector('[data-d-stream-run]').textContent = "Jüpiter Güneş çevresindeki turunu yaklaşık 12 Dünya yılında tamamlar.";
                        document.querySelector('[data-chatgpt-assistant-response]').setAttribute('data-final-response', '');
                    }
                }""", layout in ("modern-fast", "modern-history"))
            else:
                page.evaluate("""() => {
                const main = document.querySelector('main');
                main.innerHTML = '<div data-message-author-role="user"><div class="whitespace-pre-wrap">Jüpiter Güneş çevresinde kaç yılda döner?</div></div>'
                  + '<div data-message-author-role="assistant"><div class="markdown">Jüpiter Güneş çevresinde</div></div>'
                  + '<button data-testid="stop-button">Stop</button>';
                }""")
            page.wait_for_selector("[data-halluguard]")
            if existing_history:
                # A history page can be blank for several seconds before its
                # existing messages load. Its completed reply must not be sent.
                page.wait_for_timeout(6500)
                with sqlite3.connect(data / "history.sqlite3") as db:
                    assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0, "Reloaded history submitted automatically"
                print("Delayed history loaded without automatic submission", flush=True)
                return
            if layout != "modern-fast":
                page.wait_for_timeout(3800)
                with sqlite3.connect(data / "history.sqlite3") as db:
                    assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0, "Streaming reply submitted early"
            if layout == "modern":
                page.evaluate("""() => {
                    document.querySelector('[data-d-stream-run]').textContent = "Jüpiter Güneş çevresindeki turunu yaklaşık 12 Dünya yılında tamamlar.";
                    document.querySelector('[data-chatgpt-assistant-response]').setAttribute('data-final-response', '');
                }""")
            elif layout == "legacy":
                page.evaluate("""() => {
                document.querySelector(".markdown").textContent = "Jüpiter Güneş çevresindeki turunu yaklaşık 12 Dünya yılında tamamlar.";
                document.querySelector('[data-testid="stop-button"]').remove();
                }""")
            if layout != "modern-fast":
                print("Streaming protection confirmed", flush=True)
            job = None
            for _ in range(60):
                with sqlite3.connect(data / "history.sqlite3") as db:
                    db.row_factory = sqlite3.Row
                    row = db.execute("SELECT * FROM jobs").fetchone()
                    if row:
                        job = dict(row)
                        break
                page.wait_for_timeout(500)
            assert job, "Browser did not submit the completed response"
            assert job["source"] == "ChatGPT" and "12 Dünya" in job["answer"]
            print("Browser submitted", job["id"], flush=True)
            for _ in range(1200):
                with sqlite3.connect(data / "history.sqlite3") as db:
                    db.row_factory = sqlite3.Row
                    job = dict(db.execute("SELECT * FROM jobs WHERE id=?", (job["id"],)).fetchone())
                if job["status"] in ("done", "failed"):
                    break
                page.wait_for_timeout(500)
            assert job["status"] == "done", (job["status"], job["error"])
            report = json.loads(job["result"])
            print("Actual V2 verdict", report["answer_verdict"], report["claim_counts"], flush=True)
            page.wait_for_timeout(3500)
            client = context.new_cdp_session(page)
            ax = client.send("Accessibility.getFullAXTree")["nodes"]
            names = [node.get("name", {}).get("value", "") for node in ax]
            expected = {"support": "Destekleniyor", "contradiction": "Çelişki saptandı", "unknown": "Belirsiz"}[report["answer_verdict"]]
            assert any(expected in name for name in names), names
            assistant_selector = "[data-chatgpt-assistant-response]" if modern else "[data-message-author-role=assistant]"
            assert page.evaluate("selector => document.querySelector(selector).nextElementSibling.hasAttribute('data-halluguard')", assistant_selector)
            assert any("geçmişine kaydedildi" in name for name in names), names
            with sqlite3.connect(data / "history.sqlite3") as db:
                assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
            page.screenshot(path=str(HERE / ".build" / "browser-smoke.png"))
            print("Inline result, history and deduplication verified", flush=True)
        finally:
            context.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--layout", choices=("legacy", "modern", "modern-fast", "modern-history"), default="legacy")
    args = parser.parse_args()
    main(args.data, args.layout)


