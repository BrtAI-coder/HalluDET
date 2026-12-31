import json
from pathlib import Path
import sqlite3
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from service import Bridge, CUSTOM_MODEL, DEFAULT_NLI, Dispatcher, NLI_MODELS, Store


class FakeEngine:
    def run(self, job, progress):
        progress("Test")
        return {"answer_verdict": "support", "claim_counts": {"support": 1},
                "claims": [{"text": job["answer"], "label": "support", "evidence": []}]}

    def stop(self):
        pass


def test_authenticated_bridge_queue_and_history(tmp_path):
    store = Store(tmp_path)
    bridge = Bridge(store, port=0)
    worker = threading.Thread(target=bridge.serve_forever, daemon=True)
    worker.start()
    dispatcher = Dispatcher(store, FakeEngine())
    dispatcher.start()
    token = store.settings()["token"]
    base = f"http://127.0.0.1:{bridge.server_port}"

    def request(path, body=None, auth=token, origin=None):
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + auth}
        if origin:
            headers["Origin"] = origin
        data = json.dumps(body).encode() if body else None
        with urlopen(Request(base + path, data=data, headers=headers), timeout=3) as response:
            return json.load(response)

    try:
        for auth, origin, expected in [("wrong", None, 401), (token, "https://example.com", 403)]:
            try:
                request("/health", auth=auth, origin=origin)
            except HTTPError as exc:
                assert exc.code == expected
            else:
                raise AssertionError("Unauthenticated request accepted")
        body = {"source": "ChatGPT", "question": "Soru?", "answer": "Yanıt.", "client_key": "message"}
        first = request("/jobs", body, origin="chrome-extension://fixture")
        second = request("/jobs", body)
        assert first["id"] == second["id"]
        for _ in range(40):
            result = request("/jobs/" + first["id"])
            if result["status"] == "done":
                break
            time.sleep(.1)
        assert result["result"]["verdict"] == "support"
        assert result["result"]["counts"] == {"support": 1}
        reloaded = Store(tmp_path)
        assert len(reloaded.history()) == 1
        assert reloaded.get(first["id"])["answer"] == "Yanıt."
    finally:
        dispatcher.close()
        bridge.shutdown()
        bridge.server_close()


def test_interrupted_jobs_and_retry(tmp_path):
    store = Store(tmp_path)
    job = store.submit("Manuel", "Soru", "Cevap", "id")
    assert store.next_job()["id"] == job["id"]
    reopened = Store(tmp_path)
    reopened.recover()
    assert reopened.next_job()["id"] == job["id"]
    reopened.update(job["id"], "failed", "Hata", error="Error")
    reopened.retry(job["id"])
    assert reopened.get(job["id"])["status"] == "queued"
    assert reopened.get(job["id"])["error"] is None


def test_old_history_migrates_without_changing_existing_results(tmp_path):
    with sqlite3.connect(tmp_path / "history.sqlite3") as db:
        db.executescript("""
            CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL,
                source TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL,
                model TEXT NOT NULL, device TEXT NOT NULL, cache_dir TEXT NOT NULL,
                status TEXT NOT NULL, stage TEXT NOT NULL, result TEXT, error TEXT,
                created REAL NOT NULL, updated REAL NOT NULL
            );
            INSERT INTO settings VALUES ('model', 'qwen3.5-2b');
            INSERT INTO settings VALUES ('token', 'previous-token');
        """)
        db.execute("""INSERT INTO jobs VALUES ('old', 'old-key', 'Manuel', 'Soru?', 'Yanıt.',
                   'qwen3-1.7b', 'cpu', 'old-cache', 'done', 'Tamamlandı', ?, NULL, 1, 2)""",
                   (json.dumps({"answer_verdict": "support"}),))
    store = Store(tmp_path)
    settings = store.settings()
    assert settings["token"] == "previous-token"
    assert settings["model"] == "qwen3.5-2b"
    assert settings["nli_model"] == DEFAULT_NLI
    assert settings["planner_ollama"] == settings["nli_ollama"] == ""
    old = store.get("old")
    assert old["model"] == "qwen3-1.7b"
    assert old["nli_model"] == DEFAULT_NLI
    assert old["planner_ollama"] == old["nli_ollama"] == ""
    assert old["result"] == {"answer_verdict": "support"}
    assert Store(tmp_path).get("old") == old


def test_custom_model_settings_and_job_configurations(tmp_path):
    store = Store(tmp_path)
    cache = store.settings()["cache"]
    with pytest.raises(ValueError, match="Ollama"):
        store.set_settings(CUSTOM_MODEL, "auto", cache)
    with pytest.raises(ValueError, match="Ollama"):
        store.set_settings("qwen3.5-2b", "auto", cache, nli_model=CUSTOM_MODEL)
    store.set_settings(CUSTOM_MODEL, "cpu", cache, nli_model=CUSTOM_MODEL,
                       planner_ollama=" local-planner:latest ", nli_ollama="local-nli:4b")
    first = store.submit("Manuel", "Soru", "Cevap", "first")
    assert first["model"] == first["nli_model"] == CUSTOM_MODEL
    assert first["planner_ollama"] == "local-planner:latest"
    assert first["nli_ollama"] == "local-nli:4b"
    store.set_settings("qwen3-1.7b", "auto", cache, nli_model=NLI_MODELS[1])
    store.set_settings("qwen3.5-2b", "cpu", cache)
    second = store.submit("Manuel", "Soru", "Cevap", "second")
    assert second["model"] == "qwen3.5-2b"
    assert second["nli_model"] == NLI_MODELS[1]
    assert second["planner_ollama"] == first["planner_ollama"]
    assert second["nli_ollama"] == first["nli_ollama"]
    assert store.get(first["id"]) == first
    assert store.submit("Manuel", "Soru", "Cevap", "first") == first
    store.update(first["id"], "failed", "Hata", error="Fail")
    retried = store.submit("Manuel", "Soru", "Cevap", "first", retry=True)
    assert retried["status"] == "queued"
    assert retried["model"] == second["model"]
    assert retried["nli_model"] == second["nli_model"]
    store.update(second["id"], "failed", "Hata", error="Fail")
    store.set_settings(CUSTOM_MODEL, "auto", cache, nli_model=CUSTOM_MODEL)
    store.retry(second["id"])
    retried = store.get(second["id"])
    assert retried["status"] == "queued"
    assert retried["model"] == retried["nli_model"] == CUSTOM_MODEL
    assert retried["planner_ollama"] == first["planner_ollama"]
    assert retried["nli_ollama"] == first["nli_ollama"]
