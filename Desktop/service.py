"""Persistent local queue and authenticated Chromium bridge for HalluGuard."""
from contextlib import closing
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

PORT = 8765
SOURCES = {"ChatGPT", "Claude", "Gemini", "DeepSeek"}
CUSTOM_MODEL = "Özel model (Ollama)"
DEFAULT_NLI = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
MODELS = ("qwen3.5-0.8b", "qwen3-1.7b", "qwen3.5-2b", CUSTOM_MODEL)
NLI_MODELS = (
    DEFAULT_NLI,
    "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    "Xenova/ernie-m-large-mnli-xnli (INT8)",
    "qwen3.5:4b",
    "qwen3.5-0.8b",
    "qwen3-1.7b",
    "qwen3.5-2b",
    CUSTOM_MODEL,
)
MAX_TEXT = 100_000
HERE = Path(__file__).resolve().parent


def default_cache(data_dir):
    # The installed interpreter may be blocked from writing under Documents.
    # The inference worker can seed this writable cache from the project.
    return str(data_dir / "models")


def job_configuration(settings):
    return (settings["model"], settings["device"], settings["cache"],
            settings["nli_model"], settings["planner_ollama"], settings["nli_ollama"])


class Store:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db = self.data_dir / "history.sqlite3"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, request_key TEXT UNIQUE NOT NULL,
                    source TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL,
                    model TEXT NOT NULL, device TEXT NOT NULL, cache_dir TEXT NOT NULL,
                    status TEXT NOT NULL, stage TEXT NOT NULL, result TEXT, error TEXT,
                    created REAL NOT NULL, updated REAL NOT NULL
                );
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
            # Older databases contain no model selection for NLI. Every such job
            # used the original default, including unfinished jobs on restart.
            if "nli_model" not in columns:
                db.execute(f"ALTER TABLE jobs ADD COLUMN nli_model TEXT NOT NULL DEFAULT '{DEFAULT_NLI}'")
            if "planner_ollama" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN planner_ollama TEXT NOT NULL DEFAULT ''")
            if "nli_ollama" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN nli_ollama TEXT NOT NULL DEFAULT ''")
            for key, value in {"token": secrets.token_urlsafe(32), "model": MODELS[0],
                               "device": "auto", "cache": default_cache(self.data_dir),
                               "nli_model": DEFAULT_NLI, "planner_ollama": "", "nli_ollama": ""}.items():
                db.execute("INSERT OR IGNORE INTO settings VALUES (?, ?)", (key, value))
            db.commit()

    def connect(self):
        db = sqlite3.connect(self.db, timeout=10)
        db.row_factory = sqlite3.Row
        return closing(db)

    def settings(self):
        with self.connect() as db:
            return dict(db.execute("SELECT key, value FROM settings").fetchall())

    def set_settings(self, model, device, cache, nli_model=None, planner_ollama=None, nli_ollama=None):
        if model not in MODELS or device not in ("auto", "cpu", "cuda") or not isinstance(cache, str) or not cache.strip():
            raise ValueError("Geçersiz model, cihaz veya önbellek klasörü.")
        with self.connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = dict(db.execute("SELECT key, value FROM settings").fetchall())
            if nli_model is None:
                nli_model = previous["nli_model"]
            if nli_model not in NLI_MODELS:
                raise ValueError("Geçersiz NLI modeli.")
            if planner_ollama is None:
                planner_ollama = previous["planner_ollama"]
            if nli_ollama is None:
                nli_ollama = previous["nli_ollama"]
            if not isinstance(planner_ollama, str) or not isinstance(nli_ollama, str):
                raise ValueError("Ollama model kimliği metin olmalıdır.")
            planner_ollama, nli_ollama = planner_ollama.strip(), nli_ollama.strip()
            if model == CUSTOM_MODEL and not planner_ollama:
                raise ValueError("Özel iddia modelinin Ollama kimliğini girin.")
            if nli_model == CUSTOM_MODEL and not nli_ollama:
                raise ValueError("Özel NLI modelinin Ollama kimliğini girin.")
            db.executemany("UPDATE settings SET value=? WHERE key=?",
                           ((model, "model"), (device, "device"), (cache, "cache"),
                            (nli_model, "nli_model"), (planner_ollama, "planner_ollama"),
                            (nli_ollama, "nli_ollama")))

    def recover(self):
        with self.connect() as db, db:
            db.execute("UPDATE jobs SET status='queued', stage='Yeniden sırada', updated=? WHERE status='running'",
                       (time.time(),))

    def submit(self, source, question, answer, client_key, retry=False):
        if source not in SOURCES | {"Manuel"}:
            raise ValueError("Desteklenmeyen kaynak.")
        if not isinstance(question, str) or not question.strip() or len(question) > MAX_TEXT:
            raise ValueError("Geçerli bir soru gereklidir (en fazla 100.000 karakter).")
        if not isinstance(answer, str) or not answer.strip() or len(answer) > MAX_TEXT:
            raise ValueError("Geçerli bir cevap gereklidir (en fazla 100.000 karakter).")
        if not isinstance(client_key, str) or not 1 <= len(client_key) <= 300:
            raise ValueError("Geçersiz istek kimliği.")
        request_key = hashlib.sha256(json.dumps([source, client_key, question, answer],
                                                ensure_ascii=False).encode()).hexdigest()
        now = time.time()
        with self.connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            settings = dict(db.execute("SELECT key, value FROM settings").fetchall())
            configuration = job_configuration(settings)
            row = db.execute("SELECT id, status FROM jobs WHERE request_key=?", (request_key,)).fetchone()
            if row:
                if retry and row["status"] == "failed":
                    db.execute("""UPDATE jobs SET status='queued', stage='Sırada', model=?, device=?,
                               cache_dir=?, nli_model=?, planner_ollama=?, nli_ollama=?,
                               error=NULL, result=NULL, updated=? WHERE id=?""",
                               (*configuration, now, row["id"]))
                job_id = row["id"]
            else:
                job_id = uuid.uuid4().hex
                db.execute("""INSERT INTO jobs (id, request_key, source, question, answer, model, device,
                           cache_dir, nli_model, planner_ollama, nli_ollama, status, stage, result, error,
                           created, updated) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 'Sırada',
                           NULL, NULL, ?, ?)""", (job_id, request_key, source, question, answer,
                                                 *configuration, now, now))
        return self.get(job_id)

    def retry(self, job_id):
        with self.connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            settings = dict(db.execute("SELECT key, value FROM settings").fetchall())
            db.execute("""UPDATE jobs SET status='queued', stage='Sırada', model=?, device=?,
                       cache_dir=?, nli_model=?, planner_ollama=?, nli_ollama=?,
                       result=NULL, error=NULL, updated=? WHERE id=? AND status='failed'""",
                       (*job_configuration(settings), time.time(), job_id))

    def get(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["result"] = json.loads(data["result"]) if data["result"] else None
        return data

    def history(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("""SELECT id, source, question, status, stage, created,
                    updated, error, json_extract(result, '$.answer_verdict') AS verdict
                    FROM jobs ORDER BY created DESC""")]

    def next_job(self):
        with self.connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
            if not row:
                return None
            db.execute("UPDATE jobs SET status='running', stage='Motor hazırlanıyor', updated=? WHERE id=?",
                       (time.time(), row["id"]))
        return self.get(row["id"])

    def update(self, job_id, status, stage, result=None, error=None):
        with self.connect() as db, db:
            db.execute("UPDATE jobs SET status=?, stage=?, result=?, error=?, updated=? WHERE id=?",
                       (status, stage, json.dumps(result, ensure_ascii=False, allow_nan=False) if result else None,
                        error, time.time(), job_id))


def browser_result(job):
    payload = {key: job[key] for key in ("id", "status", "stage", "error")}
    report = job.get("result")
    if report:
        claims = report.get("claims", [])
        payload["result"] = {"verdict": report["answer_verdict"], "counts": report.get("claim_counts", {}),
                             "uncovered": report.get("uncovered_answer_text", False),
                             "error_count": len(report.get("errors", [])) + sum(len(c.get("errors", [])) for c in claims),
                             "claims": [
                                 {"text": c["text"], "label": c["label"],
                                  "sources": [{"url": e["url"], "title": e.get("title") or e["url"]}
                                              for e in c.get("evidence", [])[:2]]}
                                 for c in claims]}
    return payload


class Bridge(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, store, port=PORT):
        self.store = store
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    server_version = "HalluGuard/1.0"

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def trusted_origin(self):
        origin = self.headers.get("Origin")
        return origin if origin and origin.startswith("chrome-extension://") else None

    def respond(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        if self.trusted_origin():
            self.send_header("Access-Control-Allow-Origin", self.trusted_origin())
            self.send_header("Vary", "Origin")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def check(self, auth=True):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            self.respond(403, {"error": "Geçersiz yerel adres."})
            return False
        if self.headers.get("Origin") and not self.trusted_origin():
            self.respond(403, {"error": "Yalnızca tarayıcı uzantısı bağlanabilir."})
            return False
        if auth:
            expected = "Bearer " + self.server.store.settings()["token"]
            incoming = self.headers.get("Authorization", "")
            if not secrets.compare_digest(incoming.encode(), expected.encode()):
                self.respond(401, {"error": "Eşleştirme anahtarı geçersiz."})
                return False
        return True

    def do_OPTIONS(self):
        if not self.check(auth=False):
            return
        self.send_response(204)
        if self.trusted_origin():
            self.send_header("Access-Control-Allow-Origin", self.trusted_origin())
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self):
        if not self.check():
            return
        path = urlsplit(self.path).path
        if path == "/health":
            self.respond(200, {"name": "HalluGuard", "version": 1, "online": True})
        elif path.startswith("/jobs/"):
            job = self.server.store.get(path[6:])
            self.respond(200, browser_result(job)) if job else self.respond(404, {"error": "Kayıt bulunamadı."})
        else:
            self.respond(404, {"error": "Bilinmeyen adres."})

    def do_POST(self):
        if not self.check():
            return
        if self.path != "/jobs":
            self.respond(404, {"error": "Bilinmeyen adres."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1_300_000 or self.headers.get_content_type() != "application/json":
                raise ValueError("JSON gövdesi geçersiz veya çok büyük.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict) or body.get("source") not in SOURCES:
                raise ValueError("Geçersiz tarayıcı kaynağı.")
            job = self.server.store.submit(body["source"], body.get("question"), body.get("answer"),
                                           body.get("client_key"), retry=body.get("retry") is True)
        except (ValueError, TypeError, KeyError) as exc:
            self.respond(400, {"error": str(exc)})
            return
        self.respond(202, browser_result(job))


class Engine:
    """One persistent inference subprocess, isolated from the desktop UI."""
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.process = None
        self.log = None

    def start(self):
        python = Path(sys.executable).with_name("python.exe")
        source_python = HERE.parent / ".venv" / "Scripts" / "python.exe"
        if not (HERE / "web_verifier").exists() and source_python.exists():
            python = source_python
        if not python.exists():
            python = Path(sys.executable)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        self.log = open(self.data_dir / "engine.log", "w", encoding="utf-8")
        self.process = subprocess.Popen([str(python), "-u", str(HERE / "worker.py")],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                        text=True, encoding="utf-8", env=env, cwd=HERE,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def run(self, job, progress):
        if self.process is None or self.process.poll() is not None:
            self.stop()
            self.start()
        process = self.process
        try:
            process.stdin.write(json.dumps(job, ensure_ascii=False) + "\n")
            process.stdin.flush()
            while line := process.stdout.readline():
                message = json.loads(line)
                if message["type"] == "progress":
                    progress(message["stage"])
                elif message["type"] == "result":
                    return message["result"]
                elif message["type"] == "error":
                    raise RuntimeError(message["error"])
            raise RuntimeError("Doğrulama motoru beklenmedik şekilde kapandı. engine.log dosyasını inceleyin.")
        except (BrokenPipeError, json.JSONDecodeError):
            self.stop()
            raise RuntimeError("Doğrulama motoruyla bağlantı kesildi.") from None

    def stop(self):
        process, self.process = self.process, None
        if process:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for stream in (process.stdin, process.stdout):
                if stream:
                    stream.close()
        if self.log:
            self.log.close()
            self.log = None


class Dispatcher:
    def __init__(self, store, engine=None):
        self.store = store
        self.engine = engine or Engine(store.data_dir)
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def start(self):
        self.store.recover()
        self.thread.start()

    def loop(self):
        while not self.closed.is_set():
            job = self.store.next_job()
            if job is None:
                self.closed.wait(.5)
                continue
            try:
                result = self.engine.run(job, lambda stage: self.store.update(job["id"], "running", stage))
                if not self.closed.is_set():
                    self.store.update(job["id"], "done", "Tamamlandı", result=result)
            except Exception as exc:
                if not self.closed.is_set():
                    self.store.update(job["id"], "failed", "Hata", error=str(exc)[:3000])

    def close(self):
        self.closed.set()
        self.engine.stop()


