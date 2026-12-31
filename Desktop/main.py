"""HalluGuard desktop — conversation history and V2 evidence reports."""
import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import traceback
import uuid
import webbrowser
from tkinter import filedialog, messagebox

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import customtkinter as ctk
from service import Bridge, CUSTOM_MODEL, DEFAULT_NLI, Dispatcher, MODELS, NLI_MODELS, Store

BG = "#101218"
SIDE = "#151820"
PANEL = "#1b202b"
CARD = "#202632"
BORDER = "#303747"
TEXT = "#edf0f7"
MUTED = "#a2adbf"
DIM = "#768399"
ACCENT = "#83a9ff"
BLUE = "#446ce3"
GREEN = "#65d6ad"
RED = "#ff8b97"
AMBER = "#e7bc78"
VERDICTS = {"support": ("Destekleniyor", GREEN), "contradiction": ("Çelişki saptandı", RED),
            "unknown": ("Belirsiz", AMBER)}
STATES = {"queued": ("Sırada", DIM), "running": ("İnceleniyor", ACCENT), "failed": ("Hata", RED)}
FONT = "Segoe UI"

ctk.set_appearance_mode("dark")


def font(size=14, bold=False):
    return ctk.CTkFont(family=FONT, size=size, weight="bold" if bold else "normal")


def label(parent, text, size=14, color=TEXT, bold=False, **kwargs):
    return ctk.CTkLabel(parent, text=text, font=font(size, bold), text_color=color, **kwargs)


def button(parent, text, command, primary=False, **kwargs):
    return ctk.CTkButton(parent, text=text, command=command, height=kwargs.pop("height", 38), corner_radius=10,
                         font=font(13, True), fg_color=BLUE if primary else CARD,
                         hover_color="#567ced" if primary else "#333e51", text_color=TEXT, **kwargs)


def date_string(value):
    return datetime.datetime.fromtimestamp(value).strftime("%d.%m.%Y · %H:%M")


def safe_url(url):
    return isinstance(url, str) and url.startswith(("https://", "http://"))


class App(ctk.CTk):
    def __init__(self, store, bridge, dispatcher):
        super().__init__(fg_color=BG)
        self.store, self.bridge, self.dispatcher = store, bridge, dispatcher
        self.title("HalluGuard — Yanıt doğrulama")
        self.geometry("1190x800")
        self.minsize(900, 650)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.selection = None
        self.follow_latest = True
        self.history_signature = None
        self.detail_signature = None
        self.wrap_labels = []
        self.rows = []
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.build_sidebar()
        self.build_workspace()
        self.refresh()

    def build_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=288, corner_radius=0, fg_color=SIDE)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.sidebar.grid_columnconfigure(0, weight=1)
        self.sidebar.grid_rowconfigure(5, weight=1)

        brand = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="ew", padx=19, pady=(25, 22))
        mark = ctk.CTkFrame(brand, width=42, height=42, corner_radius=13, fg_color=BLUE)
        mark.pack(side="left", padx=(0, 12))
        mark.pack_propagate(False)
        label(mark, "H", 24, "#ffffff", True).pack(expand=True)
        titles = ctk.CTkFrame(brand, fg_color="transparent")
        titles.pack(side="left")
        label(titles, "HalluGuard", 23, bold=True, anchor="w").pack(anchor="w")
        label(titles, "Yerel yanıt denetimi", 12, MUTED).pack(anchor="w")

        button(self.sidebar, "+   Yeni denetim", self.manual_dialog, primary=True).grid(
            row=1, column=0, sticky="ew", padx=17, pady=(0, 10))
        button(self.sidebar, "↻   En son kayıt", self.latest).grid(row=2, column=0, sticky="ew", padx=17)
        self.search = ctk.CTkEntry(self.sidebar, placeholder_text="Geçmişte ara…", height=38,
                                   fg_color=BG, border_color=BORDER, corner_radius=10, font=font(13))
        self.search.grid(row=3, column=0, sticky="ew", padx=17, pady=(22, 12))
        self.search.bind("<KeyRelease>", lambda _: self.render_history())
        section = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        section.grid(row=4, column=0, sticky="ew", padx=20, pady=(0, 8))
        label(section, "GEÇMİŞ", 12, MUTED, True).pack(side="left")
        self.history_count = label(section, "0", 12, DIM)
        self.history_count.pack(side="right")

        self.history_list = ctk.CTkScrollableFrame(self.sidebar, fg_color="transparent",
                                                   corner_radius=0, scrollbar_button_color=BORDER)
        self.history_list.grid(row=5, column=0, sticky="nsew", padx=9)
        self.history_list.grid_columnconfigure(0, weight=1)
        bottom = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        bottom.grid(row=6, column=0, sticky="ew", padx=17, pady=17)
        button(bottom, "Tarayıcı uzantısı", self.pair_dialog).pack(fill="x", pady=(0, 7))
        button(bottom, "Ayarlar", self.settings_dialog).pack(fill="x")

    def build_workspace(self):
        workspace = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        workspace.grid(row=0, column=1, sticky="nsew")
        workspace.grid_columnconfigure(0, weight=1)
        workspace.grid_rowconfigure(1, weight=1)
        header = ctk.CTkFrame(workspace, fg_color=BG, corner_radius=0)
        header.grid(row=0, column=0, sticky="ew", padx=32, pady=(25, 14))
        header.grid_columnconfigure(0, weight=1)
        self.header_title = label(header, "Denetim merkezi", 26, bold=True, anchor="w")
        self.header_title.grid(row=0, column=0, sticky="w")
        self.connection = label(header, "●  Yerel bağlantı açık", 13, GREEN, True, anchor="e")
        self.connection.grid(row=0, column=1, sticky="e")
        self.subhead = label(header, "Tarayıcıdan gelen soru ve yanıtları burada incele.", 13, MUTED, anchor="w")
        self.subhead.grid(row=1, column=0, sticky="w", pady=(5, 0))
        self.queue_label = label(header, "", 12, DIM)
        self.queue_label.grid(row=1, column=1, sticky="e")

        self.content = ctk.CTkScrollableFrame(workspace, fg_color=BG, corner_radius=0,
                                              scrollbar_button_color=BORDER)
        self.content.grid(row=1, column=0, sticky="nsew", padx=(20, 17), pady=(0, 8))
        self.content.grid_columnconfigure(0, weight=1)
        self.content.bind("<Configure>", self.resize_wrap)
        footer = ctk.CTkFrame(workspace, fg_color=SIDE, corner_radius=0, height=36)
        footer.grid(row=2, column=0, sticky="ew")
        label(footer, "V2   •   Qwen  /  Web kanıtı  /  NLI", 12, DIM).pack(side="left", padx=26, pady=8)
        label(footer, "127.0.0.1:8765", 12, DIM).pack(side="right", padx=25)

    def resize_wrap(self, _=None):
        width = max(310, self.content.winfo_width() - 105)
        for widget, inset in self.wrap_labels:
            if widget.winfo_exists():
                widget.configure(wraplength=max(220, width - inset))

    def prose(self, parent, text, *, color=TEXT, size=15, bold=False, inset=0, padx=17, pady=(0, 12)):
        widget = label(parent, str(text), size, color, bold, justify="left", anchor="w",
                       wraplength=max(280, self.content.winfo_width() - 105 - inset))
        widget.pack(fill="x", padx=padx, pady=pady)
        self.wrap_labels.append((widget, inset))
        return widget

    def refresh(self):
        self.rows = self.store.history()
        latest = self.rows[0]["id"] if self.rows else None
        if self.follow_latest or (self.selection is None and latest):
            self.selection = latest
        pending = sum(row["status"] in ("queued", "running") for row in self.rows)
        self.queue_label.configure(text=f"{pending} iş sırada veya işlemde" if pending else "İş kuyruğu hazır")
        signature = (self.selection, tuple((row["id"], row["updated"]) for row in self.rows))
        if signature != self.history_signature:
            self.history_signature = signature
            self.render_history()
        job = self.store.get(self.selection) if self.selection else None
        detail = (job["id"], job["updated"]) if job else ("empty",)
        if detail != self.detail_signature:
            reset = not self.detail_signature or detail[0] != self.detail_signature[0]
            self.detail_signature = detail
            self.render_detail(job, reset)
        self.after(800, self.refresh)

    def latest(self):
        self.follow_latest = True
        self.history_signature = None
        self.refresh_now()

    def refresh_now(self):
        self.rows = self.store.history()
        if self.follow_latest:
            self.selection = self.rows[0]["id"] if self.rows else None
        self.render_history()
        job = self.store.get(self.selection) if self.selection else None
        self.detail_signature = (job["id"], job["updated"]) if job else ("empty",)
        self.render_detail(job, True)

    def choose(self, job_id):
        self.follow_latest = False
        self.selection = job_id
        self.refresh_now()

    def render_history(self):
        for child in self.history_list.winfo_children():
            child.destroy()
        query = self.search.get().casefold()
        visible = [row for row in self.rows if query in (row["question"] + " " + row["source"]).casefold()]
        self.history_count.configure(text=str(len(visible)))
        if not visible:
            label(self.history_list, "Henüz kayıt yok." if not self.rows else "Eşleşme bulunamadı.",
                  13, DIM, anchor="w").pack(fill="x", padx=9, pady=15)
        for row in visible:
            selected = self.selection == row["id"]
            card = ctk.CTkFrame(self.history_list, fg_color=CARD if selected else SIDE,
                                 corner_radius=10, border_width=1 if selected else 0, border_color=BLUE)
            card.pack(fill="x", pady=3, padx=3)
            title = " ".join(row["question"].split())
            if len(title) > 44:
                title = title[:41] + "…"
            status, color = VERDICTS.get(row["verdict"], STATES.get(row["status"], ("Tamamlandı", MUTED)))
            top = label(card, title, 13, TEXT, True, anchor="w", wraplength=210, justify="left")
            top.pack(fill="x", padx=11, pady=(9, 2))
            sub = label(card, row["source"] + " · " + status, 11, color, anchor="w")
            sub.pack(fill="x", padx=11, pady=(0, 8))
            for widget in (card, top, sub):
                widget.bind("<Button-1>", lambda _, ident=row["id"]: self.choose(ident))
                widget.configure(cursor="hand2")

    def panel(self, color=PANEL):
        frame = ctk.CTkFrame(self.content, fg_color=color, corner_radius=14, border_width=1, border_color=BORDER)
        frame.pack(fill="x", padx=10, pady=(0, 13))
        return frame

    def render_detail(self, job, reset=True):
        for child in self.content.winfo_children():
            child.destroy()
        self.wrap_labels.clear()
        if reset:
            self.content._parent_canvas.yview_moveto(0)
        if not job:
            self.header_title.configure(text="Denetim merkezi")
            self.subhead.configure(text="Tarayıcıdan gelen soru ve yanıtları burada incele.")
            empty = self.panel()
            label(empty, "◎", 54, ACCENT).pack(pady=(40, 0))
            label(empty, "İlk yanıtını denetle", 25, TEXT, True).pack(pady=(7, 9))
            label(empty, "Tarayıcı uzantısını eşleştir veya bir soru-cevap çifti ekle.",
                  15, MUTED, wraplength=440, justify="center").pack(pady=(0, 21))
            button(empty, "Uzantıyı bağla", self.pair_dialog, primary=True, width=180).pack(pady=(0, 9))
            button(empty, "Manuel denetim", self.manual_dialog, width=180).pack(pady=(0, 40))
            return
        self.header_title.configure(text="Denetim ayrıntısı")
        self.subhead.configure(text=job["source"] + "  ·  " + date_string(job["created"]))
        question = self.panel("#24324a")
        self.prose(question, "SEN  /  SORU", size=12, color=ACCENT, bold=True, pady=(13, 5))
        self.prose(question, job["question"])
        answer = self.panel()
        self.prose(answer, job["source"].upper() + "  /  MODEL YANITI", size=12, color=MUTED, bold=True, pady=(13, 5))
        self.prose(answer, job["answer"])

        report = job["result"]
        card = self.panel()
        banner = ctk.CTkFrame(card, fg_color="transparent")
        banner.pack(fill="x", padx=17, pady=(13, 5))
        label(banner, "HALLUGUARD  /  DOĞRULAMA", 12, ACCENT, True).pack(side="left")
        if report:
            button(banner, "JSON dışa aktar", lambda: self.export(job), width=120, height=31).pack(side="right")
        status, color = VERDICTS.get(report["answer_verdict"], ("Belirsiz", AMBER)) if report else STATES[job["status"]]
        self.prose(card, status, color=color, size=26, bold=True, pady=(4, 8))
        if not report:
            self.prose(card, job["error"] or job["stage"], color=MUTED, size=14)
            if job["status"] in ("queued", "running"):
                bar = ctk.CTkProgressBar(card, mode="indeterminate", progress_color=ACCENT, fg_color=BORDER)
                bar.pack(fill="x", padx=17, pady=(1, 17))
                bar.start()
            elif job["status"] == "failed":
                button(card, "Yeniden dene", lambda: self.retry(job), width=120).pack(anchor="w", padx=17, pady=(0, 15))
            return
        counts = report.get("claim_counts", {})
        stats = ctk.CTkFrame(card, fg_color="transparent")
        stats.pack(fill="x", padx=17, pady=(4, 15))
        for n, (verdict, title) in enumerate((("support", "Destek"), ("contradiction", "Çelişki"), ("unknown", "Belirsiz"))):
            stats.grid_columnconfigure(n, weight=1, uniform="stats")
            tile = ctk.CTkFrame(stats, fg_color=CARD, corner_radius=10)
            tile.grid(row=0, column=n, sticky="ew", padx=(0, 7) if n < 2 else 0)
            label(tile, str(counts.get(verdict, 0)), 27, VERDICTS[verdict][1], True).pack(pady=(10, 0))
            label(tile, title, 12, MUTED).pack(pady=(0, 11))
        if report.get("uncovered_answer_text"):
            self.prose(card, "Yanıtın bir bölümü çıkarılan iddialarla kapsanmadı.", color=AMBER, size=13)
        elif not report.get("claims"):
            self.prose(card, "Doğrulanabilir olgusal iddia çıkarılamadı.", color=MUTED, size=13)
        models = report.get("models", {})
        planner_name = models.get("planner") or (
            job.get("planner_ollama") if job["model"] == CUSTOM_MODEL else job["model"])
        nli_choice = job.get("nli_model", DEFAULT_NLI)
        nli_name = models.get("nli") or (
            job.get("nli_ollama") if nli_choice == CUSTOM_MODEL else nli_choice)
        llm_judge = report.get("probability_kind") == "llm_label_projection"
        self.prose(card, f"İddia ve sorgu modeli: {planner_name}", color=DIM, size=12, pady=(0, 5))
        self.prose(card, f"{'LLM hakemi' if llm_judge else 'NLI modeli'}: {nli_name}  ·  "
                   f"Arama: {report.get('search', 'duckduckgo')}", color=DIM, size=12)
        for error in report.get("errors", []):
            self.prose(card, f"{error.get('stage')}: {error.get('message')}", color=AMBER, size=13)
        for i, claim in enumerate(report.get("claims", []), 1):
            self.claim_card(i, claim, llm_judge)
        self.resize_wrap()

    def claim_card(self, number, claim, llm_judge=False):
        card = self.panel()
        title, color = VERDICTS.get(claim.get("label"), ("Belirsiz", AMBER))
        head = ctk.CTkFrame(card, fg_color="transparent")
        head.pack(fill="x", padx=17, pady=(13, 6))
        label(head, f"İDDİA {number:02}", 12, MUTED, True).pack(side="left")
        label(head, title, 13, color, True).pack(side="right")
        self.prose(card, claim["text"], bold=True)
        scores = claim.get("probabilities", {})
        if llm_judge:
            self.prose(card, "LLM hakem kararı  ·  " + title, color=MUTED, size=12)
        else:
            self.prose(card, "NLI skorları  ·  " + "   /   ".join(
                f"{name} %{scores.get(key, 0)*100:.1f}" for key, name in
                (("support", "Destek"), ("contradiction", "Çelişki"), ("unknown", "Belirsiz"))),
                color=MUTED, size=12)
        evidence = claim.get("evidence", [])
        details = ctk.CTkFrame(card, fg_color=BG, corner_radius=10)
        def toggle():
            if details.winfo_manager():
                details.pack_forget()
                control.configure(text=f"Kanıtlar ve araştırma  ({len(evidence)})  ▾")
            else:
                details.pack(fill="x", padx=17, pady=(0, 16))
                control.configure(text="Kanıtları gizle  ▴")
        control = button(card, f"Kanıtlar ve araştırma  ({len(evidence)})  ▾", toggle, height=34)
        control.pack(fill="x", padx=17, pady=(0, 13))
        self.prose(details, "Karar nedeni: " + str(claim.get("reason", "—")), color=DIM, size=12, pady=(12, 8), inset=32)
        for span in claim.get("source_spans", []):
            self.prose(details, "Yanıttaki alıntı: " + span["text"], color=MUTED, size=12, inset=32)
        for ev in evidence:
            title = ev.get("title") or ev.get("url", "Kaynak")
            link = self.prose(details, title, color=ACCENT, bold=True, size=13, inset=32, pady=(5, 3))
            url = ev.get("url")
            if safe_url(url):
                link.configure(cursor="hand2")
                link.bind("<Button-1>", lambda _, u=url: webbrowser.open(u))
                self.prose(details, url, color=DIM, size=11, inset=32)
            self.prose(details, ev.get("text", ""), size=13, inset=32)
            if ev.get("nli"):
                if llm_judge:
                    decision = max(ev["nli"], key=ev["nli"].get)
                    evidence_title = VERDICTS.get(decision, ("Belirsiz", AMBER))[0]
                    self.prose(details, "LLM hakem kararı: " + evidence_title, color=MUTED, size=11, inset=32)
                else:
                    self.prose(details, "NLI: " + " · ".join(f"{k} %{v*100:.1f}" for k, v in ev["nli"].items()),
                               color=MUTED, size=11, inset=32)
        for turn in claim.get("research", []):
            self.prose(details, f"Tur {turn['round']} · " + " | ".join(turn.get("queries", [])),
                       color=MUTED, size=12, inset=32)
        for error in claim.get("errors", []):
            self.prose(details, f"{error.get('stage')}: {error.get('message')}", color=AMBER, size=12, inset=32)

    def dialog(self, title, width=580, height=450):
        win = ctk.CTkToplevel(self, fg_color=SIDE)
        win.title(title)
        win.geometry(f"{width}x{height}")
        win.transient(self)
        win.grab_set()
        win.focus_set()
        return win

    def manual_dialog(self):
        win = self.dialog("Yeni denetim", 640, 560)
        label(win, "Soru-cevap denetimi", 24, bold=True).pack(anchor="w", padx=24, pady=(22, 13))
        label(win, "Soru", 13, MUTED, True).pack(anchor="w", padx=24)
        question = ctk.CTkTextbox(win, height=88, fg_color=BG, border_width=1, border_color=BORDER, font=font(14))
        question.pack(fill="x", padx=24, pady=(5, 15))
        label(win, "Modelin cevabı", 13, MUTED, True).pack(anchor="w", padx=24)
        answer = ctk.CTkTextbox(win, fg_color=BG, border_width=1, border_color=BORDER, font=font(14))
        answer.pack(fill="both", expand=True, padx=24, pady=(5, 16))
        def submit():
            try:
                self.store.submit("Manuel", question.get("1.0", "end-1c"), answer.get("1.0", "end-1c"), uuid.uuid4().hex)
            except ValueError as exc:
                messagebox.showerror("Denetim", str(exc), parent=win)
                return
            win.destroy()
            self.latest()
        button(win, "Denetimi başlat", submit, primary=True).pack(fill="x", padx=24, pady=(0, 23))

    def pair_dialog(self):
        win = self.dialog("Tarayıcı uzantısı", 640, 490)
        label(win, "Tarayıcı bağlantısı", 25, bold=True).pack(anchor="w", padx=25, pady=(23, 9))
        label(win, "Chrome / Edge  ·  ChatGPT, Claude, Gemini, DeepSeek", 14, MUTED).pack(anchor="w", padx=25)
        instructions = ("1. Uzantı klasörünü dışa aktar.\n"
                        "2. chrome://extensions veya edge://extensions sayfasını aç.\n"
                        "3. Geliştirici modunu aç ve Paketlenmemiş öğe yükle'yi seç.\n"
                        "4. HalluGuard uzantı klasörünü seç. Uzantı simgesinden anahtarı yapıştır.")
        label(win, instructions, 14, TEXT, justify="left", anchor="w", wraplength=565).pack(
            fill="x", padx=25, pady=(20, 15))
        button(win, "Uzantı klasörünü dışa aktar", lambda: self.export_extension(win), primary=True).pack(
            fill="x", padx=25, pady=(0, 13))
        label(win, "Eşleştirme anahtarı", 13, MUTED, True).pack(anchor="w", padx=25)
        token = self.store.settings()["token"]
        key = ctk.CTkEntry(win, font=font(13), fg_color=BG, border_color=BORDER, height=40)
        key.pack(fill="x", padx=25, pady=(5, 8))
        key.insert(0, token)
        key.configure(state="readonly")
        def copy():
            self.clipboard_clear()
            self.clipboard_append(token)
            copy_button.configure(text="Anahtar kopyalandı")
        copy_button = button(win, "Anahtarı kopyala", copy)
        copy_button.pack(fill="x", padx=25)
        label(win, "Eşleştirilen uzantı yeni tamamlanan yanıtları otomatik denetleyebilir.",
              12, MUTED, wraplength=550, justify="left").pack(anchor="w", padx=25, pady=13)

    def export_extension(self, parent):
        destination = filedialog.askdirectory(parent=parent, initialdir=str(self.store.data_dir), title="Uzantı klasörünün kaydedileceği konum")
        if destination:
            folder = Path(destination) / "HalluGuard-extension"
            try:
                shutil.copytree(HERE / "extension", folder, dirs_exist_ok=True)
                os.startfile(str(folder))
            except OSError as exc:
                messagebox.showerror("Uzantı", str(exc), parent=parent)
                return
            messagebox.showinfo("Uzantı", f"Uzantı klasörü hazır.\n{folder}", parent=parent)

    def settings_dialog(self):
        win = self.dialog("Ayarlar", 740, 635)
        win.minsize(580, 460)
        settings = self.store.settings()
        label(win, "Doğrulama ayarları", 25, bold=True).pack(anchor="w", padx=25, pady=(24, 15))
        form = ctk.CTkScrollableFrame(win, fg_color="transparent", scrollbar_button_color=BORDER)
        form.pack(fill="both", expand=True, padx=(14, 10), pady=(0, 10))

        def model_choice(title, values, key, ollama_key):
            group = ctk.CTkFrame(form, fg_color="transparent")
            group.pack(fill="x", padx=9, pady=(0, 13))
            label(group, title, 13, MUTED, True).pack(anchor="w")
            custom = ctk.CTkFrame(group, fg_color="transparent")
            label(custom, "Ollama model kimliği", 12, MUTED).pack(anchor="w")
            ollama_id = ctk.CTkEntry(custom, height=38, fg_color=BG, border_color=BORDER,
                                     font=font(13), placeholder_text="ör. qwen3.5:4b")
            ollama_id.insert(0, settings[ollama_key])
            ollama_id.pack(fill="x", pady=(5, 0))

            def toggle_custom(choice):
                if choice == CUSTOM_MODEL:
                    custom.pack(fill="x", pady=(9, 0))
                else:
                    custom.pack_forget()

            control = ctk.CTkOptionMenu(group, values=list(values), height=38, fg_color=CARD,
                                        button_color=BLUE, font=font(13), command=toggle_custom)
            control.set(settings[key])
            control.pack(fill="x", pady=(5, 0))
            toggle_custom(settings[key])
            return control, ollama_id

        model, planner_ollama = model_choice("İddia ve sorgu modeli", MODELS, "model", "planner_ollama")
        nli, nli_ollama = model_choice("NLI / kanıt değerlendirme modeli", NLI_MODELS, "nli_model", "nli_ollama")
        label(form, "Hesaplama cihazı (yerel iddia modeli)", 13, MUTED, True).pack(anchor="w", padx=9)
        device = ctk.CTkOptionMenu(form, values=["auto", "cpu", "cuda"], height=38, fg_color=CARD,
                                   button_color=BLUE, font=font(13))
        device.set(settings["device"])
        device.pack(fill="x", padx=9, pady=(5, 13))
        label(form, "Model ağırlıkları klasörü", 13, MUTED, True).pack(anchor="w", padx=9)
        cache = ctk.CTkEntry(form, height=38, fg_color=BG, border_color=BORDER, font=font(12))
        cache.insert(0, settings["cache"])
        cache.pack(fill="x", padx=9, pady=(5, 7))
        def browse():
            path = filedialog.askdirectory(parent=win)
            if path:
                cache.delete(0, "end")
                cache.insert(0, path)
        button(form, "Klasör seç", browse).pack(anchor="e", padx=9, pady=(0, 7))
        def save():
            try:
                self.store.set_settings(model.get(), device.get(), cache.get(), nli_model=nli.get(),
                                        planner_ollama=planner_ollama.get(), nli_ollama=nli_ollama.get())
            except ValueError as exc:
                messagebox.showerror("Ayarlar", str(exc), parent=win)
                return
            win.destroy()
        footer = ctk.CTkFrame(win, fg_color="transparent")
        footer.pack(fill="x", padx=25, pady=(0, 16))
        button(footer, "Kaydet", save, primary=True).pack(fill="x", pady=(0, 7))
        button(footer, "Geçmiş verilerinin klasörünü aç", lambda: os.startfile(str(self.store.data_dir))).pack(fill="x")

    def export(self, job):
        path = filedialog.asksaveasfilename(parent=self, initialdir=str(self.store.data_dir), defaultextension=".json",
                                           initialfile=f"halluguard-{job['id'][:8]}.json",
                                           filetypes=[("JSON", "*.json")])
        if path:
            try:
                Path(path).write_text(json.dumps(job["result"], ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("Rapor", str(exc), parent=self)

    def retry(self, job):
        self.store.retry(job["id"])
        self.refresh_now()

    def close(self):
        self.dispatcher.close()
        self.bridge.shutdown()
        self.bridge.server_close()
        self.destroy()


def main():
    data = Path(os.getenv("HALLUGUARD_DATA_DIR", str(Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "HalluGuard")))
    data.mkdir(parents=True, exist_ok=True)
    try:
        store = Store(data)
        try:
            bridge = Bridge(store)
        except OSError:
            messagebox.showinfo("HalluGuard", "Yerel bağlantı adresi kullanımda. HalluGuard zaten açık olabilir.")
            return
        thread = threading.Thread(target=bridge.serve_forever, daemon=True)
        thread.start()
        dispatcher = Dispatcher(store)
        dispatcher.start()
        app = App(store, bridge, dispatcher)
        app.mainloop()
    except Exception:
        (data / "desktop-error.log").write_text(traceback.format_exc(), encoding="utf-8")
        messagebox.showerror("HalluGuard", "Uygulama başlatılamadı. Ayrıntılar: " + str(data / "desktop-error.log"))


if __name__ == "__main__":
    main()


