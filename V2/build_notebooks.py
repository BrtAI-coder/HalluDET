"""Regenerate inference notebook and the preserved V1 notebook/manifest."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import pprint
import re

ROOT = Path(__file__).resolve().parent.parent


def cell(kind, identity, source):
    value = {"cell_type": kind, "id": identity, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def write_notebook(path, cells):
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
    for item in cells:
        if item["cell_type"] == "code":
            ast.parse("".join(item["source"]))
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def build_v2():
    cells = [cell("markdown", "intro", """# V2 — Web kanıtıyla doğrulama

Qwen iddiaları ayırır ve sorguları üretir; hazır NLI kanıtları değerlendirir.
Eğitim, eski beş başlıklı model veya MLP yoktur. İlk kullanımda seçilen model indirilir.
`QWEN_MODEL` ile 2B / 1.7B / 0.8B seçin. Bütün `V2` klasörünü birlikte kullanın.
"""), cell("code", "paths", '''from pathlib import Path
import os
import sys

PROJECT_DIR = ""  # Gerekirse V2 klasörünün tam yolu.
candidates = ([Path(PROJECT_DIR)] if PROJECT_DIR else
              [Path.cwd(), Path.cwd() / "V2", Path.cwd().parent / "V2", Path("/content/V2")])
PROJECT_ROOT = next((p.expanduser().resolve() for p in candidates if (p.expanduser() / "web_verifier/planner.py").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("V2 klasörü bulunamadı. PROJECT_DIR alanına yolunu yazın.")
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
sys.path.insert(0, str(PROJECT_ROOT))
loaded = sys.modules.get("web_verifier")
if loaded and Path(loaded.__file__).resolve().parent != PROJECT_ROOT / "web_verifier":
    raise RuntimeError("Başka V2 kodu yüklenmiş. Kernel'ı yeniden başlatın.")
print("Proje:", PROJECT_ROOT)
'''), cell("code", "settings", '''QWEN_MODEL = "qwen3.5-2b"  # qwen3.5-2b / qwen3-1.7b / qwen3.5-0.8b
DEVICE = "auto"  # auto / cuda / cpu
NLI_DEVICE = "cpu"  # GPU belleğini Qwen'e bırakır; auto / cuda / cpu seçilebilir.
PLANNER_ENDPOINT = ""  # Örnek: http://localhost:8000/v1; boşsa yerel model.
SEARCH = "duckduckgo"  # duckduckgo / brave / searxng
SEARXNG_URL = ""
QUESTION = "Jüpiter'in yörünge süresi nedir?"
ANSWER = "Jüpiter Güneş etrafındaki bir turunu yaklaşık 12 Dünya yılında tamamlar."
MAX_ROUNDS = 3
THRESHOLD = 0.70
OUTPUT_PATH = PROJECT_ROOT / "results" / "verification.json"
'''), cell("markdown", "install-info", "Kurulum yalnız bağımlılıkları yükler. Model yükleme sonraki hücrede başlar. Uyumlu CUDA PyTorch kurulumu korunur."),
             cell("code", "install", '''import subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(PROJECT_ROOT / "requirements.txt")])
'''), cell("code", "load", '''from web_verifier.__main__ import make_parser, make_verifier

argv = ["verify", "--planner-model", QWEN_MODEL, "--device", DEVICE, "--nli-device", NLI_DEVICE,
        "--search", SEARCH, "--question", QUESTION, "--answer", ANSWER,
        "--output", str(OUTPUT_PATH), "--max-rounds", str(MAX_ROUNDS), "--threshold", str(THRESHOLD)]
if PLANNER_ENDPOINT:
    argv += ["--planner-endpoint", PLANNER_ENDPOINT]
if SEARCH == "searxng":
    if not SEARXNG_URL:
        raise ValueError("SearXNG için SEARXNG_URL gerekli.")
    argv += ["--searxng-url", SEARXNG_URL]
args = make_parser().parse_args(argv)
verifier = make_verifier(args, [])
print("Hazır:", verifier.planner.generator.model_name)
'''), cell("code", "verify", '''import json
result = verifier.verify(QUESTION, ANSWER)
generator = verifier.planner.generator
result["models"] = {"planner": generator.model_name, "planner_revision": generator.resolved_revision,
                    "nli": verifier.nli.model_name, "nli_revision": verifier.nli.resolved_revision}
result["search"] = SEARCH
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
print("Cevap kararı:", result["answer_verdict"])
for claim in result["claims"]:
    print(claim["id"], claim["label"], claim["text"], claim["probabilities"])
    for evidence in claim["evidence"]:
        print("  Kaynak:", evidence["url"])
    for error in claim["errors"]:
        print("  Hata:", error)
if result["errors"]:
    print("Ayrıştırma hataları:", result["errors"])
print("Rapor:", OUTPUT_PATH)
'''), cell("markdown", "limits", """NLI skorları kalibre edilmemiş model skorlarıdır. `unknown`, yanlışlık kanıtı değildir.
Kelime işaretleri iddia etiketinin yansıtılmasıdır; hatalı tek kelimeyi öğrenmiş token modeli yoktur.
Yeni cevap için QUESTION / ANSWER değişkenlerini değiştirip doğrulama hücresini çalıştırın.
QWEN_MODEL değişirse yükleme hücresini yeniden çalıştırın; GPU belleği için kernel yeniden başlatılabilir.
""")]
    write_notebook(ROOT / "V2/Verify.ipynb", cells)


def build_v1():
    original = json.loads((ROOT / "V1/legacy/v4/Train.ipynb").read_text(encoding="utf-8"))
    cells = []
    selected = [0, 1, 2, 3, 4, 9, 10, 11, 12, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
    for index in selected:
        item = copy.deepcopy(original["cells"][index])
        text = "".join(item["source"])
        if index == 0:
            text = "# V1 — Eski HalluDET encoder ve beş başlık\n\nVarsayılan akış encoder eğitimidir. İkili token/cevap calibrator için `legacy_calibrator` seçilebilir. Yeni web doğrulaması ayrı `V2/Verify.ipynb` defterindedir. Orijinal V4 dosyaları `legacy/v4` içinde korunur.\n"
        if index == 3:
            text = "## V1 klasörünü bul ve doğrula\n\n`PROJECT_DIR` boşsa mevcut/kardeş V1 klasörü aranır. Başka konum için tam yolu yazın. Kaynak dosyaları manifest ile doğrulanır.\n"
        if index == 9:
            cells.append(cell("code", "legacy-workflow", "TRAINING_WORKFLOW = 'encoder'  # encoder veya legacy_calibrator\nFIRST_N = None  # İsteğe bağlı yeni eğitim örnek sınırı.\nif TRAINING_WORKFLOW not in ('encoder', 'legacy_calibrator'):\n    raise ValueError('encoder veya legacy_calibrator seçin.')\n"))
            text = "## Bağımlılıklar\n\nEski modelin `requirements.txt` bağımlılıkları kullanılır.\n"
        if index == 10:
            text = "import subprocess\nsubprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', str(PROJECT_ROOT / 'requirements.txt')])\n"
        if index == 12:
            text = text.replace("REQUIRE_GPU = TRAINING_WORKFLOW != 'rag'", "REQUIRE_GPU = True  # CPU denemesi için False yapın.")
        if index == 18:
            text = "## Encoder / ikili calibrator ayarları\n\nYeni eğitim veya mevcut checkpoint'ten devam. Eski veri protokolü korunur.\n"
        if index == 20:
            text = "## Eğitimi başlat / devam et\n\nYukarıdaki ayarlarla encoder veya ikili calibrator çalışır.\n"
        if index in (19, 21, 23, 25, 26):
            outer = ast.parse(text).body[0]
            assert isinstance(outer, ast.If)
            text = ast.unparse(ast.Module(body=outer.body, type_ignores=[])) + "\n"
        if index == 27:
            text = "Kullanım ve eski dosyaların konumu: [README.md](README.md), [ORGANIZATION.md](ORGANIZATION.md).\n"
        text = text.replace("'v4'", "'V1'").replace('"v4"', '"V1"').replace('/v4', '/V1')
        text = text.replace("PROJECT_ROOT.parent / 'halludet_v4_runs'", "PROJECT_ROOT / 'outputs'")
        text = text.replace("PROJECT_ROOT.parent / 'halludet_v4_cache'", "PROJECT_ROOT / '.cache'")
        item["source"] = text.splitlines(keepends=True)
        if item["cell_type"] == "code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)
    write_notebook(ROOT / "V1/Train.ipynb", cells)
    test = json.loads((ROOT / "V1/legacy/v4/testv1.ipynb").read_text(encoding="utf-8"))
    for item in test["cells"]:
        text = "".join(item["source"]).replace('/v4', '/V1').replace('"v4"', '"V1"').replace("'v4'", "'V1'")
        text = text.replace('v4 klasörü', 'V1 klasörü').replace('v4 içinden', 'V1 içinden').replace("v4'ün", "V1'in")
        text = text.replace("PROJECT_ROOT.parent /", "PROJECT_ROOT /")
        item["source"] = text.splitlines(keepends=True)
        if item["cell_type"] == "code":
            item.update(execution_count=None, outputs=[])
    write_notebook(ROOT / "V1/testv1.ipynb", test["cells"])
    root = ROOT / "V1"
    special = {"Train.ipynb": "notebook-v4-structure", "testv1.ipynb": "notebook-v4-structure",
               "package_manifest.json": "embedded-manifest-equality"}
    names = sorted(p.name for p in root.iterdir() if p.is_file() and not p.name.startswith('.'))
    manifest = {"format": "halludet-flat-manifest-v1", "expected_names": names, "file_count": len(names),
                "files": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names if name not in special},
                "validation": special}
    (root / "package_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    notebook = json.loads((root / "Train.ipynb").read_text(encoding="utf-8"))
    for item in notebook["cells"]:
        source = "".join(item["source"])
        if "# BEGIN VERIFIED MANIFEST" in source:
            block = "# BEGIN VERIFIED MANIFEST\nEXPECTED_MANIFEST = " + pprint.pformat(manifest, width=120, sort_dicts=True) + "\n# END VERIFIED MANIFEST"
            source, count = re.subn(r"# BEGIN VERIFIED MANIFEST[\s\S]*?# END VERIFIED MANIFEST", lambda _: block, source)
            assert count == 1
            item["source"] = source.splitlines(keepends=True)
    write_notebook(root / "Train.ipynb", notebook["cells"])


if __name__ == "__main__":
    build_v2()
    build_v1()
    print("V1/Train.ipynb, V1/testv1.ipynb, V1/package_manifest.json, V2/Verify.ipynb refreshed")
