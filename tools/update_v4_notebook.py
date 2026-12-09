"""Update the portable notebook workflow without executing any notebook cells."""
import json
from pathlib import Path
import re
import textwrap


ROOT = Path(__file__).resolve().parents[1]


def cell(identity, kind, source):
    result = {"cell_type": kind, "id": identity, "metadata": {},
              "source": source.strip().splitlines(keepends=True)}
    if result["source"]:
        result["source"][-1] = result["source"][-1].rstrip("\n") + "\n"
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


SETTINGS = '''
# Güncel akış: rag. Eski checkpoint eğitimi için encoder veya legacy_calibrator.
TRAINING_WORKFLOW = 'rag'
FIRST_N = None  # None: tüm uygun akış; örnek deneme: 1000. Kaynak kotası yok.
RAG_DATA_CONFIG = PROJECT_ROOT / 'rag_sources.json'
RAG_BASE_MODEL = 'bertug1911/HalluDET'  # HF deposu veya yerel V4 checkpoint'i.
RAG_BASE_REVISION = None
RAG_EPOCHS = 3
RAG_LEARNING_RATE = 0.001
RAG_BATCH_SIZE = 64
RAG_NLI_MODEL = 'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli'
RAG_NLI_REVISION = None
RAG_USE_DENSE = False
RAG_USE_RERANKER = False
RAG_RUN_NAME = 'rag_calibrator'
RAG_RUN_WEB_EXAMPLE = False  # True: eğitim sonrası isteğe bağlı canlı doğrulama.
RAG_WEB_SEARCH = 'duckduckgo'  # Anahtarsız; alternatif: brave veya searxng.
RAG_SEARXNG_URL = None  # Yalnız searxng seçilirse servis adresini yazın.
RAG_WEB_QUESTION = "Jüpiter'in Güneş etrafındaki yörünge süresi nedir?"
RAG_WEB_ANSWER = 'Jüpiter, Güneş etrafındaki bir turunu yaklaşık 12 Dünya yılında tamamlar.'

if TRAINING_WORKFLOW not in ('rag', 'encoder', 'legacy_calibrator'):
    raise ValueError('TRAINING_WORKFLOW: rag, encoder veya legacy_calibrator olmalı.')
if FIRST_N is not None and (type(FIRST_N) is not int or FIRST_N < 1):
    raise ValueError('FIRST_N pozitif tam sayı veya None olmalı.')
if not RAG_RUN_NAME or Path(RAG_RUN_NAME).name != RAG_RUN_NAME or RAG_RUN_NAME in ('.', '..'):
    raise ValueError('RAG_RUN_NAME tek bir klasör adı olmalı.')
RAG_OUTPUT_BASE = (Path('/content/drive/MyDrive/halludet_v4_runs') if IN_COLAB and DRIVE_READY
                   else PROJECT_ROOT.parent / 'halludet_v4_runs')
RAG_OUTPUT_MODEL = RAG_OUTPUT_BASE / RAG_RUN_NAME / 'evidence_mlp.pt'
RAG_MODEL_CACHE_DIR = LOCAL_CACHE_BASE / 'huggingface'
RAG_WEB_OUTPUT = RAG_OUTPUT_MODEL.with_name('web_verification.json')
print('Akış:', TRAINING_WORKFLOW, '| İlk N:', FIRST_N if FIRST_N is not None else 'Sınırsız')
print('Veri seti/özellik dosyaları: kaydedilmez; model ve sayısal rapor kaydedilir.')
'''

READINESS = '''
import subprocess
import json

RAG_READINESS = None
RAG_READY = False

def ensure_rag_ready():
    if TRAINING_WORKFLOW != 'rag':
        return
    if not RAG_READY:
        pending = ', '.join((RAG_READINESS or {}).get('pending_sources', {}))
        raise RuntimeError('RAG kaynak yapılandırması doğrulamadan geçmedi. '
                           'Rapordaki uzak giriş/adaptör hatalarını düzeltin; kaynaklar sessizce atlanmayacak. '
                           'Bekleyen: ' + pending)

if TRAINING_WORKFLOW == 'rag':
    readiness_command = [sys.executable, str(PROJECT_ROOT / 'rag_runtime.py'),
                         '--action', 'check', '--config', str(RAG_DATA_CONFIG)]
    if FIRST_N is not None:
        readiness_command += ['--first-n', str(FIRST_N)]
    checked = subprocess.run(readiness_command, cwd=str(PROJECT_ROOT), check=True,
                             capture_output=True, text=True)
    RAG_READINESS = json.loads(checked.stdout)
    RAG_READY = not bool(RAG_READINESS.get('blockers'))
    print('Seçilen kaynak:', RAG_READINESS['requested_sources'])
    print('Test:', RAG_READINESS['test_fraction'], '| Validation:', RAG_READINESS['validation_fraction'])
    print('Akış:', RAG_READINESS['streaming'], '| Yerel veri kaydı:', RAG_READINESS['persist_dataset'])
    if not RAG_READY:
        print('EĞİTİM HAZIR DEĞİL:')
        for source, reason in RAG_READINESS.get('pending_sources', {}).items():
            print(' -', source + ':', reason)
        print('Sonraki kurulum/eğitim hücreleri model veya veri indirmeden duracak.')
    else:
        print('Seçilen kaynakların uzak giriş/adaptör kontrolü geçti; gerçek veri çalışma sırasında okunacak.')
        print('Kaynak rolleri: doğrudan ilişki, kısmi hedef, düşük ağırlıklı kanıt-saklama ve hukuk kanıt havuzu.')
else:
    print('Eski encoder/calibrator akışı seçildi; yeni RAG kaynakları okunmayacak.')
'''

DEPENDENCIES = '''
import subprocess

if TRAINING_WORKFLOW == 'rag':
    ensure_rag_ready()  # Geçersiz uzak giriş/adaptör ayarında pip/model/veri indirmeden dur.
requirements_file = 'requirements-rag.txt' if TRAINING_WORKFLOW == 'rag' else 'requirements.txt'
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', str(PROJECT_ROOT / requirements_file)])
'''

TRAINING = '''
import subprocess

def build_rag_training_command():
    command = [sys.executable, str(PROJECT_ROOT / 'rag_runtime.py'), '--action', 'train',
               '--config', str(RAG_DATA_CONFIG), '--halludet-checkpoint', str(RAG_BASE_MODEL),
               '--output', str(RAG_OUTPUT_MODEL), '--device', DEVICE,
               '--epochs', str(RAG_EPOCHS), '--learning-rate', str(RAG_LEARNING_RATE),
               '--batch-size', str(RAG_BATCH_SIZE), '--model-cache-dir', str(RAG_MODEL_CACHE_DIR),
               '--nli-model', RAG_NLI_MODEL]
    if FIRST_N is not None:
        command += ['--first-n', str(FIRST_N)]
    if RAG_BASE_REVISION is not None:
        command += ['--base-revision', RAG_BASE_REVISION]
    if RAG_NLI_REVISION is not None:
        command += ['--nli-revision', RAG_NLI_REVISION]
    if RAG_USE_DENSE:
        command += ['--dense']
    if RAG_USE_RERANKER:
        command += ['--rerank']
    return command

if TRAINING_WORKFLOW == 'rag':
    ensure_rag_ready()
    RAG_TRAIN_COMMAND = build_rag_training_command()
    print('Yalnız yeni 10.627 parametreli RAG MLP eğitilecek; taban modeller dondurulur.')
    print('İlk N:', FIRST_N if FIRST_N is not None else 'Sınırsız')
    print('Model:', RAG_OUTPUT_MODEL)
    rag_training_process = subprocess.run(RAG_TRAIN_COMMAND, cwd=str(PROJECT_ROOT), check=True)
else:
    print('RAG eğitimi atlandı; seçilen eski akış aşağıdaki hücrede başlatılır.')
'''


WEB_EXAMPLE = '''
import subprocess
import json

def build_rag_web_command():
    if RAG_WEB_SEARCH not in ('duckduckgo', 'brave', 'searxng'):
        raise ValueError('Canlı web için duckduckgo, brave veya searxng seçin.')
    command = [sys.executable, str(PROJECT_ROOT / 'rag_runtime.py'), '--action', 'verify',
               '--search', RAG_WEB_SEARCH, '--question', RAG_WEB_QUESTION,
               '--answer', RAG_WEB_ANSWER, '--halludet-checkpoint', str(RAG_BASE_MODEL),
               '--calibrator', str(RAG_OUTPUT_MODEL), '--output', str(RAG_WEB_OUTPUT),
               '--device', DEVICE, '--model-cache-dir', str(RAG_MODEL_CACHE_DIR),
               '--nli-model', RAG_NLI_MODEL]
    if RAG_BASE_REVISION is not None:
        command += ['--base-revision', RAG_BASE_REVISION]
    if RAG_NLI_REVISION is not None:
        command += ['--nli-revision', RAG_NLI_REVISION]
    if RAG_USE_DENSE:
        command += ['--dense']
    if RAG_USE_RERANKER:
        command += ['--rerank']
    if RAG_WEB_SEARCH == 'searxng':
        if not RAG_SEARXNG_URL:
            raise ValueError('SearXNG için RAG_SEARXNG_URL ayarlayın.')
        command += ['--searxng-url', RAG_SEARXNG_URL]
    return command

if TRAINING_WORKFLOW == 'rag' and RAG_RUN_WEB_EXAMPLE:
    if not Path(RAG_OUTPUT_MODEL).is_file():
        raise FileNotFoundError('Önce RAG MLP eğitimini tamamlayın veya RAG_OUTPUT_MODEL alanına eğitilmiş modeli verin.')
    subprocess.run(build_rag_web_command(), cwd=str(PROJECT_ROOT), check=True)
    rag_web_result = json.loads(Path(RAG_WEB_OUTPUT).read_text(encoding='utf-8'))
    print('Cevap kararı:', rag_web_result.get('answer_verdict'))
    compatibility = rag_web_result.get('calibrator_compatibility') or {}
    if compatibility.get('distribution_shift'):
        print('Snapshot eğitiminden canlı kanıta geçildi; doğruluk bu dağılımda ayrıca ölçülmelidir.')
    for claim in rag_web_result.get('claims', []):
        print(claim['label'], '|', claim['text'])
        for evidence in claim.get('evidence', []):
            print('  Kaynak:', evidence.get('url'))
    print('Kaynaklı doğrulama raporu:', RAG_WEB_OUTPUT)
else:
    print('Canlı web örneği kapalı. Çalıştırmak için RAG_RUN_WEB_EXAMPLE=True seçin.')
'''


def update():
    path = ROOT / 'v4/Train.ipynb'
    notebook = json.loads(path.read_text(encoding='utf-8'))
    # Idempotent: replace our additions while retaining the established legacy cells.
    cells = [c for c in notebook['cells'] if not c.get('id', '').startswith('rag-')]
    by_id = {c['id']: c for c in cells}
    by_id['ac2d5d50a1b6']['source'] = cell('intro', 'markdown', '''
# V4 — HalluDET-RAG ve eski eğitim akışları

Bu defter JupyterLab/Google Colab için tek düz **v4** klasöründen çalışır.
Varsayılan **RAG**: 16 seçili kaynak, NLI-TR hariç; sınırsız uzak okuma,
isteğe bağlı `FIRST_N`, %5 test + %5 validation. Korpus ve özellik dosyaları
diske yazılmaz. Yeni üç sınıflı 10.627 parametreli MLP eğitilir; taban modeller donar.

Seçilen 16 kaynağın okuma/adaptör yolları bağlıdır. Doğrudan ilişkiler, kısmi sınıf
hedefleri, düşük ağırlıklı kanıt-saklama alıştırmaları ve sıfır ağırlıklı hukuk
kanıt havuzu ayrı tutulur; bütün kayıtlar insan NLI gold sayılmaz. Kaynak kontrolü
uzak giriş/adaptör sözleşmesini ağsız denetler; gerçek veriler çalışma sırasında okunur.
Tam üretim MLP eğitimi sonucu veya genel doğruluk garantisi bu paketle verilmez.
Eski encoder veya iki ikili calibrator için `TRAINING_WORKFLOW` seçimini değiştirin.
''')['source']
    by_id['fdea1e28149a']['source'] = cell('deps-note', 'markdown', '''
## Bağımlılıklar

RAG seçildiyse önce kaynak hazırlık kontrolü geçmelidir. Ardından aynı kernel'ın
Python ortamına `requirements-rag.txt` kurulur. Eski akış `requirements.txt` kullanır.
Uyumlu mevcut CUDA PyTorch korunur. Gerekirse kernel'ı yeniden başlatın.
''')['source']
    by_id['90a27df6f567']['source'] = cell('deps', 'code', DEPENDENCIES)['source']
    device = ''.join(by_id['b632cd8a88c0']['source'])
    device = device.replace('REQUIRE_GPU = True', "REQUIRE_GPU = TRAINING_WORKFLOW != 'rag'")
    by_id['b632cd8a88c0']['source'] = device.splitlines(keepends=True)
    for identity in ('559d0dbe48db', 'ceeb857efce4', 'e314e124ceb4', 'ac1d011a19db', 'c3ab3f7e7b6b'):
        source = ''.join(by_id[identity]['source'])
        if source.startswith("if TRAINING_WORKFLOW != 'rag':\n"):
            source = textwrap.dedent(source.split('\n', 1)[1].split('\nelse:\n', 1)[0])
        if identity == '559d0dbe48db':
            source = source.replace('MAX_TRAIN_SAMPLES = 1000', 'MAX_TRAIN_SAMPLES = FIRST_N')
            source = re.sub(r"(?m)^RESUME = [^\n]*", "RESUME = 'calibrator' if TRAINING_WORKFLOW == 'legacy_calibrator' else 'auto'", source)
            # Repair an earlier substring replacement without ever changing
            # CALIBRATOR_RESUME when rebuilding the generated notebook.
            source = source.replace("CALIBRATOR_RESUME = 'calibrator' if TRAINING_WORKFLOW == 'legacy_calibrator' else 'auto'",
                                    "CALIBRATOR_RESUME = 'auto'")
        wrapped = "if TRAINING_WORKFLOW != 'rag':\n" + textwrap.indent(source.rstrip() + '\n', '    ')
        wrapped += "else:\n    print('Eski akış hücresi RAG modunda atlandı.')\n"
        by_id[identity]['source'] = wrapped.splitlines(keepends=True)
    by_id['b639c48a3167']['source'] = cell('legacy-note', 'markdown', '''
## Eski encoder / ikili calibrator ayarları

Bu bölüm `encoder` veya `legacy_calibrator` seçilince çalışır. Yeni eğitimde
`MAX_TRAIN_SAMPLES=FIRST_N`; varsayılan sınır yoktur. Devam edilen eski checkpoint'in
kayıtlı veri ayrımı ve N değeri korunur. Yeni RAG MLP ile eski iki ikili MLP farklıdır.
''')['source']
    by_id['405e76ecdff1']['source'] = cell('legacy-run-note', 'markdown', '''
## Eski akışı başlat / kaldığın yerden devam et

Yalnız eski encoder/ikili calibrator seçilince çalışır. Önceki güvenli checkpoint
ve resume davranışı korunur. RAG eğitimi yukarıdaki ayrı hücreyi kullanır.
''')['source']
    for c in cells:
        if c['cell_type'] == 'code':
            c.update(outputs=[], execution_count=None)
    insert_at = next(i for i, c in enumerate(cells) if c['id'] == 'fdea1e28149a')
    cells[insert_at:insert_at] = [
        cell('rag-settings-note', 'markdown', '## Güncel RAG ayarları\n\n`FIRST_N=None`: tüm uygun akış. İlk N yalnız istenirse ayarlanır.'),
        cell('rag-settings', 'code', SETTINGS),
        cell('rag-readiness-note', 'markdown', '## Kaynak hazırlık kontrolü\n\nBu adım standart kütüphaneyle çalışır; veri/model indirmez. 16 kaynağın uzak giriş ve adaptör sözleşmesini denetler. Ağ/satır hataları gerçek okuma sırasında ayrıca raporlanır.'),
        cell('rag-readiness', 'code', READINESS)]
    insert_at = next(i for i, c in enumerate(cells) if c['id'] == 'b639c48a3167')
    cells[insert_at:insert_at] = [
        cell('rag-training-note', 'markdown', '''
## Yeni RAG MLP eğitimini başlat

Kaynak kontrolü geçince veri çalışma sırasında uzaktan okunur. Açık üç sınıflı hedefler
yanında, yalnız desteklenmeme bilgisi olan kayıtlarda `{contradiction, unknown}`
izin verilen kümesi ve marginal NLL kullanılır. FCTR/FACTurk/X-Fact kanıt-saklama
örnekleri 0,2 ağırlık; hukuk kanıt havuzu 0 ağırlık taşır. Özgün hükümler altın NLI
etiketine dönüştürülmez. Görev/kaynak sayıları raporda ayrı görünür.

Tekilleştirme ve tam %5 grup testi için metinler RAM'de tutulur; büyük korpusta RAM
ihtiyacı artar. Gerekirse grupları bölmeyen en büyük uygulanabilir 20'nin katı kohort
seçilir; dışarı ayrılan gruplar ve fazla resmî test bileşenleri raporlanır.
Validation en iyi epoch'u seçer; kaydedilen model ayrılmış %5 testte değerlendirilir.
Yalnız model ve sayısal rapor kaydedilir. Bu yeni MLP yolunda ara checkpoint/resume
henüz yoktur. Kesilirse yeni MLP eğitimine yeniden başlanır; eski akışın resume'u ayrıdır.
'''), cell('rag-training', 'code', TRAINING),
        cell('rag-summary', 'code', '''
if TRAINING_WORKFLOW == 'rag':
    report_file = Path(str(RAG_OUTPUT_MODEL) + '.report.json')
    if report_file.is_file():
        rag_report = json.loads(report_file.read_text(encoding='utf-8'))
        print('Model:', RAG_OUTPUT_MODEL)
        print('Validation:', rag_report.get('validation'))
        print('Ayrılmış %5 test:', rag_report.get('test'))
        print('Eğitim örneği:', rag_report.get('train_samples'))
        preparation = rag_report.get('data_preparation', {})
        print('Bölümler:', preparation.get('split', {}).get('split_counts'))
        print('Görev rolleri:', preparation.get('task_roles'))
        print('Anotasyon türleri:', preparation.get('supervision_counts'))
        print('Kısmi hedef kayıtları:', preparation.get('partial_label_records'))
        print('Kohort/dışarı ayrılan gruplar:', preparation.get('split', {}).get('dataset_cohort_normalization'))
    else:
        print('Henüz tamamlanmış yeni RAG MLP eğitimi yok.')
'''),
        cell('rag-web-note', 'markdown', '''
## İsteğe bağlı canlı web doğrulaması

`RAG_RUN_WEB_EXAMPLE=False` varsayılanında bu hücre arama yapmaz. Eğitimden sonra
`True` seçilirse aynı taban model, NLI, revision ve scorer ayarlarıyla kaydedilen
RAG MLP kullanılır. `RAG_WEB_SEARCH='duckduckgo'` anahtar gerektirmez; Brave ve
SearXNG alternatifleri de vardır. Sonuç kaynak URL'leriyle raporlanır. Sağlayıcı
hız/bot sınırları hata olarak bildirilir. V2 özellik sözleşmesi canlı sağlayıcıya
geçişe izin verir ve dağılım değişimini işaretler; bu doğruluk garantisi değildir.
'''),
        cell('rag-web-example', 'code', WEB_EXAMPLE)]
    notebook['cells'] = cells
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    (ROOT / 'Train-v4.ipynb').write_bytes(path.read_bytes())


if __name__ == '__main__':
    update()
