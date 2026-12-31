"""Refresh portable code/config, notebook mirrors and their exact file manifest."""
import hashlib
import json
from pathlib import Path
import pprint
import re
import shutil

from build_v4_rag import build_bundle
from update_v4_notebook import update


ROOT = Path(__file__).resolve().parents[1]
SPECIAL = {"Train.ipynb": "notebook-v4-structure", "testv1.ipynb": "notebook-v4-structure",
           "package_manifest.json": "embedded-manifest-equality"}


def main():
    destination = ROOT / 'v4'
    shutil.copyfile(ROOT / 'configs/rag_sources.json', destination / 'rag_sources.json')
    bundle = build_bundle(ROOT)
    update()
    names = sorted(path.name for path in destination.iterdir() if path.is_file() and not path.name.startswith('.'))
    if 'package_manifest.json' not in names:
        names.append('package_manifest.json')
        names.sort()
    manifest = {"format": "halludet-flat-manifest-v1", "expected_names": names, "file_count": len(names),
                "files": {name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
                          for name in names if name not in SPECIAL},
                "validation": {name: rule for name, rule in SPECIAL.items() if name in names}}
    (destination / 'package_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    notebook = json.loads((destination / 'Train.ipynb').read_text(encoding='utf-8'))
    replacements = 0
    for cell in notebook['cells']:
        text = ''.join(cell.get('source', []))
        if '# BEGIN VERIFIED MANIFEST' in text:
            block = '# BEGIN VERIFIED MANIFEST\nEXPECTED_MANIFEST = ' + pprint.pformat(manifest, width=120, sort_dicts=True) + '\n# END VERIFIED MANIFEST'
            text, count = re.subn(r'# BEGIN VERIFIED MANIFEST[\s\S]*?# END VERIFIED MANIFEST', lambda _: block, text)
            cell['source'] = text.splitlines(keepends=True)
            replacements += count
    if replacements != 1:
        raise ValueError('The notebook must contain exactly one embedded verified manifest')
    notebook_path = destination / 'Train.ipynb'
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    (ROOT / 'Train-v4.ipynb').write_bytes(notebook_path.read_bytes())
    print(json.dumps({'payload_files': len(names), 'rag_python_files': bundle['python_files'],
                      'rag_archive_bytes': bundle['bytes'], 'notebook_cells': len(notebook['cells'])}, indent=2))


if __name__ == '__main__':
    main()
