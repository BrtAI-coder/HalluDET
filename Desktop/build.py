"""Create a Windows EXE with the existing, validated inference runtime."""
import argparse
import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = HERE / ".build"
STAGED = BUILD / "runtime-building.exe"
DIST = HERE / "dist" / "HalluGuard.exe"

def add_tree(archive, source, target, *, exclude=(), skip_existing=False):
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        if any(part in exclude or part == "__pycache__" for part in relative.parts):
            continue
        if path.suffix in (".pyc", ".pyo"):
            continue
        name = (Path(target) / relative).as_posix()
        if not skip_existing or name not in archive.NameToInfo:
            archive.write(path, name)


def bundle_onnx_runtime(archive):
    """Add ERNIE-M inference dependencies missing from a new or refreshed EXE."""
    site = Path(sys.prefix) / "Lib" / "site-packages"
    cache = ROOT / "V2" / ".cache" / "onnx-runtime"
    packages = (
        ("onnxruntime", "onnxruntime/__init__.py", ("onnxruntime",)),
        ("flatbuffers", "flatbuffers/__init__.py", ("flatbuffers",)),
        ("protobuf", "google/protobuf/__init__.py", ("google/protobuf", "google/_upb")),
    )
    for distribution, marker, modules in packages:
        if "Lib/site-packages/" + marker in archive.NameToInfo:
            continue
        for source in (site, cache):
            metadata = next(source.glob(distribution + "-*.dist-info"), None)
            if not (source / marker).is_file() or metadata is None:
                continue
            for module in modules:
                add_tree(archive, source / module, "Lib/site-packages/" + module, skip_existing=True)
            add_tree(archive, metadata, "Lib/site-packages/" + metadata.name, skip_existing=True)
            break
        else:
            raise RuntimeError("Install onnxruntime and its dependencies into the V2 .venv, "
                               f"or provide {distribution} in V2/.cache/onnx-runtime.")

def compile_launcher(target):
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:x64",
                    "/reference:System.IO.Compression.dll", "/reference:System.IO.Compression.FileSystem.dll",
                    "/reference:System.Windows.Forms.dll", "/reference:System.Drawing.dll",
                    "/out:" + str(target), str(HERE / "Launcher.cs")], check=True)

def runtime():
    BUILD.mkdir(exist_ok=True)
    base = Path(sys.base_prefix)
    site = Path(sys.prefix) / "Lib" / "site-packages"
    if not (site / "torch").is_dir() or not (site / "transformers").is_dir():
        raise RuntimeError("Run with the V2 .venv Python.")
    compile_launcher(STAGED)
    # Append mode writes ZIP offsets relative to the EXE start, allowing the
    # native launcher to open its own payload without a second copy.
    with zipfile.ZipFile(STAGED, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name in ("python.exe", "pythonw.exe", "python311.dll", "python3.dll",
                     "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt"):
            archive.write(base / name, name)
        add_tree(archive, base / "DLLs", "DLLs")
        add_tree(archive, base / "Lib", "Lib", exclude=("site-packages", "test", "turtledemo", "idlelib"))
        add_tree(archive, base / "tcl", "tcl")
        # V2's tested environment, including the CUDA runtime. Omit datasets
        # and test/analytics packages which are outside the desktop feature.
        excluded = ("datasets", "pyarrow", "pandas", "pytest", "_pytest", "sentence_transformers", "customtkinter", "darkdetect")
        for path in site.iterdir():
            if path.name == "__pycache__" or any(path.name == item or path.name.startswith(item + "-")
                                                 or path.name.startswith(item + ".") for item in excluded):
                continue
            if path.is_dir():
                print("Bundling", path.name, flush=True)
                add_tree(archive, path, "Lib/site-packages/" + path.name)
            elif path.suffix != ".pyc":
                archive.write(path, "Lib/site-packages/" + path.name)
        # The GUI dependency is installed in the base interpreter on this machine.
        for name in ("customtkinter", "darkdetect"):
            candidates = list(site.glob(name + "*")) or list((base / "Lib/site-packages").glob(name + "*"))
            if not candidates:
                raise RuntimeError("Install customtkinter into the build environment.")
            for path in candidates:
                if path.is_dir():
                    add_tree(archive, path, "Lib/site-packages/" + path.name)
        archive.writestr("python311._pth", ".\nDLLs\nLib\nLib/site-packages\nimport site\n")
    print(f"Runtime staged: {STAGED.stat().st_size / 1024**2:.0f} MiB", flush=True)

def finish():
    DIST.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(STAGED, "a", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        # Refresh builds keep the already-compressed runtime and replace app entries.
        archive.filelist = [entry for entry in archive.filelist
                            if not entry.filename.startswith("app/") and entry.filename != "build-id.txt"]
        archive.NameToInfo = {entry.filename: entry for entry in archive.filelist}
        bundle_onnx_runtime(archive)
        for name in ("main.py", "service.py", "worker.py"):
            archive.write(HERE / name, "app/" + name)
        add_tree(archive, ROOT / "V2/web_verifier", "app/web_verifier")
        add_tree(archive, HERE / "extension", "app/extension")
        archive.writestr("build-id.txt", datetime.datetime.now(datetime.timezone.utc).strftime("%y%m%d%H%M%S"))
    os.replace(STAGED, DIST)
    print(f"Created {DIST} ({DIST.stat().st_size / 1024**2:.0f} MiB)", flush=True)

def refresh():
    """Reuse the packaged dependencies when changing only the app or launcher."""
    BUILD.mkdir(exist_ok=True)
    launcher = BUILD / "launcher.exe"
    compile_launcher(launcher)
    with zipfile.ZipFile(DIST) as archive:
        prefix = min(entry.header_offset for entry in archive.infolist())
    binary = launcher.read_bytes()
    if len(binary) > prefix:
        raise RuntimeError("Launcher grew beyond its reserved prefix. Run build.py all.")
    shutil.copyfile(DIST, STAGED)
    with STAGED.open("r+b") as app:
        app.write(binary)
        app.write(bytes(prefix - len(binary)))
    finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["runtime", "finish", "refresh", "all"], default="all", nargs="?")
    args = parser.parse_args()
    if args.stage in ("runtime", "all"):
        runtime()
    if args.stage in ("finish", "all"):
        finish()

    if args.stage == "refresh":
        refresh()


