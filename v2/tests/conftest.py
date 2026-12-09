from pathlib import Path
import sys

# Works both after uploading only v2/ and from the parent workspace.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
