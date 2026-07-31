import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_root_str = str(ROOT)
sys.path = [p for p in sys.path if os.path.abspath(p) != _root_str] + [_root_str]
HF_DIR = ROOT / 'datasets'
HF_DIR.mkdir(exist_ok=True)
os.environ.setdefault('HF_HOME', str(HF_DIR))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

try:

    import pyarrow

except ImportError:

    pass
