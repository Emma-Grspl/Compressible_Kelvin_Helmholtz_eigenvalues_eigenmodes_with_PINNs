from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from kh_subsonic_trainer import *  # noqa: F401,F403
