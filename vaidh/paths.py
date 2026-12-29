"""Central paths. Set VAIDH_PACK to the Applied_AI_Student_Pack folder if it is not the default."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACK = Path(os.environ.get(
    "VAIDH_PACK",
    ROOT / "pack" if (ROOT / "pack").exists() else ROOT.parent / "student_pack" / "Applied_AI_Student_Pack",
))
DATA = PACK / "data"
ART = ROOT / "artifacts"          # models, indexes, caches produced by scripts / Colab
OUT = ROOT / "outputs"            # logs, predictions, metric tables
TRAIN_DATA = ROOT / "training_data"  # hand-checked relevance pairs
for _p in (ART, OUT, TRAIN_DATA):
    _p.mkdir(parents=True, exist_ok=True)
