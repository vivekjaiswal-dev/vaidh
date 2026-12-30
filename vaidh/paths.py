"""Central paths. Set VAIDH_PACK to your data folder if it is not ./pack."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACK = Path(os.environ.get(
    "VAIDH_PACK",
    ROOT / "pack",
))
DATA = PACK / "data"
ART = ROOT / "artifacts"          # models, indexes, caches produced by scripts / Colab
OUT = ROOT / "outputs"            # logs, predictions, metric tables
TRAIN_DATA = ROOT / "training_data"  # hand-checked relevance pairs
for _p in (ART, OUT, TRAIN_DATA):
    _p.mkdir(parents=True, exist_ok=True)
