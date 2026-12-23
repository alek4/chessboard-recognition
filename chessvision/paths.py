"""Where things live. Everything the program writes or downloads goes under data/."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

BOARD_TEMPLATE = DATA / "board_template.png"
HAND_MODEL = DATA / "hand_landmarker.task"
VISION_TRACE = DATA / "vision_trace.log"
SERVER_LOG = DATA / "piece_server.log"
VISION_CASES = DATA / "vision_cases"       # moves the vision could not settle
CORRECTIONS = DATA / "corrections"         # moves fixed by hand (edit mode)
GAMES = DATA / "games"                     # every game: PGN and labelled boards
CLASSIFIER_LOG = DATA / "classifier_log.jsonl"   # what each reader said of each move
SQUARE_CLASSIFIER = ROOT / "weights" / "square_classifier.pt"
