import argparse
from pathlib import Path

from .server import run

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(
    prog="python -m examples.web_ui",
    description="A window for NeuTTS Mini 1: type, listen as it is made, and clone voices.",
)
parser.add_argument("--models", default=HERE / "data" / "models", help="Folder for the model")
parser.add_argument(
    "--data", default=HERE / "data", help="Folder for recordings, cloned voices and the log"
)
parser.add_argument("--port", type=int, default=0, help="Port. By default, any free one")
parser.add_argument(
    "--no-window", action="store_true", help="Print the address, and run until Ctrl+C"
)
args = parser.parse_args()
run(Path(args.models), Path(args.data), args.port, window=not args.no_window)
