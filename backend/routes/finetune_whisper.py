from pathlib import Path
import sys


backend_dir = Path(__file__).resolve().parents[1]
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from training.finetune_whisper import main


if __name__ == "__main__":
    main()
