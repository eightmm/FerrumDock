"""Historical PB2 entry point: candidate placement only, no refinement."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from fdprep_model import BACKBONE, STANDARD, key, model, source_key, xyz  # noqa: E402,F401

if __name__ == '__main__':
    src, dest = map(Path, sys.argv[1:])
    result, receipt = model(src.read_bytes())
    with dest.open('xb') as out:
        out.write(result)
    print(json.dumps(receipt, allow_nan=False))
