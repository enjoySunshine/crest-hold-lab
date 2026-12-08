import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor

def fmt(v):
    fv = float(v)
    if fv != fv:
        return "nan"
    return f"{fv:.6f}"

def show(tag, vals):
    x = Tensor(vals)
    if len(vals) == 1:
        y = x * 0
    else:
        d = x[1:] - x[:-1]
        y = d.cat(d[-1:])
    print(tag, "y", " ".join(fmt(v) for v in y.tolist()), "dtype", y.dtype, "n", len(vals))

if __name__ == "__main__":
    show("wide", [1.0, 2.0, 4.0, 7.0, 11.0])
    show("peak", [1.0, 3.0, 3.0, 1.0])
    show("mid", [1.0, 10.0, 2.0])
    show("pair", [3.0, 8.0])
    show("one", [4.0])
