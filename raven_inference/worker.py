"""Bind the offline asset cache and RNGs before running the packaged v18 backend."""

import os
from pathlib import Path
import sys


if __name__ == "__main__":
    assets = Path(sys.argv.pop(1))
    seed = int(sys.argv.pop(1))
    os.environ["TORCH_HOME"] = str(assets / "torch")
    import numpy as np
    import torch
    from . import inference

    np.random.seed(seed)
    torch.manual_seed(seed)
    inference.main()
