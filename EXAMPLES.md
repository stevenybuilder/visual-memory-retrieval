# Using the visual memory

This example uses two synthetic descriptors. The same stored frame answers two different queries.

```python
import numpy as np
from memory import Memory

bank = Memory(bits=4, limit=22, window=96)
boxes = [[0.3, 0.5, 0.1, 0.1], [0.7, 0.5, 0.1, 0.1]]
features = np.eye(512, dtype=np.float32)[:2]
bank.add(boxes, [0.9, 0.8], features, [0, 0], [1, 1])
assert bank.query(features[0]).slot == 0
assert bank.query(features[1]).slot == 1
assert bank.nbytes == 6340
```

Each frame stores a 4-byte count plus 32 bytes of metadata and either 256 or 512 descriptor bytes per region. The payload excludes Python object overhead and temporary query arrays. The default score subtracts an age penalty of ln(2)/60 per tick. Pass `weights=(logit_weight, age_weight)` to use a fitted score.

## Optional OWLv2 encoder

With CUDA, PyTorch, Transformers 4.57.3 and a local copy of `google/owlv2-base-patch16-ensemble`, provide RGB frames as H×W×3 uint8 arrays at 1 Hz.

```python
from memory import Memory
from owlv2 import Detector, encode

def find_object(checkpoint_path, frames, noun):
    detector = Detector(checkpoint_path)
    bank = Memory()
    for rgb in frames:
        bank.add(*encode(detector, rgb))
    return bank.query(detector.text([noun])[0])
```

This repository contains the memory, retrieval code and optional image encoder. The tests use synthetic inputs. Reproducing the table also requires the original recordings, placement annotations, camera geometry and fold-specific ranking weights, which are excluded here.

## Calibrating the ranker

Install SciPy with `python -m pip install scipy` to use [calibration.py](calibration.py). For each recording, assemble one example per eligible first query with a two-column matrix of name logits and ages, plus a Boolean mask of nearby candidates. Fit with `weights = fit(recordings, held_out)` and use `bank.query(embedding, weights=weights)` on the held-out recording.

The fit gives equal probability to nearby candidates within each query. Queries without a nearby candidate contribute no training signal. They remain in the evaluation denominator. The fixed score uses the default age penalty. The fitted score learns separate coefficients for logit and age.

| Regions | Bits | Candidate available | Fixed score | Fitted score |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 8 | 228 | 32 | 41 |
| 12 | 4 | 228 | 32 | 37 |
| 22 | 8 | 259 | 35 | 41 |
| 22 | 4 | 259 | 35 | 41 |

All counts are out of 319 queries. The 22-region, 4-bit configuration gained four nearby top-ranked results and lost four others relative to the 12-region, 8-bit configuration.
