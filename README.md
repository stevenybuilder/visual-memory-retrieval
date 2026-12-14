# Visual memory for wearable assistants

A wearer asks where they last saw an object. The system has already discarded the video frames. What can it retrieve from a few kilobytes of descriptors per second?

At one frame per second, the encoder selects regions by objectness before it knows the question. Each region stores a bounding box, a quantized 512-dimensional OWLv2 descriptor, and the metadata needed to score a text query. The oldest frame expires after 96 ticks. A query returns the best matching frame and box.

## Storage and retrieval

I tested two storage layouts on 319 queries across 72 object placements in four HD-EPIC recordings from one wearer.

| Regions per frame | Bits per value | Bytes over 96 frames | Nearby region available | Nearby region ranked first |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 8 | 627,072 | 228 / 319 | 41 / 319 |
| 22 | 4 | 608,640 | 259 / 319 | 41 / 319 |

The denser memory made nearby evidence available for 31 more queries. The ranker selected it equally often in both configurations. This points to a ranking problem on this sample.

“Nearby” means within 5° of the projected last position while the object was at rest. A nearby box can contain the wrong object. The counts measure spatial proximity only. Ranking used a linear combination of the name score and age, fitted on the other three recordings for each held-out recording.

## Try it on CPU

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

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
