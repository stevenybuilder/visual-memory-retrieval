# Visual memory for wearable assistants

Where did I last see my keys? This system stores object regions before the wearer asks a question. Given an object name, it returns a frame and bounding box from the last 96 seconds.

At one frame per second, OWLv2 selects regions without a text prompt. Quantizing each 512-dimensional descriptor to four bits nearly doubles the number of regions that fit in the same storage budget.

## More regions, same retrieval accuracy

| Regions per frame | Payload for 96 frames | Nearby region stored | Nearby region ranked first |
| --- | ---: | ---: | ---: |
| 12 at 8 bits | 627,072 bytes | 228 / 319 | 41 / 319 |
| 22 at 4 bits | 608,640 bytes | 259 / 319 | 41 / 319 |

The larger candidate set covered **31 more queries**. The ranker used the name score and the age of each region. It picked a nearby region equally often in both settings.

These 319 queries cover 72 placements from one HD-EPIC wearer across four recordings. Each recording was scored using weights fitted on the other three. “Nearby” means within 5° of the projected last resting position. A nearby box can contain the wrong object.

## Run the synthetic tests

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

[Usage and data requirements](EXAMPLES.md) · [Storage and ranking](memory.py) · [Ranker fitting](calibration.py) · [OWLv2 encoder](owlv2.py)
