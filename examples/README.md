# Searching your own archive

Run the examples from the repository root after installing the [requirements](../requirements.txt).

## Start from photos

Encode your image directory once. Subsequent searches read only the saved archive and model weights.

```bash
python examples/encode_images.py ./photos ./outputs/my_gallery.json
python examples/search.py --archive ./outputs/my_gallery.json --shortlist 10 "a person riding a bike"
```

## Start from tokens

Pass an integer array of shape `[N, 256]` containing One-D-Piece-S-256 codebook IDs. The row IDs returned by `search` index the input array. Keep the same `TokenIndex` instance across queries to reuse the exact-feature cache.

```python
import json
from pathlib import Path

from archer.search import TokenIndex

rows = json.loads(Path("examples/gallery.json").read_text())
index = TokenIndex([row["codes"] for row in rows])
for row_id, score in index.search("a close-up of a cat", shortlist=2):
    print(rows[row_id]["name"], round(score, 4))
```

To use a different ARCHER seed, pass its checkpoint path as `head_path` when constructing the index. [Pretrained weights](../README.md#pretrained-weights)

## Sample photo credits

Each entry in `gallery.json` contains a filename and 256 One-D-Piece-S-256 codebook IDs. The six source photographs and their license information are available in the [scikit-image sample collection](https://scikit-image.org/docs/stable/api/skimage.data.html).

| File | Subject | Credit |
| --- | --- | --- |
| astronaut.png | Astronaut Eileen Collins | NASA, public domain |
| camera.png | Photographer with a tripod | Lav Varshney, CC0 |
| chelsea.png | Chelsea the cat | Stefan van der Walt, CC0 |
| coffee.png | Coffee at Pikolo Espresso Bar | Rachel Michetti, CC0 |
| hubble_deep_field.jpg | Hubble eXtreme Deep Field | NASA and Hubble observing teams, public domain |
| rocket.jpg | Falcon 9 carrying DSCOVR | SpaceX, public domain |
