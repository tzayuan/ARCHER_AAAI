"""Identity of the balanced ImageNet-1k validation gallery."""
from collections import Counter
import hashlib
import json


def gallery_id(records):
    ids = [(str(row["image_id"]), int(row["label"])) for row in records]
    if len(ids) != 50000 or len({key for key, _ in ids}) != 50000:
        raise ValueError("Expected 50,000 unique ImageNet validation images")
    if Counter(label for _, label in ids) != {i: 50 for i in range(1000)}:
        raise ValueError("Expected 50 images for each of the 1,000 classes")
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
