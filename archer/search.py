"""Search an archive of One-D-Piece-S-256 codebook IDs with text."""
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from torch.nn.functional import normalize

from .common import load_clip, load_model, partial_decoder_mask_hidden
from .heads import load_head

ROOT = Path(__file__).resolve().parents[1]


def tokenizer_checkpoint():
    return Path(hf_hub_download(
        "turing-motors/One-D-Piece-S-256", "pytorch_model.bin",
        revision="250e95dcb0b29fcfeef4396d1788a9dbd18ca455",
    ))


def load_tokenizer(device, checkpoint=None):
    config = OmegaConf.load(ROOT / "configs/one-d-piece_s256.yaml")
    return load_model(config, checkpoint or tokenizer_checkpoint(), torch.device(device)).eval()


class TokenIndex:
    """An in-memory access index with a query-shared cache of exact CLIP features."""

    @torch.inference_mode()
    def __init__(self, codes, *, checkpoint=None, head_path=None, device=None, batch_size=16):
        codes = torch.as_tensor(codes)
        if codes.ndim != 2 or codes.shape[1] != 256 or not len(codes):
            raise ValueError("Expected a nonempty [N, 256] array of One-D-Piece-S-256 IDs")
        if codes.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
            raise ValueError("Codebook IDs must be integers")
        if int(codes.min()) < 0 or int(codes.max()) >= 4096 or batch_size < 1:
            raise ValueError("Use codebook IDs in [0, 4095] and a positive batch size")
        self.codes = codes.to(device="cpu", dtype=torch.int16, copy=True)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.model = load_tokenizer(self.device, checkpoint)
        self.encode_image, self.encode_text, _ = load_clip(self.device)
        head = load_head(head_path or ROOT / "weights/ARCHERAttention_layer7_seed0_head.pt").to(self.device)
        vectors = []
        for batch in self.codes.split(batch_size):
            ids = batch.to(self.device, dtype=torch.long)
            seq = self.model.quantize.get_codebook_entry(ids.flatten()).reshape(len(ids), 256, 12)
            state = partial_decoder_mask_hidden(self.model, seq.transpose(1, 2).unsqueeze(2), 7)
            vectors.append(normalize(head(state).float(), dim=-1))
        self.access = torch.cat(vectors)
        self.exact = {}

    @torch.inference_mode()
    def search(self, text, shortlist=2):
        """Return (row index, exact cosine score) pairs for the top-M shortlist."""
        if not text.strip() or shortlist < 1:
            raise ValueError("Provide a text query and a positive shortlist size")
        q = self.encode_text([text]).to(self.device)[0]
        selected = (self.access @ q).topk(min(shortlist, len(self.codes))).indices.tolist()
        missing = [i for i in selected if i not in self.exact]
        for start in range(0, len(missing), self.batch_size):
            rows = missing[start:start + self.batch_size]
            ids = self.codes[rows].to(self.device, dtype=torch.long)
            rgb = self.model.decode_tokens(ids).clamp(0, 1)
            features = self.encode_image(rgb).cpu()
            self.exact.update(zip(rows, features.unbind()))
        scores = torch.stack([self.exact[i] for i in selected]) @ q.cpu()
        return [(selected[i], scores[i].item()) for i in scores.argsort(descending=True).tolist()]
