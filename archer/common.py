"""Shared inference utilities for ARCHER."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from modeling.one_d_piece import OneDPiece


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ImageRecordDataset(Dataset):
    """Load image records with the tokenizer preprocessing."""

    def __init__(self, records: list[dict], crop_size: int):
        self.records = records
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    crop_size,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record["image_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        label = -1 if record.get("label") is None else int(record["label"])
        return tensor, record["image_id"], label


def resolve_checkpoint(config, checkpoint_arg: Optional[str]) -> Path:
    """Resolve an explicit checkpoint or the evaluation checkpoint in config."""

    if checkpoint_arg:
        return Path(checkpoint_arg)
    init_weight = config.experiment.get("init_weight")
    if init_weight:
        return Path(init_weight)
    raise FileNotFoundError("Pass --checkpoint or set experiment.init_weight in the config.")


def load_model(config, checkpoint: Path, device: torch.device) -> OneDPiece:
    """Load the frozen One-D-Piece tokenizer used by the paper."""

    model = OneDPiece(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    message = model.load_state_dict(state, strict=False)
    missing = message.missing_keys
    if message.missing_keys or message.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={missing[:8]}, "
            f"unexpected={message.unexpected_keys[:8]}"
        )
    return model.to(device)


def load_clip(device: torch.device):
    """Load the frozen OpenCLIP ViT-B/32 target and its two encoders."""

    import open_clip

    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model = model.to(device).eval().requires_grad_(False)
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_image(images: torch.Tensor) -> torch.Tensor:
        images = F.interpolate(images, size=(224, 224), mode="bicubic", align_corners=False)
        return F.normalize(model.encode_image(((images - mean) / std).float()), dim=-1)

    @torch.no_grad()
    def encode_text(texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
        parts = []
        for start in range(0, len(texts), batch_size):
            tokens = open_clip.tokenize(list(texts[start : start + batch_size])).to(device)
            parts.append(F.normalize(model.encode_text(tokens).float(), dim=-1).cpu())
        return torch.cat(parts, 0) if parts else torch.empty(0, 512)

    return encode_image, encode_text, "open_clip:ViT-B-32/openai"


@torch.no_grad()
def decode_with_hidden(model, z_quantized: torch.Tensor, layer_indices: Sequence[int]):
    """Run detokenization once and expose requested pre-pixel decoder states."""

    decoder = model.decoder
    batch, channels, height, width = z_quantized.shape
    if height != 1 or width > decoder.num_latent_tokens:
        raise ValueError(f"Bad latent shape for decoder: {tuple(z_quantized.shape)}")
    x = z_quantized.reshape(batch, channels * height, width).permute(0, 2, 1)
    x = decoder.decoder_embed(x)
    batch_size, seq_len, _ = x.shape
    mask_tokens = decoder.mask_token.repeat(batch_size, decoder.grid_size**2, 1).to(x.dtype)
    class_token = decoder.class_embedding.unsqueeze(0).repeat(batch_size, 1, 1).to(x.dtype)
    mask_tokens = torch.cat([class_token, mask_tokens], dim=1)
    mask_tokens = mask_tokens + decoder.positional_embedding.to(x.dtype)
    x = x + decoder.latent_token_positional_embedding[:seq_len].to(x.dtype)
    x = torch.cat([mask_tokens, x], dim=1)
    x = decoder.ln_pre(x).permute(1, 0, 2)

    hidden = {}
    wanted = set(int(item) for item in layer_indices)
    for index, block in enumerate(decoder.transformer):
        x = block(x)
        if index in wanted:
            hidden[index] = x.permute(1, 0, 2).float().cpu()

    x = x.permute(1, 0, 2)
    spatial = decoder.ln_post(x[:, 1 : 1 + decoder.grid_size**2])
    logits = spatial.permute(0, 2, 1).reshape(
        batch_size, decoder.width, decoder.grid_size, decoder.grid_size
    )
    logits = decoder.conv_out(decoder.ffn(logits.contiguous()))
    return logits, hidden


@torch.no_grad()
def logits_to_image(model, logits: torch.Tensor) -> torch.Tensor:
    if not getattr(model, "finetune_decoder", False):
        return logits.clamp(0, 1)
    states = torch.einsum(
        "nchw,cd->ndhw", logits.softmax(1), model.pixel_quantize.embedding.weight
    )
    return model.pixel_decoder(states).clamp(0, 1)


@torch.no_grad()
def partial_decoder_mask_hidden(model, z_quantized: torch.Tensor, layer: int) -> torch.Tensor:
    """Return only spatial mask states for route-matched latency measurement."""

    decoder = model.decoder
    batch, channels, height, width = z_quantized.shape
    x = z_quantized.reshape(batch, channels * height, width).permute(0, 2, 1)
    x = decoder.decoder_embed(x)
    batch_size, seq_len, _ = x.shape
    mask_tokens = decoder.mask_token.repeat(batch_size, decoder.grid_size**2, 1).to(x.dtype)
    class_token = decoder.class_embedding.unsqueeze(0).repeat(batch_size, 1, 1).to(x.dtype)
    mask_tokens = torch.cat([class_token, mask_tokens], dim=1)
    mask_tokens = mask_tokens + decoder.positional_embedding.to(x.dtype)
    x = x + decoder.latent_token_positional_embedding[:seq_len].to(x.dtype)
    x = torch.cat([mask_tokens, x], dim=1)
    x = decoder.ln_pre(x).permute(1, 0, 2)
    for index, block in enumerate(decoder.transformer):
        x = block(x)
        if index == layer:
            hidden = x.permute(1, 0, 2)
            return hidden[:, 1 : 1 + decoder.grid_size**2].float()
    raise ValueError(f"Layer {layer} is outside the decoder depth.")
