# ARCHER: On-Demand Semantic Indexing for Scalable Visual Token Archives

**AAAI 2027** · [Quickstart](#quickstart) · [Pretrained weights](#pretrained-weights) · [Evaluation](docs/reproduction.md) · [Citation](#citation)

ARCHER makes an archive of visual tokens searchable before every image has been reconstructed. A lightweight head maps spatial states from a frozen detokenizer into CLIP space. Each text query selects a shortlist. ARCHER reconstructs and encodes each candidate on its first visit, then uses its exact image feature for reranking and subsequent queries.

![ARCHER builds a search index from detokenizer states, reconstructs shortlisted images, and caches exact features.](assets/overview.png)

## Quickstart

From the repository root, install the dependencies with Python 3.9 and search the included six-image token archive. The first run downloads One-D-Piece-S-256 and OpenCLIP. The trained ARCHER head is included.

```bash
python -m pip install -r requirements.txt
python examples/search.py "a cup of coffee" "a cup of coffee"
```

Both queries rank `coffee.png` first. The first query reconstructs two candidates. The second reuses both cached features. The example runs on CPU or CUDA. [Search your own photos or token archive](examples/README.md)

## Pretrained weights

The released heads map One-D-Piece-S-256 streams into the 512-dimensional OpenCLIP ViT-B/32 embedding space. Each checkpoint is approximately 1 MiB. **ARCHER seed 0** is the default for inference. The three seeds correspond to independent fits on 5,000 COCO images.

| Head | Input | Checkpoints |
| --- | --- | --- |
| ARCHER | Spatial mask states after decoder block 8 | [Seed 0](weights/ARCHERAttention_layer7_seed0_head.pt) · [Seed 1](weights/ARCHERAttention_layer7_seed1_head.pt) · [Seed 2](weights/ARCHERAttention_layer7_seed2_head.pt) |
| Raw-token baseline | Dequantized codebook vectors | [Seed 0](weights/RawTokenParamMatched_seed0_head.pt) · [Seed 1](weights/RawTokenParamMatched_seed1_head.pt) · [Seed 2](weights/RawTokenParamMatched_seed2_head.pt) |

## Results

Recall@1 after reranking. ARCHER reports mean ± sample standard deviation over three seeds. FullDecoded indexes every reconstructed image. The same COCO-trained heads are applied directly to ImageNet.

| Gallery | Text query | Shortlist (% of gallery) | ARCHER R@1 | FullDecoded R@1 |
| --- | --- | ---: | ---: | ---: |
| COCO Karpathy 5k | Caption | 200 (4%) | 0.2343 ± 0.0007 | 0.2459 |
| COCO Karpathy 5k | Caption | 500 (10%) | 0.2431 ± 0.0004 | 0.2459 |
| ImageNet val 50k | Class name | 1,000 (2%) | 0.6790 ± 0.0062 | 0.7060 |

On a separate gallery of 5,000 COCO images and 45,000 ImageNet distractors, time to the first result was **76.9 s** for ARCHER, including one-time target binding, versus **344.3 s** for FullDecoded (4.48× speedup on an RTX 4090). Both routes started from resident tokens and a precomputed query. [Timing protocol](docs/reproduction.md#first-result-timing) · [Per-seed retrieval results](results/retrieval.csv)

## Citation

```bibtex
@inproceedings{chen2027archer,
  title     = {{ARCHER}: On-Demand Semantic Indexing for Scalable Visual Token Archives},
  author    = {Chen, Zeyuan and Xia, Yichong and Hang, Xinyu and Zhang, Jiaqi and Huang, Zhimeng and Wang, Shanshe},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and acknowledgments

ARCHER code and trained heads are released under the [Apache 2.0 license](LICENSE). The implementation builds on One-D-Piece, TiTok, and OpenCLIP. Upstream checkpoints retain their respective licenses. [One-D-Piece](https://github.com/turingmotors/One-D-Piece) · [TiTok](https://github.com/bytedance/1d-tokenizer) · [OpenCLIP](https://github.com/mlfoundations/open_clip)
