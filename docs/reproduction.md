# Evaluation and training

The primary setup uses One-D-Piece-S-256, 256 codebook IDs per image, and OpenCLIP ViT-B/32 with OpenAI weights. The readout takes spatial mask states after the eighth transformer block (zero-indexed layer 7), before the RGB head. Head fitting uses frozen image features as targets. Validation captions select the readout layer.

## Inspect the results

The following command uses only the Python standard library. It aggregates the released per-seed rows and reports the sample standard deviation. R@k counts queries with a positive in the first k results. Candidate recall counts queries with any positive in the shortlist before reranking.

```bash
python scripts/summarize_results.py
```

| Gallery | Queries | Positive for a query |
| --- | --- | --- |
| COCO Karpathy 5k | 25,010 captions | The paired image |
| Natural ImageNet val 50k | 1,000 class prompts | Any of the 50 images of that class |
| Controlled 50k | The same 25,010 COCO captions | The paired COCO image, among 5k COCO images and 45k ImageNet distractors |

The offline retrieval evaluators gather precomputed exact features for each shortlist. The search example and the timing benchmark actually reconstruct the selected streams. The example retains exact features for the lifetime of its `TokenIndex` instance.

## Prepare the models

Install the root requirements. The reference environment used Python 3.9, PyTorch 2.2.0, torchvision 0.17.0, CUDA 12.1 and an RTX 4090. Keep the OpenCLIP configuration as supplied (`ViT-B-32`, `pretrained="openai"`), including its activation configuration. Run the commands below from the repository root in the same shell.

```bash
ODP=$(python -c 'from archer.search import tokenizer_checkpoint; print(tokenizer_checkpoint())')
```

You can also set `ODP` to your own copy of the upstream `pytorch_model.bin`. Its SHA-256 is `92b13f7537f6838f870ec9ecd16cfd7f34d49c46a98fd9a0707c0d88fe615bcb`. [One-D-Piece-S-256 checkpoint](https://huggingface.co/turing-motors/One-D-Piece-S-256)

## COCO caption retrieval

Place the COCO 2017 train and validation JPEGs in `data/coco/train2017` and `data/coco/val2017`, and the Karpathy split file at `data/coco/dataset_coco.json`. The builder selects 5,000 train/restval images and 1,000 validation images with fixed seeds and keeps all 5,000 test images. The cache includes the endpoints and pre-pixel states used for the layer-selection experiment. Allow about 9 GB on disk. [COCO images](https://cocodataset.org/#download) · [Karpathy split and captions](https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip)

```bash
python scripts/build_coco_karpathy_token_archive_cache.py --checkpoint "$ODP"
python scripts/eval_coco_heads.py
```

The second command evaluates the included heads without fitting them. It writes `outputs/coco_heads.csv`. To train from scratch, run the following command on the same cache.

```bash
python scripts/eval_coco_karpathy_token_archive.py \
  --layers 3,5,7 --seeds 0,1,2 --top_m 50,100,200,500,1000 --contrastive_weight 0
```

Training uses cosine regression, selects a checkpoint by validation image-feature cosine, then selects a layer by validation caption R@1 at M=50. New head checkpoints and test metrics are written to `outputs/coco_main/`.

## Natural ImageNet class-text retrieval

Use the complete ILSVRC 2012 validation set in `data/imagenet/val/<WNID>/<image>`. The 1,000 synset directories must follow the standard ImageNet class ordering when sorted. Query i is “a photo of a {class}” using class i from torchvision's ImageNet metadata. Provide ImageNet locally under its dataset terms. [ImageNet](https://image-net.org/challenges/LSVRC/2012/)

```bash
python scripts/build_imagenet_token_archive_cache.py --imagenet_val data/imagenet/val --checkpoint "$ODP"
python scripts/build_imagenet_access.py --checkpoint "$ODP"
python scripts/eval_archer_imagenet_class_text.py
```

These commands build the gallery, project every stream with all six released heads, then rank and rerank. To use newly trained heads, pass `--head_dir outputs/coco_main` to the second command. The evaluator checks for 50,000 distinct image IDs, 50 examples of each class, and the same ordered gallery manifest for all access vectors. Results are written to `outputs/imagenet_class_text/`.

## First-result timing

Once both image caches exist, run the controlled 50k measurements on your hardware.

```bash
python scripts/benchmark_activation.py --checkpoint "$ODP" --gallery_size 50000 --top_m 1000
```

The clock starts with resident token tensors and a precomputed COCO query. Both routes materialize FP16 index vectors. At batch size 16, the paper measured 54.5 s from an already fitted head to the first reranked result, versus 344.3 s to build and search the full exact index. Including the one-time binding estimate gives 76.9 s. The script records local activation and startup phases separately. [Reference timings](../results/activation.csv)

## Numerical reproducibility

The release was checked with the paper's cached image streams. Regenerating all six natural ImageNet access matrices and re-encoding the class prompts on an RTX 4090 reproduced the per-seed and aggregate retrieval exports. On COCO the released heads reproduced every reported metric for ARCHER at M=200 and M=500 and the raw-token control at M=200. An additional raw-token run at M=500 differed by one caption at rank 10 for seed 1. Input image bytes, numerical precision, and ordering of tied scores can affect individual ranks when rebuilding an archive.
