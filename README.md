# SAFE-Net

The Self-Adaptive Feature Enhancement Network (SAFE-Net) is a two-stage few-shot object detector. A weight-sharing Siamese backbone encodes the support and query images. Annotated support regions define the foreground class prototypes, and the query branch uses those prototypes to classify region proposals.

## Model architecture

| Component | Construction and settings |
| --- | --- |
| Shared backbone and feature pyramid | ImageNet-pretrained ResNet-101 provides four stages. A 1 × 1 convolution projects each stage to 256 channels. Images enter the backbone at 600 × 1000 pixels (height × width), giving feature maps of 150 × 250, 75 × 125, 38 × 63, and 19 × 32. |
| Cross-Scale Feature Decoupling Architecture (CSFDA) | Each level produces a sigmoid semantic mask and a structural residual. Adaptive average pooling reduces the structural map to a 7 × 7 grid. The semantic map supplies the queries, and the 49 pooled structural vectors serve as both keys and values. The module divides the query-key dot products by √256 and applies softmax over the 49 positions. A 1 × 1 convolution fuses the semantic mask with the aggregated structural features weighted by **α = 0.5**. |
| Omni-Dimensional Dynamic Coordinate Attention Collaborative Enhancement Module (ODCA-CEM) | Height and width descriptors use a channel reduction ratio of **32**. Each directional attention vector is pooled to **4** positions. A softmax router weights **4** base convolution kernels of size **3 × 3**, and the resulting convolution is applied with a residual connection. |
| Instance-Level Adaptive Semantic Aggregation and Boundary Reconstruction Mechanism (IASABRM) | Bilinear upsampling brings each coarse map to the adjacent fine map's spatial size. Projected dot-product attention aggregates coarse features within a fixed **3 × 3** window, and a learned sigmoid gate mixes the fine and aligned coarse features. The boundary head predicts binary box-edge maps during training, with a one-feature-pixel band on each side of each ground-truth box edge as the target. The weighted binary cross-entropy uses **β = 0.75** for positive cells, with **γ = 1.0** multiplying the boundary loss in the training objective. |
| Task-Aware Meta-Prototype Rectification Network (TMPRN) | Ground-truth support boxes are encoded with **7 × 7** RoIAlign, global average pooling, and L2 normalization. The normalized mean of each class's support embeddings forms a **256-dimensional** initial prototype. One gradient update on the support classification loss rectifies each prototype with **η = 0.1**, followed by L2 normalization. Support and query classification use temperature **τ = 0.1**. |
| Region proposal network and detection head | The RPN uses multi-scale anchors with positive and negative IoU thresholds of **0.70** and **0.30**. The RoI classifier uses temperature-scaled cosine similarity for each foreground class and a shared linear background score. The box regressor is class-agnostic. RoI classification uses cross-entropy, and box regression uses Smooth L1. |

Training minimizes the sum of the RPN classification and regression losses, the RoI classification and regression losses, and the weighted boundary loss. The outer update backpropagates through the support prototype update. During meta-testing, the shared network stays fixed, each task adapts its prototypes from the novel-class support boxes, and inference uses the detection branches.

## Training and evaluation configuration

| Setting | Value |
| --- | --- |
| Task size | 5 classes per task |
| Support shot counts | 1, 2, 3, 5, or 10 annotated instances per class |
| Query allocation | 10 query images per class, with disjoint support and query image IDs |
| Optimizer and schedule | SGD for 50,000 iterations with 8 query images per update and a fixed stopping point |
| Learning rate | 0.001 initially, 0.0001 at iteration 20,000, and 0.00001 at iteration 35,000 |
| Evaluation schedule | 5 independent seeds and 1,000 novel-class test tasks per seed for each shot setting |
| Hardware protocol | NVIDIA Tesla V100 for training and NVIDIA RTX 3090 for inference measurements |
| Inference measurement | FP32 with batch size 1, 100 warm-up passes and 1,000 timed passes after task adaptation, and GPU synchronization around each timed pass |

Meta-training and hyperparameter selection use separate base-class image sets. Meta-testing uses novel classes. Evaluation considers the classes assigned to each task.

| Dataset | Class split | Configuration |
| --- | --- | --- |
| FSOD-1k | Official split with 800 base and 200 novel classes | `configs/fsod.json` |
| COCO 2014 | TFA split with 60 base and 20 novel classes | `configs/coco.json` |
| PASCAL VOC 2007 + 2012 | Split 1 with 15 base and 5 novel classes | `configs/voc.json` |

All three benchmarks use COCO-style box evaluation. Mean AP averages IoU thresholds from 0.50 to 0.95 in steps of 0.05. The evaluator also computes AP50, AP75, AP by object size, AR at one and ten detections per image, and AR by object size at 100 detections per image. Object sizes follow the COCO area rules.

## Running the code

Run commands from the extracted package directory. Install the dependencies with `python -m pip install -r requirements.txt` and use PyTorch and TorchVision builds for the chosen device.

Set the image, annotation, and split paths in the selected JSON configuration. Dataset source links are in `safenet/data.py`. Supply the ImageNet ResNet-101 state dictionary through `model.backbone_weights`, or place the TorchVision ResNet-101 default checkpoint in the Torch cache. Run `python make_split.py --help` for the image-ID split utility.

```bash
python -m safenet.run train --config configs/fsod.json --variant F --shots 5 --device cuda --output runs/fsod-5shot/train
python -m safenet.run evaluate --config configs/fsod.json --variant F --shots 5 --device cuda --checkpoint runs/fsod-5shot/train/checkpoint.pt --output runs/fsod-5shot/test
```

Variant `F` enables the full model. Give each training, evaluation, or benchmark run a fresh output directory. Use `python -m safenet.run --help` for benchmark, evaluation, and summary options. Use `python experiments.py --help` for the shot study, cumulative ablation, prototype-update comparison, and hyperparameter sensitivity sweeps.

## Package files

| File | Purpose |
| --- | --- |
| `experiments.py` | Runs shot studies, cumulative ablations, prototype-update comparisons, and sensitivity sweeps, then aggregates scores across seeds. |
| `inspect_samples.py` | Checks external image and annotation samples and verifies that a saved support/query task can be loaded again. |
| `make_split.py` | Creates disjoint training and validation image-ID lists from a COCO-format annotation file. |
| `requirements.txt` | Declares the pinned Python package dependencies. |
| `safenet/__init__.py` | Marks the SAFE-Net implementation directory as a Python package. |
| `safenet/complexity.py` | Counts floating-point operations for a single query forward pass. |
| `safenet/config.py` | Defines model, solver, episode, and inference measurement defaults and applies configuration overrides. |
| `safenet/data.py` | Loads image annotations, defines the benchmark class splits, and constructs or reloads support/query tasks. |
| `safenet/detector.py` | Implements image preprocessing, support prototype updates, region proposals, and the detection head. |
| `safenet/features.py` | Implements shared backbone features, CSFDA, ODCA-CEM, semantic alignment, and box-boundary supervision. |
| `safenet/metrics.py` | Computes COCO-style AP and AR, aggregates episode and seed scores, and calculates paired statistics. |
| `safenet/run.py` | Provides the command-line entry points for training, evaluation, inference benchmarking, diagnostics, and summary generation. |
| `configs/coco.json` | Defines the COCO 2014 training, validation, and test input paths. |
| `configs/coco_diagnostic.json` | Defines the input paths and runtime settings for the small COCO pipeline check. |
| `configs/fsod.json` | Defines the FSOD-1k training, validation, and test input paths. |
| `configs/voc.json` | Defines the PASCAL VOC 2007 and 2012 input paths for Split 1. |
| `logs/diagnostic_training.jsonl` | Records training events for the COCO pipeline check. |
