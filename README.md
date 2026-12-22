<div align="center">

# Smart-Insertion-V

**Photorealistic Video Insertion via a Closed-Loop Feedback Dual-Stream Framework**

Xiao Cao, Yansong Qu, Xiangzhen Chang, Wen Xiao, Jiakui Hu, Heyuan Li, Jialun Liu, Zhiyong Huang, Xuelong Li

SIGGRAPH Asia 2026

[![arXiv](https://img.shields.io/badge/arXiv-2605.23891-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.23891)
[![Stage-2 weights](https://img.shields.io/badge/Stage--2%20weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Massyzs/smart-insertion-v-stage2-open2)
[![Stage-1 weights](https://img.shields.io/badge/Stage--1%20weights-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Massyzs/smart-insertion-v-stage1)
[![Dataset](https://img.shields.io/badge/Dataset-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/Massyzs/smart-insertion-v-dataset)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[![New stage-2 checkpoint](https://img.shields.io/badge/%F0%9F%94%A5%20NEW-Stage--2%20ckpt%20trained%20on%20longer%20videos%20%28up%20to%20121%20frames%29-red?style=for-the-badge)](https://huggingface.co/Massyzs/smart-insertion-v-stage2-open2)

**🔥 We trained stage 2 again on longer videos (up to 121 frames) with more data built from open-source videos.
Welcome to try the [new stage-2 checkpoint](https://huggingface.co/Massyzs/smart-insertion-v-stage2-open2)!**

</div>

Official training and inference code for the paper
[Smart-Insertion-V: Photorealistic Video Insertion via a Closed-Loop Feedback Dual-Stream Framework](https://arxiv.org/abs/2605.23891)
(SIGGRAPH Asia 2026).

Smart-Insertion-V inserts the object shown in a reference image into a source video, following a text
instruction. It is built on the [Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) video
diffusion transformer and uses [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
as a vision-language guidance encoder next to the T5 text encoder.

This README covers, in order:

1. [Installation](#installation)
2. [Inference](#inference) with the released stage-2 weights
3. [Fine-tuning stage 2 from the stage-1 weights](#fine-tuning-stage-2-from-the-stage-1-weights)
4. [Stage 1: pre-training](#stage-1-pre-training-optional) (optional, the checkpoint is released)
5. [Citation](#citation)

## Released resources

| Resource | Link | Used for |
| --- | --- | --- |
| Paper | [arXiv:2605.23891](https://arxiv.org/abs/2605.23891) | Method and experiments |
| Stage-2 weights: final checkpoint, clips up to 121 frames | [Massyzs/smart-insertion-v-stage2-open2](https://huggingface.co/Massyzs/smart-insertion-v-stage2-open2) | Inference |
| Stage-1 (pre-training) weights | [Massyzs/smart-insertion-v-stage1](https://huggingface.co/Massyzs/smart-insertion-v-stage1) | Starting point of stage-2 fine-tuning |
| Smart-Insertion-V dataset | [Massyzs/smart-insertion-v-dataset](https://huggingface.co/datasets/Massyzs/smart-insertion-v-dataset) | Training data of stage 2 |

**Release policy.** Due to policy restrictions, the full fine-tuned (stage-2) model used in the paper is not
released. We release instead a stage-2 model trained on data quadruplets (`input_video`, `gt_video`, `ref_img`,
`gt_ref_img`) built from the public Smart-Insertion-V dataset, with clips of up to 121 frames
([Massyzs/smart-insertion-v-stage2-open2](https://huggingface.co/Massyzs/smart-insertion-v-stage2-open2)). It
performs comparably to the model used in the paper. We also release the stage-1 pre-training
checkpoint, which is the most compute-intensive part of training, together with the full training code and the
dataset, so that stage 2 can be reproduced from the stage-1 checkpoint.

## Installation

```bash
git clone https://github.com/massyzs/smart-insertion-v.git
cd smart-insertion-v
conda create -n smart-insertion-v python=3.10 -y
conda activate smart-insertion-v
pip install -r requirements.txt
```

Reference environment: Python 3.10, PyTorch 2.8, transformers 5.12, diffusers 0.39 and accelerate 1.14.
Qwen3-VL needs `transformers>=4.57`. Optional packages such as `flash-attn` are listed at the end of
`requirements.txt`.

All commands below are run from the repository root, and models and data are downloaded there.

## Inference

Inference takes a source video, a reference image of the object and a text instruction, and writes the edited
video. It needs three model directories and runs on a single GPU.

### 1. Download the models

```bash
hf download Massyzs/smart-insertion-v-stage2-open2 --local-dir smart-insertion-v-stage2-open2
hf download Wan-AI/Wan2.1-T2V-14B --local-dir Wan2.1-T2V-14B
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir Qwen3-VL-8B-Instruct
```

| Directory | What is used from it |
| --- | --- |
| `smart-insertion-v-stage2-open2` | The stage-2 transformer: `config.json` and `diffusion_pytorch_model.safetensors` (bf16, 28.9 GB) |
| `Wan2.1-T2V-14B` | The VAE (`Wan2.1_VAE.pth`), the T5 encoder (`models_t5_umt5-xxl-enc-bf16.pth`) and the tokenizer (`google/umt5-xxl`) |
| `Qwen3-VL-8B-Instruct` | The vision-language guidance encoder |

The transformer weights of the official Wan2.1-T2V-14B (about 57 GB) are not used by inference or by stage 2.
To skip them, add `--include "Wan2.1_VAE.pth" "models_t5_umt5-xxl-enc-bf16.pth" "google/*"` to the second
command.

Keep the directory names. The scripts recognize the models by their path: the Qwen path must contain
`Qwen3-VL`, and TeaCache is only enabled when the Wan path contains `Wan2.1-T2V-14B`.

### 2. Set the paths and the inputs

Edit the configuration block at the top of `scripts/wan2.1/inference.py`:

```python
# ==================== Model Paths ====================
qwen_encoder_path             = "Qwen3-VL-8B-Instruct"
transformer_path              = "smart-insertion-v-stage2-open2"
pretrained_model_name_or_path = "Wan2.1-T2V-14B"

# ==================== Video Insertion Inputs ====================
condition_video_paths = ["/path/to/source.mp4"]       # video to edit
reference_image_paths = ["/path/to/reference.png"]    # object to insert
instructions          = ["Insert the object from the reference image onto the table in the video."]
descriptions          = [""]                          # caption of the expected result, may be empty
```

- The four lists hold one entry per sample and must have the same length. Add entries to process several
  samples in one run.
- `instructions` are encoded by Qwen3-VL. `descriptions` are encoded by T5; an empty string falls back to the
  instruction.
- Relative paths are resolved against the current directory.

### 3. Run

```bash
python scripts/wan2.1/inference.py
```

Each sample gets its own folder under `./samples`, for example `./samples/00000001/`:

| File | Content |
| --- | --- |
| `output.mp4` | The edited video |
| `input.mp4`, `ref.png` | Copies of the inputs |
| `step_XX.png` | Intermediate estimates decoded by the feedback loop at denoising step `XX` |

Things to know:

- **Clip length and resolution.** The first 33 frames of each source video are edited at 832x480 and saved at
  16 fps. Shorter videos are padded by repeating the last frame. The frames and the reference
  image are resized to 832x480 without cropping. `stage2-open2` was also trained on 49-, 81- and 121-frame
  clips, so `video_length` in the configuration block can be raised to any of these values (more memory and time).
- **GPU.** The script uses GPU 0: `os.environ["CUDA_VISIBLE_DEVICES"] = "0"` at the top of the file overrides
  the environment variable, so edit that line to use another GPU.
- **Memory.** Qwen3-VL stays on the GPU during denoising for the feedback loop, next to the 14B transformer.
  The VAE and the T5 encoder are offloaded to the CPU when they are not in use (`low_vram = True`).
- **Defaults.** 50 denoising steps, guidance scale 6.5, seed 43, TeaCache enabled (`teacache_threshold = 0.10`).
  They are set in the same configuration block.

### Closed-loop feedback

During denoising, the image stream's one-step estimate of the clean result (x0) is decoded and fed back to
Qwen3-VL in place of the reference image. The new Qwen3-VL guidance and the x0 latent then replace the
conditions for the remaining steps. The denoising trajectory itself is not restarted.

The loop is controlled by the `Loop Config` block of the script:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `denoise_lower`, `denoise_upper` | 0.4, 0.95 | A denoising step is eligible when its sigma lies in this range (1 = pure noise, 0 = clean) |
| `qwen_reembed_interval` | 10 | An eligible step also needs an index that is a multiple of this value; `<= 0` disables the loop |
| `max_loop` | 4 | At most this many evenly spaced eligible steps re-encode with Qwen3-VL; `0` disables the feedback and only saves the intermediate estimates |

### Batch inference on several GPUs

`scripts/wan2.1/infer_trainset.py` runs the same flow from command-line arguments, so that several processes
can run side by side, one per GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/wan2.1/infer_trainset.py \
    --transformer_path smart-insertion-v-stage2-open2 \
    --pretrained_model_name_or_path Wan2.1-T2V-14B \
    --qwen_encoder_path Qwen3-VL-8B-Instruct \
    --samples_json samples.json \
    --save_path samples_batch \
    --shard 0 --num_shards 8
```

`--samples_json` is a list of samples with absolute paths: `name`, `kind` (`video` or `image`), `input_video`,
`ref_img`, `prompt`, `description` and optionally `gt_video` and `gt_ref_img`. A process handles the samples
whose position `i` in the list satisfies `i % num_shards == shard`. The script refuses to start when the GPU has
less free memory than `--min_free_gpu_gib` (default 60). The generation and feedback-loop parameters are
arguments with the defaults of `inference.py`.

## Fine-tuning stage 2 from the stage-1 weights

Stage 2 fine-tunes all transformer parameters for insertion, starting from the stage-1 checkpoint and training
on the Smart-Insertion-V dataset: AdamW at a learning rate of 1e-5, 33-frame clips at 832x480, bf16 mixed
precision and FSDP through `accelerate`.

With `scripts/wan2.1/finetune_fast.sh`, one full epoch of this recipe is 45,546 optimizer steps over 728,718
samples. The released [stage-2 weights](https://huggingface.co/Massyzs/smart-insertion-v-stage2-open2) were trained
from the same stage-1 weights and dataset with variable-length clips of up to 121 frames; their recipe is described
in the model card.

The steps are:

1. [Prepare the stage-1 model directory](#1-prepare-the-stage-1-model-directory)
2. [Download and extract the dataset](#2-download-and-extract-the-dataset)
3. [Build the frame-count cache](#3-build-the-frame-count-cache)
4. [Launch training](#4-launch-training)
5. [Run inference with your checkpoint](#5-run-inference-with-your-checkpoint)

### 1. Prepare the stage-1 model directory

Download the stage-1 weights and, if you have not done so for inference, the two base models:

```bash
hf download Massyzs/smart-insertion-v-stage1 --local-dir smart-insertion-v-stage1
hf download Wan-AI/Wan2.1-T2V-14B --local-dir Wan2.1-T2V-14B
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir Qwen3-VL-8B-Instruct
```

The training scripts expect a directory laid out like Wan2.1-T2V-14B that holds the stage-1 transformer. Build
it with symbolic links:

```bash
mkdir -p Wan2.1-T2V-14B-stage1
ln -s "$PWD"/Wan2.1-T2V-14B/{Wan2.1_VAE.pth,models_t5_umt5-xxl-enc-bf16.pth,google} Wan2.1-T2V-14B-stage1/
ln -s "$PWD"/smart-insertion-v-stage1/{config.json,diffusion_pytorch_model.safetensors} Wan2.1-T2V-14B-stage1/
```

`Wan2.1-T2V-14B-stage1` is the `MODEL_NAME` of the training scripts.

### 2. Download and extract the dataset

The dataset has three subsets:

| Subset | Archive size | Used by |
| --- | --- | --- |
| `video1/` | 371 GB | `finetune_fast.sh` and `finetune.sh` |
| `video2/` | 379 GB | `finetune_fast.sh` and `finetune.sh` |
| `image/` | 248 GB | `finetune_fast.sh` only, as single-frame samples |

The extracted files need about as much space again. Download and extract the subsets as described on the
[dataset card](https://huggingface.co/datasets/Massyzs/smart-insertion-v-dataset):

```bash
hf download Massyzs/smart-insertion-v-dataset --repo-type dataset --local-dir smart-insertion-v-dataset
cd smart-insertion-v-dataset
for n in $(ls */*.tar.part-0000 */*/*.tar.part-0000 2>/dev/null | sed 's#\.tar\.part-0000##'); do
    cat "$n".tar.part-* | tar -xf -
done
```

For `finetune.sh`, the two video subsets are enough: add `--include "video1/*" "video2/*"` to the download
command.

The training code resolves relative paths against the parent of the folder that holds the index file.
Move each index into an `info/` folder so that its paths resolve correctly:

```bash
for s in video1 video2 image; do
    if [ -f "$s/info.json" ]; then mkdir -p "$s/info" && mv "$s/info.json" "$s/info/"; fi
done
cd ..
```

Every sample has the keys `input_video`, `gt_video`, `ref_img`, `gt_ref_img`, `prompt` (the editing
instruction, encoded by Qwen3-VL) and `description` (the caption of the target video, encoded by T5).
`ref_img` is empty for a small number of samples; the stage-2 loaders skip them.

### 3. Build the frame-count cache

Stage 2 splits long clips into consecutive 33-frame segments using a frame-count cache. Build it once; it covers
the two video subsets only:

```bash
python scripts/wan2.1/probe_video_lengths.py \
    --ann_path smart-insertion-v-dataset/video1/info smart-insertion-v-dataset/video2/info \
    --output insertion_cache.json
```

### 4. Launch training

There are two launch scripts with the same recipe (initialization, optimizer, learning rate, gradient clipping,
resolution and frame count):

| | `scripts/wan2.1/finetune_fast.sh` | `scripts/wan2.1/finetune.sh` |
| --- | --- | --- |
| Trainer | `finetune_fast.py`, the faster trainer; used for the released stage-2 weights | `finetune.py`, the original trainer |
| Data | `video1`, `video2` and `image` | `video1` and `video2` |
| `OUTPUT` | Can be node-local | Must be on a filesystem shared by all nodes |
| Epochs set in the script | 1 | 10 |
| Checkpoints | Every 500 steps, the last 5 are kept | Every 50 steps, the last 30 are kept |

Both scripts are configured for 2 nodes with 8 GPUs each as an example. Before launching:

- Replace every `PATH/...` placeholder in the script with an absolute path. The scripts change into
  `scripts/wan2.1` before starting, so relative paths do not work.
- All nodes must see the models, the dataset and the frame-count cache at the same absolute paths.
- Set `NCCL_SOCKET_IFNAME` in the script to the network interface of your machines (the default is `eth0`).

Both scripts resume from the latest checkpoint automatically when they are started again.

#### `finetune_fast.sh`

Set these variables in the `Config` block of the script:

| Variable | Value |
| --- | --- |
| `NUM_NODES`, `GPUS_PER_NODE` | Your cluster |
| `MODEL_NAME` | Absolute path of `Wan2.1-T2V-14B-stage1` |
| `QWEN_MODEL_NAME` | Absolute path of `Qwen3-VL-8B-Instruct` |
| `DATASET` | Absolute path of `smart-insertion-v-dataset` (holds `video1/info`, `video2/info` and `image/info`) |
| `INSERTION_CACHE` | Absolute path of `insertion_cache.json` |
| `OUTPUT` | Where checkpoints, logs and TensorBoard events are written |

Then start the script on every node, node 0 first. The argument is the rank of the node:

```bash
MASTER_ADDR=<ip-of-node-0> bash scripts/wan2.1/finetune_fast.sh 0   # node 0
MASTER_ADDR=<ip-of-node-0> bash scripts/wan2.1/finetune_fast.sh 1   # node 1
```

Logs are written to `<OUTPUT>/logs/`. Details of this trainer:

- Data: the `image/` subset is used as well, as single-frame samples. Every global step holds samples of one
  kind (all clips or all single-frame images). The sample order is a fixed function of the seed and the epoch,
  so a resumed run continues at the exact data position. Clips are decoded in dataloader workers.
- Encoders: the frozen Qwen3-VL and T5 keep their weights on the GPU or in pinned host memory
  (`QWEN_PLACEMENT`, `T5_PLACEMENT`) instead of being moved between CPU and GPU in every step. On 80 GB GPUs,
  the default (Qwen3-VL resident, T5 swapped) peaks at about 64 to 66 GiB allocated; swapping both lowers the
  peak to about 50 GiB and adds about 1 s per step.
- Checkpoints: every rank writes its own file to `<OUTPUT>/checkpoint-N/` (model shards, optimizer state,
  RNG states), so `OUTPUT` can be node-local. A restart resumes from the newest checkpoint that is complete on
  every node. Node 0 also writes the consolidated weights, `diffusion_pytorch_model.safetensors` with
  `config.json`, which inference loads directly.
- Control files in `OUTPUT`, on any node: `touch STOP` saves and ends the run (start the script again to
  continue); `touch SAVE_NOW` writes an extra checkpoint while training continues.
- Speed: `FAST_MODEL=1` (the default) uses `videox_fun/models/wan_transformer3d_insertion_fast.py`, a copy of the
  model file with the same parameters and maths and fewer elementwise passes per block (about 15% less time in
  the transformer blocks; the results differ from the original file at the bf16 rounding level). `USE_FA3=1`
  uses FlashAttention-3, which has to be built from source; set `FA3_SITE` to the directory that holds
  `flash_attn_interface.py`.

#### `finetune.sh`

Set these variables in the script:

| Variable | Value |
| --- | --- |
| `WORLD_SIZE` | Number of nodes; every node uses 8 GPUs |
| `MODEL_NAME` | Absolute path of `Wan2.1-T2V-14B-stage1` |
| `QWEN_MODEL_NAME` | Absolute path of `Qwen3-VL-8B-Instruct` |
| `INSERT_DATASET_JSON_FOLDER` | Absolute paths of `smart-insertion-v-dataset/video1/info` and `smart-insertion-v-dataset/video2/info` |
| `INSERTION_CACHE` | Absolute path of `insertion_cache.json` |
| `OUTPUT` | Where checkpoints and logs are written, on a filesystem shared by all nodes (checkpoints are sharded across ranks) |

Then start the script on every node with the IP address of node 0:

```bash
# node 0
MASTER_ADDR=<ip-of-node-0> bash scripts/wan2.1/finetune.sh
# node 1
MASTER_ADDR=<ip-of-node-0> NODE_RANK=1 bash scripts/wan2.1/finetune.sh
```

Node 0 is detected automatically when its IP equals `MASTER_ADDR`; the other nodes need `NODE_RANK`.
`FORCE_RANK` overrides the detected rank.

### 5. Run inference with your checkpoint

Both trainers write `diffusion_pytorch_model.safetensors` to `<OUTPUT>/checkpoint-N/`. Set `transformer_path`
in `scripts/wan2.1/inference.py` to that directory and follow [Inference](#inference); the other two paths stay
the same.

- `finetune_fast.sh`: use the checkpoint directory on node 0. It already holds `config.json`.
- `finetune.sh`: copy `config.json` from the stage-1 weights into the checkpoint directory first:

  ```bash
  cp smart-insertion-v-stage1/config.json <OUTPUT>/checkpoint-N/
  ```

The stage-1 checkpoint itself loads without error in the inference script, but it is not trained for insertion.

## Stage 1: pre-training (optional)

The stage-1 checkpoint is released, so this stage can be skipped.

`scripts/wan2.1/pretrain.sh` trains a new MLP, `qwen_project_in`, that maps Qwen3-VL hidden states into the
transformer width, together with the `cross_attn` and `norm3` layers of every block. The projected Qwen tokens
are concatenated with the T5 text tokens as cross-attention context. Qwen3-VL sees the first frame of each clip.
The stage-1 training corpus is not released. To run stage 1, provide your own text-to-video data as JSON
files with `file_path` (absolute path), `text` and `dense_text`; the format is documented at the end of
`pretrain.sh`. The script is launched like `finetune.sh`.

## Repository layout

| Path | Content |
| --- | --- |
| `scripts/wan2.1/inference.py` | Closed-loop feedback inference on your own videos and reference images |
| `scripts/wan2.1/infer_trainset.py` | Inference on a list of samples, for example from the training index, one process per GPU |
| `scripts/wan2.1/finetune_fast.sh`, `finetune_fast.py` | Stage 2 with the faster trainer (also uses the image subset, node-local checkpoints) |
| `scripts/wan2.1/finetune.sh`, `finetune.py` | Stage 2 with the original trainer |
| `scripts/wan2.1/probe_video_lengths.py` | Builds the frame-count cache required by stage 2 |
| `scripts/wan2.1/pretrain.sh`, `pretrain.py` | Stage 1: connects Qwen3-VL to Wan2.1-T2V-14B |
| `scripts/wan2.1/qwen_encoder.py` | Qwen3-VL guidance encoder |
| `videox_fun/data/dataset_insertion_fast.py` | Dataset and step sampler of the faster trainer |
| `videox_fun/models/wan_transformer3d_insertion_fast.py` | Faster, numerically equivalent copy of the stage-2 transformer file |
| `videox_fun/` | Models, pipelines, datasets and utilities |
| `config/wan2.1/wan_civitai.yaml` | Model config shared by all scripts |

## Citation

If you find this work useful, please cite:

```bibtex
@article{cao2026smartinsertionv,
  title   = {Smart-Insertion-V: Photorealistic Video Insertion via a Closed-Loop Feedback Dual-Stream Framework},
  author  = {Cao, Xiao and Qu, Yansong and Chang, Xiangzhen and Xiao, Wen and Hu, Jiakui and Li, Heyuan and Liu, Jialun and Huang, Zhiyong and Li, Xuelong},
  journal = {arXiv preprint arXiv:2605.23891},
  year    = {2026}
}
```

## Acknowledgements

This code builds on [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun),
[Wan2.1](https://github.com/Wan-Video/Wan2.1) and [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL).

## License

Original code of this project is released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
Third-party code (VideoX-Fun, Wan2.1, Qwen3-VL) keeps its original [Apache-2.0](LICENSE-APACHE-2.0) license; see [NOTICE](NOTICE).
