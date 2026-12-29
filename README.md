# GLM-5.4 on Macs

[GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) (Z.AI's loop transformer) running at 4 bits on two 256 GB Mac Studios, with
chats of up to 300,000 tokens. Everything is open, and the point of this page is to get more people working on it.

| Two M5 Ultras, 256 GB each, Thunderbolt RDMA, 4 bits | |
|---|---|
| Reads a 12,049-token or a 39,266-token prompt | 1,074 tok/s |
| Reads a 136,459-token prompt (a build before the last change) | 983 tok/s |
| Reads 123,264 more tokens, up to 259,739 (a build before the last change) | 846 tok/s |
| Reads a 296,834-token prompt | 912 tok/s |
| Writes after a short prompt: edit of a file, thinking, Python, essay, story | 72, 59, 46, 41, 35 tok/s |
| Writes with 136,475 / 259,739 tokens held (a build before the last change) | 28 / 29 tok/s |
| Next turn of a chat, after a 2,500-token answer | first word in 0.6 s |
| New chat that shares 19,650 tokens of instructions with an old one | first word in 0.6 to 1.8 s, 19 s without reuse |
| Weights on each Mac | 203 GiB |

December 27 and 28, 2026. One run each, but four for writing after a short prompt. Greedy text can differ between runs.
Earlier on December 28 the same table said 787 tok/s for a short prompt and 634 for the longest. [ROADMAP.md](ROADMAP.md) says what changed.

## The pieces

| Piece | What it does | Where |
|---|---|---|
| `glm54_tp` | The model, its Metal kernels, both drafters and the tools that make a pack | add-on for [mlx-serve](https://github.com/ddalcu/mlx-serve), draft pull request [CommunityServe/plugins#147](https://github.com/CommunityServe/plugins/pull/147), code on [this branch](https://github.com/bradleypeters/plugins/tree/add-glm54_tp/plugins/glm54_tp) |
| Server patches | Two Macs keep a chat's prompt and answer for the next turn, without a second copy. On top of that, a new chat reuses the start it shares with an old one | draft pull requests [ddalcu/mlx-serve#2151](https://github.com/ddalcu/mlx-serve/pull/2151) and [ddalcu/mlx-serve#2159](https://github.com/ddalcu/mlx-serve/pull/2159), code of both on [this branch](https://github.com/bradleypeters/mlx-serve/tree/pr-tensor-prompt-marks) |
| Start script | Starts and stops the pair, with what we learned about the link | [scripts/start-pair.sh](scripts/start-pair.sh) |
| Weights | llama.cpp's Q4_K_M of GLM-5.4, repacked without quantizing again | made with `tools/from_gguf.py` and `tools/block_scales.py` in the add-on |

## What you need

- Two Macs with 256 GB each, M5 Ultra for these speeds, joined by a Thunderbolt cable with RDMA on.
- One Mac with 512 GB should hold the whole model. The add-on supports it, and as far as we know nobody has tried: please do, and say how it went.
- No such Mac? The kernels can be timed and improved on a few layers. See "Work on it with one Mac" in [ROADMAP.md](ROADMAP.md).

## How good are the answers

A small test on December 28, 2026, at 4 bits and full reasoning. We asked GLM-5.4 and DeepSeek V4.1 Flash (MXFP4), on the same two Macs, the same 40 questions.

- 14 tasks with a checkable answer, each asked twice: GLM got 26 of 28 fully right, DeepSeek 27. In coding it was 6 of 8 against 8 of 8. SQL and
  reasoning problems were all right for both. On questions about a 24,000-token log GLM got 6 of 6, DeepSeek 5.
- 26 writing and judgment tasks, compared blind and in both orders by two other models: GPT-6.3 Astra mostly preferred DeepSeek, Gemini mostly
  preferred GLM.

That is one answer for each writing task, AI judges only, and no work with tools. It doesn't compare the 4-bit version with the full model:
[that one is open](https://github.com/bradleypeters/glm54-mac/issues/6).

## Help wanted

Pick a job from the [open issues](https://github.com/bradleypeters/glm54-mac/issues). Most need one M5 Mac, not two. [ROADMAP.md](ROADMAP.md) has
the measurements behind them. Each one says how to tell that it worked, so people and coding agents can both take one. GLM-5.4 itself is welcome to try.

## Also on Macs

[TensorFold](https://github.com/ashhart/TensorFold/pull/11570) runs the 8-bit release on two 512 GB Macs. We have not compared the two. [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm/pull/3048) is
adding the model too.

## Credits

Z.AI for the model. Red Hat for the [DFlash 2 drafter](https://huggingface.co/RedHatAI/GLM-5.4-DFlash2). David Dalcu's
[mlx-serve](https://github.com/ddalcu/mlx-serve), which this runs on. [oMLX](https://github.com/jundot/omlx), whose M5 kernels ours
come from. Thomas Rosenstein's [two-Mac plugins](https://github.com/thoro/mlx-serve-plugins), which this one's split
follows. llama.cpp for the Q4_K format, and Xylolabs for the
[importance-matrix GGUF](https://huggingface.co/Xylolabs/GLM-5.4-GGUF). Apple's MLX.
[TensorFold](https://github.com/ashhart/TensorFold), whose way of splitting a round's attention over the GPU ours follows, and its
way of reading each expert once a round. cantkow on GitHub told us what to watch for in the second.

The code was written with Claude Opus 5.6 and reviewed by GPT-6.3 Astra and Gemini 4 Neon.

The text here is MIT licensed. GLM-5.4's weights have [their own license](https://huggingface.co/zai-org/GLM-5.4/blob/main/LICENSE), and so
does each project above.
