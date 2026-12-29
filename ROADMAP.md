# What is slow, and what should help

File names are in the add-on, [`glm54_tp`](https://github.com/bradleypeters/plugins/tree/add-glm54_tp/plugins/glm54_tp), unless an item says otherwise.

Measured on two M5 Ultras (256 GB, 80 GPU cores each) unless it says "estimate". A "visit" is one run of a layer: GLM-5.4's 78 layers make
106 visits, because 28 of them run twice. A "round" is one step of writing: a token and up to seven guesses, checked together.

## Writing (28 to 72 tok/s, 57 to 101 ms a round after a short prompt)

1. **Fuse the router for several rows.** `routerRows` makes a product for each row, about 800 launches a round.
   Estimate: 5 to 8 ms a round.
2. **Accept more guesses.** Another half token kept a round is worth as much as 15 ms. A drafter trained on what GLM-5.4 writes in
   agent work, or tree drafts, would show in `src/drafts.zig`'s counts.
3. **Time the sums between the Macs.** There are 212 a pass. 50 microseconds less on each is 10 ms a round.
4. **Copy longer runs from the text.** The add-on takes no copies from the chat while the block drafter is on, and a round stops at 8 rows. Estimate for
   edits of a file: from 61 to 80 to 89 tok/s, made before experts were read once a round.
   Edits now write at 72.
5. **Judge sampled guesses as a block.** Estimate: 3 to 8% at temperature 1, with the same distribution of answers.

TensorFold has a router kernel for 1 to 16 rows, for item 1. Links are in the [issues](https://github.com/bradleypeters/glm54-mac/issues).

Done on December 28: each expert is read once a round. Eight rows pick 64 experts, of which about 40 are different. The idea is TensorFold's.

| | 2 rows | 4 rows | 8 rows |
|---|---|---|---|
| Expert step, µs a visit, picks of real text | 237 to 193 | 395 to 311 | 673 to 547 |
| 8 real layers on one Mac, ms | 5.8 to 5.5 | 7.7 to 7.2 | 10.5 to 9.6 |

- On the whole model a round of the same size takes 6% less time (4 to 8%). Over eight kinds of text, four runs each, writing went from 40.1 to 42.9 tok/s.
- No gain from: four SIMD groups a threadgroup instead of two, two or four rows of the output in one SIMD group, scales unpacked once per 32 weights.
- The step reads at roughly 80% of the memory's speed up to four rows and 67% at eight. So there's some left at eight.

Also done: a round's attention uses the whole GPU. A row's 2,048 keys are shared among up to 17 threadgroups and the parts joined.
Eight rows through 8 real layers with 300,000 tokens held went from 13.9 to 11.7 ms, and a round of a long chat from 100 to 109 ms to about 86. That is
less than the 25 to 40% we guessed.

## Reading (846 to 1,074 tok/s)

1. **8-bit activations for a prompt's experts.** Someone measured 27% for Qwen3.8-27B on an M5 Ultra. Estimate here: 11 to 26%, if the experts take a
   quarter of a pass. Time that first. Answers change slightly, so it needs a quality test.
2. **Score tokens in 16 bits, with wider tiles.** Estimate: 5 to 7% at 260,000 tokens held.
3. **Carry the halves of a pass into the next layer.** They are joined after every layer now, and the GPU waits there. Estimate: 3%.
4. **Reserve the second Mac's cache at the start of a prompt.** It grows by 8,192 tokens at a time. With 2,048 rows a pass those passes took 4.38 s
   instead of 3.75. We haven't timed it with wide passes. This one is in mlx-serve (`cluster/distributed.zig`).
5. **Find out why the width of a pass changes the scores.** On six questions the first token's scores moved by 0.23 to 1.33 (natural log) between passes
   of 2,048 and 8,192 rows. In two of the six the first choice changed. That's more than the tests on a tiny model led us to expect.

Done on December 28, in tok/s on two Macs, one run each:

| Build | 12,049 tokens | 39,266 tokens |
|---|---|---|
| Before | 817 | 818 |
| Experts summed in place, and the token selector shared | 893 | 889 |
| 4,096 rows a pass instead of 2,048 | 965 | 969 |
| 8,192 rows a pass | 1,015 | 1,009 |
| Computing half a pass while the other half's sum travels | 1,043 | 1,039 |
| Next-token scores for a prompt's last row only | 1,074 | 1,074 |

- Every pass reads each layer's experts once, 2.6 GB on each Mac, so wide passes cost less a token. They fit only after we freed each layer's rows sooner.
- Halves read the experts twice. They lost 7% at 2,048 rows, were even at 4,096 and gained 3% at 8,192, so they start at 6,144. We had guessed 5 to 10%.
- Sharing the selector starts at 32,768 tokens held. At 136,459 tokens it took reading from 913 to 983 tok/s.

Also done: a new chat reuses the start it shares with an old one. The loop's second cycle keeps a window of 128 rows, so a saved chat could only be cut back
near its end. Now the server copies those windows every 2,048 tokens as it reads (further apart in long prompts), 38.6 MB each on each Mac, and resumes at the last
copy before the two chats part. This is in the server patch. A chat near 297,000 tokens saves its prompt but not its last answer: that was 79 MB over the budget.

Also done: scoring with DeepSeek-V4.1's layout from mlx-serve, and picks that read the scores once instead of up to four times. A
512-row pass with 306,000 tokens held went from 182 to 152 ms on 8 layers.

## Memory

1. **8-bit cached rows.** 93 KB a token on each Mac. Halving the latent rows would free about 11 GiB at 300,000 tokens.
2. **Split the selector's keys between the Macs**, with item 1 of Reading.

## Never tried

- The whole model on one 512 GB Mac.
- M3 Ultra and M4 Max. They take the plain MLX path for attention, which slows down past 60,000 tokens.
- A quality benchmark of this 4-bit pack against the full model.
- Images. The add-on is text only.
- Several chats at once.

## Work on it with one Mac

`tools/bench_pack.py` makes a pack of 8 real layers. `src/bench.zig` then times rounds and prompts on it without a second Mac:

- `GLM54_BENCH_ROWS=8`: a round of one to eight rows.
- `GLM54_BENCH_PROMPT=8192`: each pass of a prompt.
- `GLM54_BENCH_LONG=300000`: the same with that many tokens held.
- `GLM54_BENCH_FORMS=14000`: how far the rows are from the same steps in F32. Keep this near 1.2%.

A change is good when its number goes down, `GLM54_BENCH_FORMS` stays put and every test passes. That makes these fair tasks for a coding
agent too. If GLM-5.4 lands one, please say so in the pull request.
