# What is slow, and what should help

File names are in the add-on, [`glm54_tp`](https://github.com/bradleypeters/plugins/tree/add-glm54_tp/plugins/glm54_tp), unless an item says otherwise.

Measured on two M5 Ultras (256 GB, 80 GPU cores each) unless it says "estimate". A "visit" is one run of a layer: GLM-5.4's 78 layers make
106 visits, because 28 of them run twice. A "round" is one step of writing: a token and up to seven guesses, checked together.

## Writing (22 to 54 tok/s, about 100 ms a round in a long chat)

1. **Use the whole GPU for a round's attention.** `src/sparse.zig` launches one threadgroup a row, so a round of eight rows occupies
   8 of 80 cores. Splitting each row's 2,048 keys over 8 to 16 groups and joining the parts would fill it. Estimate: 25 to 40%
   faster writing in long chats. Done when: `GLM54_BENCH_LONG=300000` shows less than today's 13.9 ms for 8 rows.
2. **Read each expert once a round.** Eight rows pick 64 experts, of which 40 are different on average (579,169 windows of recorded
   text). `q4k_gateup.metal` and `q4k_down_rows.metal` read all 64. Grouping rows by expert would read 37% less.
   Done when: 8 rows with 64 tokens held take less than 9.5 ms.
3. **Fuse the router for several rows.** `routerRows` makes a product for each row, about 800 launches a round.
   Estimate: 5 to 8 ms a round.
4. **Accept more guesses.** Another half token kept a round is worth as much as 15 ms. A drafter trained on what GLM-5.4 writes in
   agent work, or tree drafts, would show in `src/drafts.zig`'s counts.
5. **Time the sums between the Macs.** There are 212 a pass. 50 microseconds less on each is 10 ms a round.

TensorFold has Metal kernels for items 1 and 2 on GLM-5.3-Flash, and a router kernel for 1 to 16 rows. Links are in the
[issues](https://github.com/bradleypeters/glm54-mac/issues).

## Reading (400 to 745 tok/s)

1. **Share the token selector.** Both Macs score every token held, on 21 layers. If each took half of the rows and they swapped the
   picks, a pass at 300,000 tokens would take about a fifth less time. Estimate: 503 to 632 tok/s
   there, made before December 28's faster scoring, so the gain is smaller now.
2. **Reserve the second Mac's cache at the start of a prompt.** It grows by 8,192 tokens at a time, and those passes take 4.38 s
   instead of 3.75. About 4% on long prompts. This one is in mlx-serve (`cluster/distributed.zig`).
3. **Sum the experts in place.** A prompt's expert outputs are put back in order, widened to F32 and then summed. One kernel that adds
   them where they belong saves two sorts and most of that traffic.

4. **Compute while the sums travel.** mlx-serve has `prefill_halves` for this (ddalcu/mlx-serve#1926, 18.5 to 20.5% on Llama 3.1 8B) and the
   plugin doesn't call it. Guess: 5 to 10% here.

Done on December 28: scoring with DeepSeek-V4.1's layout from mlx-serve, and picks that read the scores once instead of up to four times. A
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
