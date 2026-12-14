# Label Desk: Uncertainty Herding, run in your browser

Live: https://rbc-borealis-demo.vercel.app

A person can only label so many handwritten digits. Which ones should they label first, so a
reader trained on them gets the most new digits right? This page runs RBC Borealis's
[Uncertainty Herding](https://arxiv.org/abs/2412.20644) (Bae, Sutherland and Oliveira, ICLR 2025)
in the browser against three other ways of picking, on real MNIST handwriting, and stages the
result on a sample cheque.

Built by Abdallah Safi as a personal project. RBC Borealis didn't ask for it and isn't involved.

## What's real

- **The method.** `src/lib/al.ts` is a TypeScript port of the selection step in
  [BorealisAI/uherding](https://github.com/BorealisAI/uherding) (`deep-al/pycls/al/uherding.py`,
  `herding.py`), the Margin baseline (`Sampling.py`) and the temperature search
  (`calibration/temperature_scaling.py`), with the README's settings for UHerding
  (`-a uherding_margin -s true -p true`: temperature scaling and adaptive radius) and
  `run_budget.sh`'s default radius of 1.0 for MaxHerding.
- **Same picks as their code.** `parity/check_parity.py` runs their own `Herding` and `UHerding`
  classes (commit 75299cd, PyTorch on CPU) on the inputs from `scripts/export-parity.ts`.
  MaxHerding's first 10 picks and UHerding's next 40 (rounds 2 to 5) came out identical, with
  the same temperature each round and the same radius to five decimals. Output in
  `parity/RESULT.txt`. Candidates go in a fixed order (`permute=False`; their default shuffles
  them, which only changes a pick on an exact tie). Their classifier is replaced by a stand-in that returns this port's
  logits, so the check covers selection and temperature search, not their network training.
- **The digits.** MNIST (LeCun, Cortes and Burges, CC BY-SA 3.0): 2,000 images from the
  training set are the unlabelled pile, 1,000 from the test set are what every reader is scored
  on. `scripts/prep-data.ts` picks them with a fixed seed.
- **Every score and every pick on the page** is computed in the visitor's browser on load (a Web Worker runs
  all four pickers from 10 to 200 labels). Random and Margin are averaged over 3 draws; the
  herding methods have no randomness. `npm run experiment` prints the same table in Node (3 draws, as on the page). The 83%
  PCA variance figure comes from `scripts/prep-data.ts` (`public/data/meta.json`).

## What's made up or smaller than the paper

- The cheque, payee and bank are made up. Nothing here is RBC data.
- Features are the top 50 PCA directions of the pool's pixels (83% of the variance), not the
  paper's self-supervised (SimCLR) features. The reader is a linear softmax classifier (150 full
  batch Adam steps), not the paper's network. Budgets run 10 to 200 in steps of 10 on a pile of
  2,000, not full CIFAR or ImageNet runs. So the counts are this setup's, not the paper's.

## Speed

Their loop builds an N x N matrix for every pick. The port keeps one row of coverage and scores
lazily: a point's score can only fall as coverage grows, so only the leader gets rescored, with
the same picks (`scripts/check-greedy.ts` checks this against the plain loop). The Gram matrix is
computed once and each round's kernel comes from it.

## Run it

```
npm install
npm run dev          # the page
npm test             # fast greedy == plain greedy
npm run experiment   # the four pickers, accuracy per budget, in Node
```

Rebuilding the data: download the four MNIST idx files, unzip them into a folder, then
`node scripts/prep-data.ts <folder>`.

## Licence

`src/lib/al.ts` adapts code from BorealisAI/uherding and is shared under the same licence, as is the rest of this repo:
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). MNIST is CC BY-SA 3.0.
