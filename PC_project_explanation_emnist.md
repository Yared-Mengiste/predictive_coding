# Predictive Coding on EMNIST-letters — Project Write-up

**Goal:** understand Predictive Coding (PC) by training a real image
classifier with it — no backprop, no autograd, just the predict → compare →
infer loop from first principles.

**Dataset:** EMNIST, `letters` split — 28×28 grayscale handwritten letters,
**26 classes (a-z)**, no digits at all. Same pixel format as plain MNIST
(1 channel, 784 values per image), but a different task and a different
number of classes — satisfies the "different class size than MNIST" rule
your trainer gave as a fallback. This document accompanies
`pc_emnist_letters.ipynb`, a cell-by-cell notebook version of the same
project.

---

## 1. The 20% of theory you need before the code makes sense

A normal network is one function: `label = f(image)`, trained by pushing
gradients backward through every layer.

A PC network is a **little disagreement between three things** that all
have to agree with each other:

```
y (label)  --predicts-->  h (hidden state)  --predicts-->  x (image)
```

- `y` predicts what `h` should look like: `h_hat = y @ W_y + b_h`
- `h` predicts what `x` should look like: `x_hat = h @ W_x + b_x`

Since nothing is perfect yet, there's always some error:

```
eps_h = h - h_hat      (is the hidden state consistent with the label?)
eps_x = x - x_hat      (is the image consistent with the hidden state?)
```

Squash both errors into one number — the **energy**:

```
E_PC = 0.5 * sum(eps_x**2) + 0.5 * sum(eps_h**2)
```

`E_PC` is small when the network's internal story is self-consistent, and
large when it isn't. Training is just: **make E_PC small.**

The trick that makes PC different from backprop: *both* `h` (and, if we
want to, `y`) can be treated as things to optimize, not just fixed outputs
of a forward pass. So there are two nested loops instead of one pass:

1. **Inference (inner loop):** freeze the weights, and take gradient-descent
   steps on `h` (and `y`, if it's unknown) until `E_PC` stops shrinking.
2. **Learning (outer loop):** once things have settled, take *one* small,
   purely local step on the weights.

That's the whole algorithm. Everything in the code below is just this,
applied twice — once during training (where `y` is known) and once during
testing (where `y` is the thing we're trying to recover).

---

## 2. The two gradients, worked out

Only two derivatives are needed, and both come straight from `E_PC`.

### Gradient w.r.t. `h` (used during both training and testing)

```
E_PC = 0.5||x - h@W_x - b_x||^2 + 0.5||h - y@W_y - b_h||^2
```

Differentiate w.r.t. `h`:

```
dE/dh = -(x - x_hat) @ W_x.T   +   (h - h_hat)
      = -eps_x @ W_x.T          +   eps_h
```

The code divides each term by the size of that layer (`INPUT_DIM` = 784
and `HIDDEN`) — this just keeps the two error signals on a comparable
scale regardless of layer width, so one term doesn't dominate purely
because it's a bigger vector:

```python
grad_h = -(eps_x @ W_x.t()) / INPUT_DIM + eps_h / HIDDEN
h = (h - H_LR * grad_h).clamp(-5, 5)
```

The `clamp` is just a numerical safety rail so `h` can't blow up during the
20–40 inference steps.

### Gradient w.r.t. `y` (used only at test time)

`y` only appears in the `eps_h` term, so:

```
dE/dy = -(h - h_hat) @ W_y.T = -eps_h @ W_y.T
```

```python
grad_y = -(eps_h @ W_y.t()) / HIDDEN
y = y - Y_LR * grad_y
```

### The weight update (outer loop, after `h` has settled)

Standard gradient descent on the same energy, but now with respect to the
weights instead of the activations — and because each weight only touches
its two neighboring layers, the update is completely local (no chain rule
reaching across layers):

```
dE/dW_x = -eps_x.T @ h    ->   W_x += lr * h.T @ eps_x
dE/dW_y = -eps_h.T @ y    ->   W_y += lr * y.T @ eps_h
```

which is exactly:

```python
W_x += W_LR * (h.t() @ eps_x) / x.size(0)
W_y += W_LR * (y.t() @ eps_h) / x.size(0)
```

(divided by batch size so the update magnitude doesn't depend on batch
size).

---

## 3. Code walkthrough (`pc_emnist_letters.ipynb`)

| Notebook section | What it does |
|---|---|
| Config | Hidden size 128 and inference loops of 20 (train) / 40 (test) steps — this is the lightest of the datasets tried so far (784-dim, 1 channel), so it trains quickly even on a CPU laptop. |
| Data | Loads EMNIST (`letters` split), rotates/flips the images to correct a known EMNIST storage quirk, flattens each 28×28 image to a 784-length vector, one-hot encodes the 26 labels (shifted from EMNIST's native 1-indexing to 0-indexed). |
| `W_x`, `b_x`, `W_y`, `b_h` | The only learnable parameters. `W_x` is hidden→image, `W_y` is label→hidden — note `W_y`'s first dimension is 26, the only structural change needed to handle a different class count. |
| `infer_step()` | One inner-loop update: compute both predictions, both errors, take one gradient step on `h`. This is Part 1's "Predict → Compare → Infer" cycle, as one function. |
| **Training loop** | For each batch: `y` and `x` are both known (clamped). Only `h` is free — run `infer_step` 20 times to let it settle, *then* do the one weight update. |
| **Test loop** | This is the new part. Here `y` is *unknown* — instead of one-hot encoding real labels, `y` starts as a flat, unopinionated guess (1/26 in every class). Both `h` and `y` are updated for 40 steps by descending the same `E_PC`. Whichever class `y` ends up closest to (`argmax`) is the network's prediction. |

The point of the test loop is the punchline of the whole exercise: **PC
doesn't need a separate "classification head" or a special forward pass.**
Classification is just inference with `y` unclamped instead of clamped —
the identical energy function and the identical update rule as training,
just applied to a different variable.

---

## 4. Why this counts as "training with PC" and not just autoencoding

The original reference script only ever trains with `y` known — it's
really learning a *generative* mapping (label → hidden → image), not a
classifier, so there's no obvious way to check "did it work" beyond
watching `E_PC` go down.

Adding the free-`y` test loop turns it into something checkable: run it on
held-out test images the model never saw, and see whether the recovered
label matches the true one. That's the actual "did the network learn
something" signal, and it's what the accuracy number at the end of the
script reports.

---

## 5. What to expect / how to run it

Upload `pc_emnist_letters.ipynb` to [Colab](https://colab.research.google.com)
(`File → Upload notebook`) and run cells top to bottom — torch/torchvision
are preinstalled there, and the CPU runtime is fine (no GPU needed, no
autograd graph). If running locally instead:

```bash
pip install torch torchvision jupyter
jupyter notebook pc_emnist_letters.ipynb
```

- First run downloads EMNIST automatically (needs internet access).
- 3 epochs on a CPU laptop should take a few minutes — this is the
  lightest dataset tried so far (784 values per image, 1 channel).
- `E_PC` printed each epoch should trend down — that's the training signal
  actually working, in place of a normal loss curve.
- The final test accuracy won't rival a backprop CNN (this is a single
  linear-ish hidden layer trained with a much weaker learning rule) — a
  reasonable target is somewhere in the 50–70% range (random guessing is
  ~3.8%, i.e. 1/26 classes). The point of the project isn't SOTA accuracy,
  it's demonstrating that a real classifier can be trained end-to-end with
  *zero* backward passes.

### Things worth experimenting with once it runs

- **`HIDDEN`**: bigger hidden layer = more capacity, slower inference.
- **`INFER_STEPS` / `TEST_INFER_STEPS`**: too few and `h`/`y` never settle;
  too many is wasted compute. Watch how `E_PC` plateaus.
- **`H_LR` / `Y_LR`**: too high and inference diverges (that's what the
  `clamp(-5, 5)` is protecting against); too low and it doesn't settle in
  time.
