# Machine Unlearning

This project forgets 500 CIFAR-100 training images from a CIFAR-style ResNet-18 with WGAN-GP unlearning, then compares the original model, the unlearned model, and a retrain-from-scratch baseline. Membership is measured with a shadow-model attack. The reported operating point is **α = 0.4**.

## Method

1. Train `M_init` on 22,500 target images, a shadow model on a disjoint 18,000-image slice, and `M_retrain` on the retained target images.
2. Train a binary membership attack on sorted softmax posteriors from the shadow model.
3. Copy `M_init` into generator `G` and train it with WGAN-GP so forget-set posteriors look like nonmember posteriors, while a small retained subset keeps classification utility.
4. Evaluate `G` with the saved attack. Forget examples are labeled members and a 500-image official-test holdout is labeled nonmembers.

FNR is the fraction of forget examples the attack calls nonmembers:

```text
FNR = FN / (TP + FN)
```

A higher FNR means the attack treats more forget examples as unseen.

## Results at α = 0.4

Accuracy reduction is the relative drop from `M_init`. The other metrics keep their original units.

| Model | Test accuracy | FNR | Runtime |
| --- | ---: | ---: | ---: | 
| `M_init` | 62.68% | 0.360 | 43m 8.30s (Tesla T4) |
| `G` (α = 0.4) | 54.41% | 0.816 | 8m 7.50s (Apple MPS) |
| `M_retrain` | 60.95% | 0.666 | 42m 12.83s (Tesla T4) |

Accuracy reduction from `M_retrain` to `G`:

| Quantity | `M_retrain` | `G` (α = 0.4) | Reduction |
| --- | ---: | ---: | ---: |
| Official test accuracy | 60.95% | 54.41% | About 10% |

Reduction is `(original − unlearned) / original`.

At α = 0.4, the attack’s FNR rises from 0.360 to 0.816. The retrain baseline has FNR 0.666. Unlearning took 8m 7.50s; retraining the remaining data took 42m 12.83s. Those times were measured on different hardware, Apple MPS and a Tesla T4.

![FNR versus test accuracy across alpha values](docs/figures/phase8_fnr_vs_test_accuracy.png)

![Membership-inference confusion matrix for the unlearned model](docs/figures/phase7_mia_G.png)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Place the official CIFAR-100 Python batches at `train.zip` and `test.zip`.

## Layout

- `src/machine_unlearning/` — data loading, training, attack, and unlearning
- `tests/` — phase checks
- `artifacts/` — local splits, checkpoints, metrics, and figures (not committed)
