# EmoOmni

Official-style research code for **Beyond Modality Collapse: Taming Guided
Modality Entropy for Omni-modal Emotion Reasoning**.

EmoOmni uses Qwen2.5-Omni-7B and a two-stage recipe:

1. **OmniCoT SFT** teaches structured reasoning with
   `[vision]`, `[audio]`, `[dialogue]`, and `[analysis]`.
2. **DyME-GRPO** dynamically calibrates modality use with uncertainty measured
   at guided-token decisions.

## Method

For modality `m` in vision and audio, DyME computes

```text
H_m = -sum_k p(t_m, k) log p(t_m, k)
u_m = p_m / H_m
w_m = u_m / sum_j u_j
R_mod = (1 - p*) (w_v H_v + w_a H_a)
R = R_fmt R_acc + alpha R_mod
```

The paper configuration uses `alpha=0.1`. The implementation is in
[emoomni/dyme.py](emoomni/dyme.py).

## Repository layout

```text
EmoOmni/
├── emoomni/dyme.py                    # Equations (2)--(9)
├── plugins/dyme_reward.py             # ms-swift reward plugin
├── patches/ms-swift-3.11.1-dyme.patch # minimal trainer extension
├── scripts/install_ms_swift.sh        # reproducible patched install
├── scripts/train_sft.sh
├── scripts/train_grpo.sh
├── tools/preflight.py
└── tests/
```

Model weights, datasets, generated traces, logs, and checkpoints are not
committed.

## Installation

The released patch targets exactly **ms-swift 3.11.1**.

```bash
git clone YOUR_EMOOMNI_REPOSITORY
cd EmoOmni

# Use the Python environment in which you want to train.
bash scripts/install_ms_swift.sh
pip install -r requirements.txt

cp .env.example .env
# Edit MODEL_PATH, SFT_DATASET, GRPO_DATASET, GPU IDs and Python paths.
```

The installer clones upstream ms-swift v3.11.1 into
`third_party/ms-swift`, applies the minimal DyME patch, and installs it in
editable mode. GRPO refuses to start if an unpatched or incompatible version is
active.

## Data

SFT expects OmniCoT examples containing the four guided tokens in order:

```json
{
  "messages": [
    {"from": "user", "value": "<video>\n<audio>\nInfer the emotion."},
    {
      "from": "assistant",
      "value": "<think>[vision] ... [audio] ... [dialogue] ... [analysis] ...</think><answer>happy</answer>"
    }
  ],
  "videos": ["/path/sample.mp4"],
  "audios": ["/path/sample.wav"]
}
```

GRPO additionally requires the ground-truth `solution`:

```json
{
  "messages": [{"from": "human", "value": "<video>\n<audio>\nInfer the emotion."}],
  "video": "/path/sample.mp4",
  "audio": ["/path/sample.wav"],
  "solution": "happy"
}
```

The paper uses approximately 4.4K MER 2023 OmniCoT examples for SFT and 17K
DFEW + MER 2025 examples for GRPO. Users must obtain the source datasets under
their respective licenses.

## Training

Validate paths and print commands without allocating a model:

```bash
DRY_RUN=1 bash scripts/train_sft.sh
DRY_RUN=1 bash scripts/train_grpo.sh
```

Run the two stages:

```bash
bash scripts/train_sft.sh

# Point MODEL_PATH in .env to the merged SFT checkpoint, then:
bash scripts/train_grpo.sh
```

Paper-aligned defaults:

| Setting | SFT | DyME-GRPO |
|---|---:|---:|
| Backbone | Qwen2.5-Omni-7B | SFT checkpoint |
| GPUs | 4 x A100 80GB | 4 x A100 80GB |
| LoRA rank / alpha | 8 / 32 | 8 / 32 |
| Learning rate | 1e-5 | 1e-5 |
| Global batch size | 32 | 32 |
| DyME alpha | - | 0.1 |

All values can be overridden in `.env`.

## Why ms-swift is patched

Upstream ms-swift already computes old-policy per-token log-probabilities and
can compute full-vocabulary Shannon entropy. The patch:

1. detects rewards that request token statistics;
2. computes entropy in the existing old-policy forward;
3. masks prompt/padding positions;
4. supplies compact token IDs, selected log-probabilities, and entropies to
   `dyme_reward`.

Full vocabulary logits are not retained or transferred between processes.
This is mathematically equivalent for Equations (4)--(8) and uses much less
memory.

For unambiguous alignment, the reward retokenizes each completion with the
active Qwen tokenizer and maps marker character spans through tokenizer offsets,
instead of relying on context-sensitive token subsequences or fixed offsets such as `i+2`.
Padding-free mode and dynamic sampling are rejected because they change the
sample/token alignment used by this release.

## Tests

```bash
python tests/test_dyme.py
python -m py_compile emoomni/dyme.py plugins/dyme_reward.py
bash -n scripts/*.sh
```

## Citation

```bibtex
@misc{zhao2026emoomni,
  title        = {Beyond Modality Collapse: Taming Guided Modality Entropy for Omni-modal Emotion Reasoning},
  author       = {Zhao, Xian and Hu, Rui and Zhang, Yuxiang and Qiu, Delai and Wang, Yining and Liu, Shengping and Yu, Jian and Sang, Jitao},
  year         = {2026},
  howpublished = {Manuscript},
  note         = {EmoOmni}
}
```

## License

EmoOmni is released under Apache-2.0. The ms-swift patch is a derivative of
Apache-2.0-licensed ms-swift; see [NOTICE](NOTICE).
