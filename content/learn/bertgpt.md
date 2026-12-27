BERT and GPT split the original Transformer in half: BERT reads left and right context to understand text, while GPT reads only past tokens to generate the next token. Exam questions mostly ask you to judge true-or-false options that swap one property between BERT and GPT, training and inference, or fine-tuning and prompting.

:::pre You need
- Vectors, dot products, logs, softmax, and big-O growth from [the maths page](learn-foundations.html).
- Self-attention and Transformer blocks from [the attention page](learn-attention.html) and [the transformer page](learn-transformer.html).
- Subword tokenization (splitting rare words into reusable pieces) from [the tokenizers page](learn-tokenizers.html).
- Pre-training learns from unlabeled text first; downstream adaptation reuses those weights for a specific task.
:::

## What gets asked

Counts cover the 7 end-term papers from May 2025 to May 2026.

| Pattern | Papers | Total marks | Per part |
| :--- | :--- | :--- | :--- |
| BERT inputs, preprocessing, NSP | 5 of 7 | 13 | 2 to 3 |
| Task heads and setup | 3 of 7 | 8 | 2 |
| Causal LM and teacher forcing | 2 of 7 | 7 | 1 to 3 |
| Zero-shot prompting | 1 of 7 | 3 | 3 |
| BERT versus GPT structure | 1 of 7 | 3 | 3 |
| Fine-tuning versus prompting | 1 of 7 | 3 | 3 |

Two 2024 papers also asked GPT acronym and GPT-3 facts; a May 2026 quiz tested GPT decoder sublayers. Both are summarized below.

## BERT versus GPT at a glance

BERT is an encoder-only model for understanding; GPT is a decoder-only model for left-to-right generation.

| Property | BERT | GPT |
| :--- | :--- | :--- |
| Full name | Bidirectional Encoder Representations from Transformers | Generative Pre-trained Transformer |
| Architecture | Encoder-only | Decoder-only (no cross-attention) |
| Family | Autoencoding | Autoregressive |
| Attention | Bidirectional (left and right) | Causal (past and current only) |
| Objective | MLM + NSP | CLM (next-token prediction) |
| Tokenizer | WordPiece (`30,000`) | BPE (`40,478` in GPT-1) |
| Positions | Learned ($T_{\text{max}} = 512$) | Learned (`512` GPT-1, `2048` GPT-3) |
| Pair boundary | `[SEP]` + $E_A$, $E_B$ | `Delim` (&#36;) in GPT-1 |
| Readout | First token `[CLS]` | Final token `<e>` |

**Decoder block and GPT-3 facts.** A GPT block keeps only causal masked multi-head self-attention, a position-wise FFN, and Add & Norm around both (no cross-attention, no RNN). **GPT-3 (175B)** is decoder-only, uses learned absolute positions up to `2048`, and trains on a composite dataset (Common Crawl, WebText2, Books1, Books2, Wikipedia).

<figure><svg viewBox="0 0 700 285" role="img" aria-label="BERT bidirectional encoder compared with GPT-1 causal decoder">
  <rect x="12" y="14" width="330" height="257" rx="10" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
  <text x="177" y="42" text-anchor="middle" fill="#86c5ff" font-family="sans-serif" font-size="16" font-weight="bold">BERT (encoder, bidirectional)</text>
  <rect x="28" y="60" width="128" height="32" rx="6" fill="#253547" stroke="#86c5ff" stroke-width="1.5"/>
  <text x="92" y="81" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Task head</text>
  <line x1="57" y1="120" x2="57" y2="98" stroke="#86c5ff" stroke-width="2"/>
  <polygon points="57,93 52,102 62,102" fill="#86c5ff"/>
  <text x="236" y="81" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">reads [CLS]</text>
  <rect x="28" y="122" width="58" height="34" rx="5" fill="#253547" stroke="#86c5ff" stroke-width="1.5"/>
  <text x="57" y="144" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">[CLS]</text>
  <rect x="92" y="122" width="52" height="34" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.5"/>
  <text x="118" y="144" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">A</text>
  <rect x="150" y="122" width="58" height="34" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.5"/>
  <text x="179" y="144" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">[SEP]</text>
  <rect x="214" y="122" width="52" height="34" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.5"/>
  <text x="240" y="144" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">B</text>
  <rect x="272" y="122" width="58" height="34" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.5"/>
  <text x="301" y="144" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">[SEP]</text>
  <line x1="28" y1="170" x2="208" y2="170" stroke="#86c5ff" stroke-width="3"/>
  <text x="118" y="191" text-anchor="middle" fill="#86c5ff" font-family="sans-serif" font-size="15">seg E_A</text>
  <line x1="214" y1="170" x2="330" y2="170" stroke="#f2c57c" stroke-width="3"/>
  <text x="272" y="191" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">seg E_B</text>
  <line x1="57" y1="214" x2="301" y2="214" stroke="#86c5ff" stroke-width="2"/>
  <polygon points="57,214 66,209 66,219" fill="#86c5ff"/>
  <polygon points="301,214 292,209 292,219" fill="#86c5ff"/>
  <text x="177" y="238" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Full attention: left and right</text>
  <text x="177" y="259" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">Pre-training: MLM + NSP</text>
  <rect x="358" y="14" width="330" height="257" rx="10" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
  <text x="523" y="42" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="16" font-weight="bold">GPT-1 (decoder, causal)</text>
  <text x="454" y="81" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">reads final token</text>
  <rect x="546" y="60" width="126" height="32" rx="6" fill="#3a2f1d" stroke="#f2c57c" stroke-width="1.5"/>
  <text x="609" y="81" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Task head</text>
  <line x1="647" y1="120" x2="647" y2="98" stroke="#f2c57c" stroke-width="2"/>
  <polygon points="647,93 642,102 652,102" fill="#f2c57c"/>
  <rect x="374" y="122" width="52" height="34" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.5"/>
  <text x="400" y="144" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">&lt;s&gt;</text>
  <rect x="434" y="122" width="56" height="34" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.5"/>
  <text x="462" y="144" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">A</text>
  <rect x="498" y="122" width="52" height="34" rx="5" fill="#16202a" stroke="#8b99a9" stroke-width="1.5"/>
  <text x="524" y="144" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">&#36;</text>
  <rect x="558" y="122" width="56" height="34" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.5"/>
  <text x="586" y="144" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">B</text>
  <rect x="622" y="122" width="50" height="34" rx="5" fill="#3a2f1d" stroke="#f2c57c" stroke-width="1.5"/>
  <text x="647" y="144" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">&lt;e&gt;</text>
  <text x="524" y="176" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">Delim (&#36;) splits pair</text>
  <text x="524" y="196" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">no segment embeddings</text>
  <line x1="400" y1="214" x2="647" y2="214" stroke="#f2c57c" stroke-width="2"/>
  <polygon points="647,214 638,209 638,219" fill="#f2c57c"/>
  <text x="523" y="238" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Causal attention: left only</text>
  <text x="523" y="259" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">Pre-training: CLM (no cross-attn)</text>
</svg><figcaption>BERT reads both sides and sends <code>[CLS]</code> to the task head; GPT-1 reads only left context and sends the final token (<code>&lt;e&gt;</code>) to the task head.</figcaption></figure>

Standard GPT cannot run BERT's Masked Language Modeling (MLM) because its causal mask sets future attention scores to $-\infty$, blocking right-side context from reaching the masked position. GPT also uses positional embeddings and GELU activations like BERT, so the causal mask is the real structural blocker.

{{pyq:6406532136799}}

## BERT inputs, preprocessing, and NSP

Every option on BERT inputs flips one rule from this table.

| Check | True for BERT | False trap |
| :--- | :--- | :--- |
| Tokenizer | WordPiece (`30,000`) | BPE or SentencePiece |
| Case | Lowercased (uncased model) | Only cased models |
| Punctuation | Kept as tokens | Stripping all punctuation |
| Max length | `512` tokens | Longer than `512` |
| Corpus order | Contiguous documents | Shuffled sentences |
| Boundaries | `[CLS]` start; `[SEP]` split/end | `[MASK]` between sentences |
| Embeddings | `Token + Position + Segment` | No position for NSP |
| Single sentence | All tokens get $E_A$ | Disabled or split in half |
| NSP `NotNext` | Random sentence (`50%`) | Preceding sentence (SOP) |

At every position $i$, BERT sums three learned vectors of dimension $d_{\text{model}}$:

$$\text{input}_i = E_{\text{token}}(w_i) + E_{\text{pos}}(i) + E_{\text{seg}}(s_i)$$

Here $E_{\text{token}}(w_i)$ encodes the WordPiece token, $E_{\text{pos}}(i)$ encodes index $i$, and $E_{\text{seg}}(s_i) \in \{E_A, E_B\}$ marks the sentence.

**Worked embedding sum.** Suppose $E_{\text{token}} = [0.4, -0.2, 0.5]$, $E_{\text{pos}} = [0.1, 0.3, -0.1]$, $E_A = [0.2, 0.0, -0.2]$, and $E_B = [-0.2, 0.1, 0.3]$:

- In sentence A: $[0.7, 0.1, 0.2]$.
- In sentence B: $[0.3, 0.2, 0.7]$.

Same token and index yield different vectors because $E_{\text{seg}}$ switches from $E_A$ to $E_B$.

**MLM masking split.** BERT selects `15%` of tokens: `80%` become `[MASK]`, `10%` become random tokens, and `10%` stay unchanged. For `200` tokens: $200 \times 0.15 = 30$ selected (`24` masked, `3` random, `3` unchanged). Keeping `10%` unchanged does not save compute (loss covers all `30`), but reduces the mismatch between pre-training (`[MASK]` present) and fine-tuning (`[MASK]` absent).

**Tokenizer split.** BERT = WordPiece, GPT = BPE, T5 = SentencePiece.

{{pyq:6406532124838}}

## Causal language modeling, masking, and teacher forcing

Causal Language Modeling (CLM) factorizes a token sequence $\mathbf{x} = (x_1, \dots, x_T)$ from left to right using the chain rule of probability (which always holds without assuming independence). The training objective maximizes total log-likelihood:

$$\mathcal{L}(\theta) = \sum_{t=1}^{T-1} \log P(x_{t+1} \mid x_1, \dots, x_t; \theta)$$

Here $\theta$ holds the model parameters, $x_{t+1}$ is the target token, and $(x_1, \dots, x_t)$ is the ground-truth prefix.

**Counting targets per batch.** Without a beginning-of-sequence (BOS) token, a sequence of $T$ tokens produces $T - 1$ prediction pairs: $x_1 \to x_2$ up to $(x_1, \dots, x_{T-1}) \to x_T$. For batch size $B = 16$ and length $T = 512$ with no BOS token:

$$B \times (T - 1) = 16 \times 511 = 8176\text{ targets}$$

If a start token such as `<s>` is prepended before $T$ real tokens, there are $B \times T = 16 \times 512 = 8192$ targets instead.

### Causal masking in attention scores

The masked self-attention layer enforces left-to-right causality by adding a mask matrix $M$ to the scaled dot-product score matrix $A = QK^\top / \sqrt{d_k}$ **before** softmax, where $M_{i,j} = 0$ for $j \le i$ and $M_{i,j} = -\infty$ for $j > i$:

$$Z = \operatorname{softmax}(A + M)V$$

Since $e^{-\infty} = 0$, every future position $j > i$ receives exact attention weight $0$, and the remaining visible weights renormalize to sum to $1$.

**Worked masking example.** At position $i = 2$ (0-indexed: positions `0, 1, 2` visible, position `3` in the future), suppose the raw attention scores are $[1.5, 0.5, 2.0, 4.0]$. Notice that future position `3` has the largest raw score.

- **Without the mask:** $\exp([1.5, 0.5, 2.0, 4.0]) = [4.4817, 1.6487, 7.3891, 54.5982]$. Softmax gives position `3` a weight of $54.5982 / 68.1177 = 0.8015$ (massive future leak).
- **With** $M = [0, 0, 0, -\infty]$: masked scores are $[1.5, 0.5, 2.0, -\infty]$. Exponentials are $[4.4817, 1.6487, 7.3891, 0]$, summing to $13.5195$.
- **Masked weights:** $[4.4817 / 13.5195,\; 1.6487 / 13.5195,\; 7.3891 / 13.5195,\; 0] = [0.3315, 0.1220, 0.5465, 0.0000]$, summing to $1.0000$.

Masking is applied to the scores before softmax, never to the value vectors $V$. Causal masking also does **not** make training linear in sequence length: for $T = 6$, the lower triangle holds $T(T+1)/2 = 21$ entries out of $36$, so training remains quadratic, $O(T^2 d)$.

### Teacher forcing versus free-running inference

| Property | Training (teacher forcing) | Inference (free-running) |
| :--- | :--- | :--- |
| Past tokens fed in | True dataset tokens $(x_1, \dots, x_t)$ | Model's own predictions $(\hat{x}_1, \dots, \hat{x}_t)$ |
| Ground truth available | Yes | No (target text does not exist yet) |
| Execution | Parallel across all $T - 1$ steps | Sequential, one token at a time |
| Error behavior | Early mistake does not enter later steps | One mistake feeds into all later steps |
| Main failure mode | Cannot leak future thanks to causal mask | Exposure bias (train-test mismatch) |

The word "teacher" in teacher forcing refers to the known target sequence in the training data, not a second, larger neural network (that would be knowledge distillation).

<figure><svg viewBox="0 0 700 288" role="img" aria-label="Teacher forcing during training compared with free-running generation during inference">
  <rect x="12" y="12" width="676" height="122" rx="10" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
  <text x="28" y="38" fill="#86c5ff" font-family="sans-serif" font-size="16" font-weight="bold">Training: teacher forcing (one parallel pass)</text>
  <text x="415" y="38" fill="#b4c0cd" font-family="sans-serif" font-size="15">true prefix fed at every step</text>
  <text x="30" y="72" fill="#b4c0cd" font-family="sans-serif" font-size="15">Target:</text>
  <text x="30" y="113" fill="#b4c0cd" font-family="sans-serif" font-size="15">Input:</text>
  <rect x="120" y="92" width="110" height="31" rx="6" fill="#253547" stroke="#86c5ff" stroke-width="1.5"/>
  <text x="175" y="113" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">I</text>
  <rect x="275" y="92" width="110" height="31" rx="6" fill="#253547" stroke="#86c5ff" stroke-width="1.5"/>
  <text x="330" y="113" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">like</text>
  <rect x="430" y="92" width="110" height="31" rx="6" fill="#253547" stroke="#86c5ff" stroke-width="1.5"/>
  <text x="485" y="113" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">hot</text>
  <line x1="175" y1="91" x2="175" y2="81" stroke="#86c5ff" stroke-width="2"/>
  <polygon points="175,77 170,84 180,84" fill="#86c5ff"/>
  <line x1="330" y1="91" x2="330" y2="81" stroke="#86c5ff" stroke-width="2"/>
  <polygon points="330,77 325,84 335,84" fill="#86c5ff"/>
  <line x1="485" y1="91" x2="485" y2="81" stroke="#86c5ff" stroke-width="2"/>
  <polygon points="485,77 480,84 490,84" fill="#86c5ff"/>
  <rect x="120" y="48" width="110" height="27" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.2"/>
  <text x="175" y="67" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">like</text>
  <rect x="275" y="48" width="110" height="27" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.2"/>
  <text x="330" y="67" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">hot</text>
  <rect x="430" y="48" width="110" height="27" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.2"/>
  <text x="485" y="67" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">tea</text>
  <text x="615" y="79" text-anchor="middle" fill="#86c5ff" font-family="sans-serif" font-size="15">causal mask</text>
  <text x="615" y="99" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">blocks future</text>
  <rect x="12" y="148" width="676" height="128" rx="10" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
  <text x="28" y="174" fill="#f2c57c" font-family="sans-serif" font-size="16" font-weight="bold">Inference: free-running (sequential)</text>
  <text x="415" y="174" fill="#b4c0cd" font-family="sans-serif" font-size="15">own guess fed back each step</text>
  <text x="30" y="211" fill="#b4c0cd" font-family="sans-serif" font-size="15">Output:</text>
  <text x="30" y="252" fill="#b4c0cd" font-family="sans-serif" font-size="15">Input:</text>
  <rect x="120" y="231" width="110" height="31" rx="6" fill="#253547" stroke="#86c5ff" stroke-width="1.5"/>
  <text x="175" y="252" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">I</text>
  <rect x="120" y="187" width="110" height="27" rx="5" fill="#16202a" stroke="#425164" stroke-width="1.2"/>
  <text x="175" y="206" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">like</text>
  <line x1="175" y1="230" x2="175" y2="220" stroke="#8b99a9" stroke-width="2"/>
  <polygon points="175,216 170,223 180,223" fill="#8b99a9"/>
  <path d="M 230 200 L 252 200 L 252 246 L 270 246" fill="none" stroke="#8b99a9" stroke-width="2"/>
  <polygon points="274,246 266,241 266,251" fill="#8b99a9"/>
  <rect x="275" y="231" width="110" height="31" rx="6" fill="#253547" stroke="#425164" stroke-width="1.5"/>
  <text x="330" y="252" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">like</text>
  <rect x="275" y="187" width="110" height="27" rx="5" fill="#3a2f1d" stroke="#f2c57c" stroke-width="1.5"/>
  <text x="330" y="206" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">cold (err)</text>
  <line x1="330" y1="230" x2="330" y2="220" stroke="#f2c57c" stroke-width="2"/>
  <polygon points="330,216 325,223 335,223" fill="#f2c57c"/>
  <path d="M 385 200 L 407 200 L 407 246 L 425 246" fill="none" stroke="#f2c57c" stroke-width="2"/>
  <polygon points="429,246 421,241 421,251" fill="#f2c57c"/>
  <rect x="430" y="231" width="110" height="31" rx="6" fill="#3a2f1d" stroke="#f2c57c" stroke-width="1.5"/>
  <text x="485" y="252" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">cold</text>
  <rect x="430" y="187" width="110" height="27" rx="5" fill="#3a2f1d" stroke="#f2c57c" stroke-width="1.5"/>
  <text x="485" y="206" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">ice (drift)</text>
  <line x1="485" y1="230" x2="485" y2="220" stroke="#f2c57c" stroke-width="2"/>
  <polygon points="485,216 480,223 490,223" fill="#f2c57c"/>
  <text x="615" y="216" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">exposure bias</text>
  <text x="615" y="236" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">errors snowball</text>
</svg><figcaption>Training feeds the true dataset tokens in parallel; inference feeds the model's own predictions back sequentially, so early mistakes compound.</figcaption></figure>

{{pyq:6406531859522}}

## Task heads, feature extraction, and input templates

Once a backbone is pre-trained, exam questions test three separate choices: whether the backbone weights stay **frozen** or get **updated**, **which token vector** feeds the linear head, and **which activation** follows that linear layer.

| Task | Input | Readout | Activation |
| :--- | :--- | :--- | :--- |
| Single-label ($K$ classes) | `[CLS] text [SEP]` | `[CLS]` | Softmax |
| Multi-label ($K$ topics) | `[CLS] text [SEP]` | `[CLS]` | Sigmoid per label |
| NER | `[CLS] text [SEP]` | Every $h_i$ | Softmax over BIO tags |
| Multiple-Choice QA | `[CLS]` $Q$ `[SEP]` $\text{Choice}_n$ `[SEP]` | Each `[CLS]` | Logit + softmax |
| Entailment (GPT-1) | `<s>` Premise &#36; Hypothesis `<e>` | Final `<e>` | Softmax |

- **Feature-based versus fine-tuning:** Feature-based **freezes** pretrained weights and trains only the head. Fine-tuning **updates** pretrained weights (plus head) via backpropagation.
- **Readout tokens:** BERT reads `[CLS]` (bidirectional sees all tokens). GPT reads `<e>` (`Extract`; causal means only the last token sees all prior tokens), while `Delim` (&#36;) splits premise and hypothesis.

### Softmax versus sigmoid

For logits $z = [2.0, 1.0, 0.0]$, $\exp(z) = [7.3891, 2.7183, 1.0000]$ (sum $11.1073$):

- **Softmax** (single-label): $[0.6652, 0.2447, 0.0900]$, sums to $1.0000$.
- **Sigmoid** (multi-label): $1/(1+e^{-z_k}) = [0.8808, 0.7311, 0.5000]$, independent per label (sum $2.1119$), trained with binary cross-entropy.

Extracting disease spans from clinical notes requires fine-tuning for **NER** (token-level BIO tags), not MLM or NSP.

{{pyq:6406532136801}}

## Fine-tuning versus prompting

Adapting a GPT-style model follows two opposite routes: updating weights on labeled examples (fine-tuning) or leaving weights completely fixed and steering output with text (zero-shot prompting).

| Dimension | Supervised fine-tuning | Zero-shot prompting |
| :--- | :--- | :--- |
| Pretrained weights | Updated via backpropagation | Frozen (zero gradient updates) |
| Labeled task data | Required | Not required |
| Output layer | New task-specific head (e.g., linear classifier) | Existing language-modeling head generates text |
| Checkpoints stored for $5$ tasks | $5$ separate task checkpoints | $1$ shared checkpoint |
| Accuracy with abundant labels | Usually higher | Usually lower |
| Accuracy with zero labels | Cannot run | Works directly via prompt |

**Concrete contrast.** Suppose you need to run `5` classification tasks: spam, sentiment, tone, topic, and urgency. Fine-tuning with `20,000` labeled examples per task trains `5` separate model checkpoints and attaches a linear classification head to each; when labeled data is abundant, optimizing directly on the task beats prompting. Zero-shot prompting keeps `1` frozen checkpoint, needs `0` labeled examples, and switches tasks purely by changing the prompt wording.

Note that GPT-1's original fine-tuning paper initializes the backbone from the pre-trained checkpoint (only the small new head is randomly initialized) and optionally adds the CLM objective as an auxiliary loss alongside the task loss to improve generalization and convergence.

{{pyq:6406532124842}}

## Zero-shot transfer in GPT-2

Zero-shot transfer means a single pre-trained autoregressive model performs a task it was never explicitly fine-tuned for, driven purely by natural-language prompt text with frozen weights. For example, feeding a review followed by the text cue `Overall mood (positive or negative):` or feeding `Draft: ... Corrected sentence:` lets a GPT-style model continue with the label or correction without any gradient updates or task head.

Use this checklist to judge options describing zero-shot transfer:

- **No weight updates:** Adding trained adapter layers, running a second pre-training pass on a new corpus, or switching the decoder into a bidirectional encoder all break the zero-shot definition.
- **No labeled data needed:** Zero-shot works even when no labeled dataset exists for the task.
- **One general checkpoint:** Prompting removes the need to store a separate specialized checkpoint for every task.
- **No guaranteed accuracy win:** Zero-shot GPT-2 mimics human instruction-following flexibility, but it does **not** always beat supervised state-of-the-art fine-tuned models on specialized benchmarks.

{{pyq:6406532040084}}

## Do not lose marks here

- **Tokenizers:** BERT = WordPiece (`30,000`), GPT = BPE, T5 = SentencePiece. Never swap them.
- **Preprocessing:** Keep punctuation in BERT; lowercase text for uncased checkpoints.
- **NSP negatives:** `50%` random corpus sentence (`NotNext`). Previous sentence is ALBERT's SOP.
- **Special tokens:** `[SEP]` splits sentences (`[MASK]` is MLM only); single-sentence tasks use $E_A$ everywhere.
- **Multi-label head:** Use sigmoid per label (binary cross-entropy), not softmax.
- **Causal mask:** Adds $-\infty$ to scores before softmax (never to $V$); training stays $O(T^2 d)$, not linear.
- **Teacher forcing:** True dataset past tokens in parallel during training (no larger teacher model, no future leak). Inference feeds back predictions and suffers exposure bias.
- **GPT decoder:** No cross-attention; classification reads the final token, not the first.
- **Zero-shot:** Weights stay frozen with no adapters or task head; fine-tuning usually wins when labeled data is abundant.

## Two-minute recap

- **BERT vs GPT:** Encoder, bidirectional, MLM + NSP, WordPiece, `[CLS]` vs Decoder, causal, CLM (no cross-attention), BPE, final token `<e>`.
- **BERT input:** `Token + Position + Segment` ($E_A$ for single sentences), max `512`, contiguous documents, punctuation kept.
- **MLM/NSP:** `15%` chosen (`80%` `[MASK]`, `10%` random, `10%` unchanged); `50%` random `NotNext`.
- **CLM targets:** No BOS means $B(T - 1)$ targets per batch.
- **Training vs inference:** Teacher forcing runs in parallel with a causal mask; free-running inference hits exposure bias.
- **Heads:** Frozen = feature-based; updated = fine-tuning. Single-label = softmax; multi-label = sigmoid; NER = per-token $h_i$.
- **Prompting vs fine-tuning:** One frozen checkpoint with zero labels vs one fine-tuned checkpoint per task (higher accuracy with abundant labels).

## Key terms

- **BERT**: Encoder-only Transformer pre-trained with MLM and NSP using bidirectional attention.
- **GPT**: Decoder-only Transformer pre-trained with causal language modeling left to right.
- **Masked Language Modeling (MLM)**: Predicts 15% selected tokens (80% `[MASK]`, 10% random, 10% unchanged) from both sides.
- **Next Sentence Prediction (NSP)**: Binary task checking if sentence B follows A (`IsNext`) or is random (`NotNext`).
- **Segment embedding**: Learned vector ($E_A$ or $E_B$) identifying each token's sentence in BERT.
- **WordPiece**: BERT's 30,000-token subword tokenizer.
- **Causal Language Modeling (CLM)**: Predicts each next token from only preceding tokens.
- **Causal mask**: Lower-triangular $-\infty$ score mask applied before softmax to zero future weights.
- **Teacher forcing**: Feeding true past dataset tokens during training for parallelism and stability.
- **Exposure bias**: Train-test mismatch when free-running inference feeds back its own errors.
- **Feature-based approach**: Freezing pre-trained weights and training only a task head.
- **Fine-tuning**: Updating pre-trained weights and a task head on labeled data.
- **Named Entity Recognition (NER)**: Token-level classification assigning entity BIO tags.
- **Zero-shot prompting**: Running a task via natural-language input with frozen weights and no labels.
