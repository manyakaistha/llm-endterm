T5 and BART are encoder-decoder Transformers that map damaged or prompted text to clean text. BART regenerates the full original sequence, while T5 predicts only missing spans wrapped in sentinel tokens. The exam tests objective input-target formats, BART's design and use cases, T5 architecture and ablation findings, adapters and unfreezing, and text-to-text labels.

:::pre You need
- Matrix multiplication, logs, softmax, and parameter counting: see [the maths page](learn-foundations.html).
- Self-attention, cross-attention, and causal masking: see [attention](learn-attention.html) and [the Transformer](learn-transformer.html).
- BERT (MLM) and GPT (CLM): see [BERT and GPT](learn-bertgpt.html).
- Cross-entropy loss $-\ln(p)$ shrinks as predicted probability $p$ rises; worked below.
- Sentinel tokens (`<X>`, `<Y>`, `<extra_id_0>`) are single placeholder tokens replacing deleted spans.
:::

## What gets asked

Counts cover the 7 end-term papers from May 2025 to May 2026.

| Pattern | Frequency | Total marks | Typical marks |
| :--- | :--- | :--- | :--- |
| Objective inputs and targets | 2 of 7 papers | 8 | 2 to 3 |
| Adapters and gradual unfreezing | 1 of 7 papers | 5 | 2 to 3 |
| BART design and use cases | 2 of 7 papers | 4 | 1 to 3 |
| Architecture and ablation comparison | 1 of 7 papers | 3 | 3 |

Text-to-text label formatting appeared in 2 end-term papers in 2024 (6 marks) and still appears in 2025 and 2026 quizzes.

## Five pre-training objectives on one sentence

Pre-training learns language from raw text by hiding or shifting tokens and predicting them.

### Cross-entropy loss and teacher forcing

Given $K$ target tokens with true-token probabilities $p_1, \dots, p_K$, cross-entropy loss is:

$$\mathcal{L} = -\sum_{i=1}^{K} \ln(p_i)$$

For $K = 2$ with $p_1 = 0.5$ and $p_2 = 0.25$:

1. Token 1 loss: $-\ln(0.5) = 0.6931$.
2. Token 2 loss: $-\ln(0.25) = 1.3863$.
3. Total loss: $2.0794$ (mean: $1.0397$).

MLM sums only over `[MASK]` slots. T5 sums only over sentinels and missing words. BART sums over the full reconstructed sentence. During training, teacher forcing feeds the true previous token $y_{t-1}$ into the decoder at step $t$ so all $K$ losses run in parallel.

### One sentence under every objective

Base sentence (9 words): `Fresh warm bread fills the quiet bakery every morning.`

| Objective | Model | Input | Target | Loss computed on |
| :--- | :--- | :--- | :--- | :--- |
| Causal LM | GPT | `Fresh warm bread fills the quiet bakery every` | `warm bread fills the quiet bakery every morning` | 8 shifted tokens |
| Masked LM | BERT | `Fresh [MASK] bread fills the [MASK] bakery every morning.` | `warm, quiet` | 2 `[MASK]` slots |
| Prefix LM | Prefix decoder | `Fresh warm bread fills the` | `quiet bakery every morning.` | 4 suffix tokens |
| Span corruption | T5 | `Fresh <X> fills the quiet <Y> morning.` | `<X> warm bread <Y> bakery every <Z>` | 3 sentinels, 4 dropped words |
| Full denoising | BART | `Fresh [MASK] fills the quiet bakery every morning.` | `Fresh warm bread fills the quiet bakery every morning.` | All 9 original tokens |

:::key Target shape tells the objective apart
- **Prefix LM:** plain suffix after the split, no sentinels.
- **Full denoising:** entire original sentence.
- **Span corruption:** each sentinel before its missing span, plus trailing `<Z>`.
- **Causal LM:** the target is the same text moved one token ahead, so it starts at the second token and never repeats `Fresh`.
- **Masked LM:** one `[MASK]` per masked token.
:::

{{pyq:6406532124841}}

## Span corruption math and T5 compute savings

T5 replaces contiguous spans with unique sentinels (`<X>`, `<Y>`, `<Z>` in exams; `<extra_id_0>`, `<extra_id_1>`, up to `<extra_id_99>` in T5 checkpoints). Its defaults are corruption rate $r = 15\%$ and mean span length $L_s = 3$ tokens.

For $N$ tokens with $D = r \cdot N$ dropped tokens across $S = D / L_s$ spans:

$$\text{Encoder length} = N - D + S, \qquad \text{Decoder target length} = D + S + 1$$

With $N = 100$, $r = 0.15$, and $L_s = 3$:

1. Dropped tokens: $D = 15$, spans: $S = 15 / 3 = 5$.
2. Encoder length: $100 - 15 + 5 = 90$ tokens (10.0% shorter).
3. Decoder target length: $15 + 5 + 1 = 21$ tokens (79.0% shorter than BART's 100).

Shorter sequences cut attention cost and autoregressive decoding steps. Unchanged words never appear in the target, so they carry zero loss.

:::note Keep the trailing sentinel
The final unused sentinel `<Z>` signals the end of the last missing span. Leaving off `<X>` or `<Z>` breaks T5's target format.
:::

## BART: bidirectional encoder and autoregressive decoder

BART (Bidirectional and Auto-Regressive Transformers) is a standard encoder-decoder Transformer trained as a denoising autoencoder. Its encoder reads corrupted text bidirectionally like BERT. Its decoder uses cross-attention and causal self-attention like GPT to rebuild the clean original text left to right.

BART's document corruptions include token masking, token deletion (no placeholder), text infilling (replacing spans with one `[MASK]`), sentence permutation (shuffling sentences), and document rotation (starting at a random token).

<figure><svg viewBox="0 0 700 310" role="img" aria-label="Comparison of BART full denoising and T5 span corruption in an encoder-decoder Transformer"><rect x="10" y="12" width="334" height="286" rx="10" fill="#141b24" stroke="#425164" stroke-width="1.5"/><text x="177" y="39" text-anchor="middle" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="17" font-weight="700">BART (full denoising)</text><rect x="24" y="106" width="134" height="74" rx="8" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/><text x="91" y="137" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Encoder</text><text x="91" y="160" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Bidirectional</text><rect x="196" y="106" width="134" height="74" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/><text x="263" y="137" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Decoder</text><text x="263" y="160" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Autoregressive</text><line x1="158" y1="143" x2="188" y2="143" stroke="#8b99a9" stroke-width="2"/><polygon points="196,143 186,137 186,149" fill="#8b99a9"/><text x="91" y="216" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Fresh [MASK]</text><text x="91" y="236" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">fills the quiet ...</text><line x1="91" y1="198" x2="91" y2="187" stroke="#8b99a9" stroke-width="2"/><polygon points="91,180 85,189 97,189" fill="#8b99a9"/><text x="263" y="216" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Shifted clean:</text><text x="263" y="236" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">&lt;s&gt; Fresh warm ...</text><line x1="263" y1="198" x2="263" y2="187" stroke="#8b99a9" stroke-width="2"/><polygon points="263,180 257,189 269,189" fill="#8b99a9"/><line x1="263" y1="106" x2="263" y2="87" stroke="#f2c57c" stroke-width="2"/><polygon points="263,79 257,89 269,89" fill="#f2c57c"/><text x="248" y="69" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" font-weight="600">Full sentence (9 words)</text><text x="177" y="276" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Loss on all original tokens</text><rect x="356" y="12" width="334" height="286" rx="10" fill="#141b24" stroke="#425164" stroke-width="1.5"/><text x="523" y="39" text-anchor="middle" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="17" font-weight="700">T5 (span corruption)</text><rect x="370" y="106" width="134" height="74" rx="8" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/><text x="437" y="137" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Encoder</text><text x="437" y="160" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Bidirectional</text><rect x="542" y="106" width="134" height="74" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/><text x="609" y="137" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Decoder</text><text x="609" y="160" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Autoregressive</text><line x1="504" y1="143" x2="534" y2="143" stroke="#8b99a9" stroke-width="2"/><polygon points="542,143 532,137 532,149" fill="#8b99a9"/><text x="437" y="216" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Fresh &lt;X&gt; fills ...</text><text x="437" y="236" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">quiet &lt;Y&gt; morning.</text><line x1="437" y1="198" x2="437" y2="187" stroke="#8b99a9" stroke-width="2"/><polygon points="437,180 431,189 443,189" fill="#8b99a9"/><text x="609" y="216" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Shifted target:</text><text x="609" y="236" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">&lt;pad&gt; &lt;X&gt; warm ...</text><line x1="609" y1="198" x2="609" y2="187" stroke="#8b99a9" stroke-width="2"/><polygon points="609,180 603,189 615,189" fill="#8b99a9"/><line x1="609" y1="106" x2="609" y2="87" stroke="#f2c57c" stroke-width="2"/><polygon points="609,79 603,89 615,89" fill="#f2c57c"/><text x="585" y="69" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" font-weight="600">&lt;X&gt; spans &lt;Y&gt; ... &lt;Z&gt;</text><text x="523" y="276" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Loss on sentinels and missing spans</text></svg><figcaption>BART and T5 share an encoder-decoder layout with cross-attention. BART rebuilds the entire clean sentence; T5 emits only sentinel tokens and missing spans.</figcaption></figure>

During training, teacher forcing feeds the uncorrupted text shifted right by one token (starting with `<s>` or `</s>`) into BART's decoder. At inference time, the decoder starts with only the start token and generates step by step.

{{pyq:6406532136803}}

This makes BART well suited to noisy rewriting tasks where length and word order can change, such as OCR correction (spelling errors, missing words, scrambled phrases) and summarization.

{{pyq:6406531863530}}

## Comparing architectures, masks, and T5 ablations

Raffel et al. (2020) ran controlled ablations on a shared T5-Base baseline (12 encoder + 12 decoder layers, $d_{\text{model}} = 768$, ~220M params) trained on C4 (750 GB, ~156B tokens, SentencePiece vocab 32,000) for $128 \times 512 \times 2^{19} = 2^{35} \approx 34.36\text{B}$ tokens. (The final T5-11B saw $2048 \times 512 \times 2^{20} = 2^{40} \approx 1.10\text{T}$ tokens, $32\times$ more.)

<figure><svg viewBox="0 0 700 282" role="img" aria-label="Three attention mask patterns: fully visible, causal, and causal with prefix"><text x="120" y="30" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="700">Fully visible</text><text x="120" y="53" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">BERT / Enc-Dec enc.</text><g transform="translate(46, 72)"><rect x="0" y="0" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="30" y="0" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="60" y="0" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="90" y="0" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="120" y="0" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="0" y="30" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="30" y="30" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="60" y="30" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="90" y="30" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="120" y="30" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="0" y="60" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="30" y="60" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="60" y="60" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="90" y="60" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="120" y="60" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="0" y="90" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="30" y="90" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="60" y="90" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="90" y="90" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="120" y="90" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="0" y="120" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="30" y="120" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="60" y="120" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="90" y="120" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="120" y="120" width="28" height="28" rx="3" fill="#86c5ff"/></g><text x="120" y="254" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Sees all positions</text><text x="350" y="30" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="700">Causal</text><text x="350" y="53" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">GPT / Decoder LM</text><g transform="translate(276, 72)"><rect x="0" y="0" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="30" y="0" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="60" y="0" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="90" y="0" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="120" y="0" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="0" y="30" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="30" y="30" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="60" y="30" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="90" y="30" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="120" y="30" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="0" y="60" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="30" y="60" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="60" y="60" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="90" y="60" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="120" y="60" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="0" y="90" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="30" y="90" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="60" y="90" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="90" y="90" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="120" y="90" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="0" y="120" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="30" y="120" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="60" y="120" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="90" y="120" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="120" y="120" width="28" height="28" rx="3" fill="#f2c57c"/></g><text x="350" y="254" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Sees only j &lt;= i</text><text x="580" y="30" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="700">Causal with prefix</text><text x="580" y="53" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Prefix-LM (3 + 2)</text><g transform="translate(506, 72)"><rect x="0" y="0" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="30" y="0" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="60" y="0" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="90" y="0" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="120" y="0" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="0" y="30" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="30" y="30" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="60" y="30" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="90" y="30" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="120" y="30" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="0" y="60" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="30" y="60" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="60" y="60" width="28" height="28" rx="3" fill="#86c5ff"/><rect x="90" y="60" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="120" y="60" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="0" y="90" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="30" y="90" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="60" y="90" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="90" y="90" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="120" y="90" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/><rect x="0" y="120" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="30" y="120" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="60" y="120" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="90" y="120" width="28" height="28" rx="3" fill="#f2c57c"/><rect x="120" y="120" width="28" height="28" rx="3" fill="#1e2732" stroke="#425164"/></g><text x="580" y="254" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Full prefix, causal out</text></svg><figcaption>Filled cells mark allowed attention from row $i$ to column $j$. Prefix-LM attends bidirectionally within the 3 prefix tokens (blue) and causally over the 2 output tokens (amber).</figcaption></figure>

An $L + L$ encoder-decoder stores roughly $2P$ parameters (separate weights per stack) yet spends roughly the same FLOPs $M$ per token as an $L$-layer decoder-only model. At equal compute:
- **Encoder-decoder** leads on sequence-to-sequence tasks (translation, summarization).
- **Prefix-LM** matches encoder-decoder closely under the LM objective with unshared weights; under span denoising, encoder-decoder still edges it out.
- **Weight sharing** ($\theta_{\text{Enc}} = \theta_{\text{Dec}}$) halves parameters with a slight accuracy drop.
- **Encoder-only models** lack a decoder and trail on open-ended generation.

{{pyq:6406532136805}}

| Ablation | Options tested | Result |
| :--- | :--- | :--- |
| Corruption rate | 10%, 15%, 25%, 50% | 10%, 15%, 25% perform similarly; 15% picked, 50% drops |
| Span length | 1, 2, 3, 5, 10 | Mean 3 slightly beats single tokens and runs faster; 10 hurts |
| Method | Mask `<M>`, sentinel, drop | Unique sentinels beat dropping tokens and shorten sequences |
| Deshuffling | Restore shuffled text | Weakest objective tested |
| Data quality | C4 (750 GB) vs unfiltered (~6 TB) | Filtered C4 beats $8\times$ larger unfiltered data |

{{pyq:6406532040083}}

## Adapters, gradual unfreezing, and multi-task mixing

Full fine-tuning updates all 220M T5-Base weights per task. Adapters keep the backbone frozen and train tiny bottleneck blocks:

$$h_{\text{out}} = x + W_{\text{up}}\,\text{ReLU}(W_{\text{down}}\,x)$$

Here $W_{\text{down}} \in \mathbb{R}^{d \times d_{\text{model}}}$ and $W_{\text{up}} \in \mathbb{R}^{d_{\text{model}} \times d}$ with $d \ll d_{\text{model}}$. Houlsby adapters sit after both self-attention and FFN; Pfeiffer adapters (and T5) place one after each FFN. Only adapter weights and LayerNorm parameters update.

Count parameters for $d_{\text{model}} = 768$ and $d = 64$:

1. Weights per adapter: $2 \times 768 \times 64 = 98{,}304$ (plus $64 + 768 = 832$ biases $= 99{,}136$).
2. One per block across 24 blocks (12 enc + 12 dec): $2{,}379{,}264$ params (**1.08%** of 220M; 1.07% without biases).
3. Two per block (48 adapters): $4{,}758{,}528$ params (**2.16%** of 220M).

{{pyq:6406532124844}}

**Gradual unfreezing** starts from top task-side layers and unfreezes lower layers step by step toward the input, limiting catastrophic forgetting of lower features. Over $2^{18} = 262{,}144$ steps on 12 layer pairs, each pair unfreezes every $262{,}144 / 12 \approx 21{,}845$ steps.

**Multi-task learning** alone suffers task interference and does not help every task uniformly. Multi-task pre-training followed by task-specific fine-tuning beats pure multi-task learning. To keep huge datasets from dominating, T5 uses **examples-proportional mixing** with cap $K$:

$$r_m = \frac{\min(e_m, K)}{\sum_{n=1}^{N} \min(e_n, K)}$$

For sizes $e = [50{,}000,\; 2{,}000{,}000,\; 100{,}000{,}000]$ with cap $K = 1{,}000{,}000$: uncapped probabilities are $0.049\%$, $1.96\%$, $97.991\%$; capped sizes sum to $2{,}050{,}000$, giving $2.44\%$, $48.78\%$, and $48.78\%$.

## Text-to-text formatting for every task

T5 feeds a task prefix plus input text to the encoder and generates the answer as text from the decoder:

- Translation: `translate English to German: That is good.` $\to$ `Das ist gut.`
- Sentiment: `sentiment: Warm bread straight from the oven.` $\to$ `positive`
- STS-B regression: `stsb sentence1: ... sentence2: ...` $\to$ `3.8`

Every target uses T5's existing 32,000-token SentencePiece vocabulary, softmax output head, and cross-entropy loss. No `[CLS]` classifier or MSE regression layer is added. For continuous scores, rounding to step $0.2$ creates a finite string set: $0.0$ to $4.0$ yields $(4.0 - 0.0)/0.2 + 1 = 21$ strings (STS-B $0.0$ to $5.0$ yields $26$).

{{pyq:640653821578}}

## Do not lose marks here

- **T5 vs BART target:** T5 outputs sentinels plus missing spans ending in `<Z>`, not the full sentence (that is BART).
- **Prefix LM sentinels:** Prefix LM predicts the plain suffix with zero sentinel tokens.
- **CLM alignment:** the target at each position is the next token, so it starts from the second token of the text.
- **Trailing `<Z>`:** omitting `<X>` or `<Z>` breaks T5's span-corruption format.
- **Adapters vs LoRA:** adapters are sequential dense-ReLU-dense blocks after FFN (and optionally self-attention); only adapters and LayerNorm update.
- **Weight sharing:** tying encoder and decoder weights saves memory with a slight drop, not a guaranteed gain.
- **Deshuffling:** weakest T5 ablation objective, never beats span corruption.
- **Multi-task learning:** pure multi-task training interferes across tasks; follow it with per-task fine-tuning.
- **Regression head:** T5 rounds scores into text strings and keeps cross-entropy loss.
- **BART decoder input:** teacher forcing feeds shifted clean text during training, not corrupted text or `<s>` alone.

## Two-minute recap

- CLM predicts the next token at every position; MLM fills single `[MASK]` tokens; Prefix LM outputs the plain suffix; T5 outputs `<X> span1 <Y> span2 <Z>`; BART rebuilds the whole sentence.
- At $N = 100$, 15% corruption, span length 3: T5 encoder is 90 tokens and decoder target is 21 tokens (vs 100 in BART).
- BART combines a bidirectional encoder and causal decoder for noisy rewriting tasks like OCR correction.
- At equal compute, unshared encoder-decoder leads seq2seq; Prefix-LM comes close; encoder-only lags on generation.
- T5 ablations: 10% to 25% rate similar (15% chosen); span length 3 edges out 1; sentinels beat dropping; clean C4 (750 GB) beats $8\times$ larger unfiltered text.
- Adapters update ~1% to 2% of T5-Base plus LayerNorm; gradual unfreezing works top-down; cap $K$ balances multi-task sampling.
- Text-to-text keeps one encoder-decoder, one vocab, and cross-entropy loss for classification and rounded regression.

## Key terms

- **T5**: Encoder-decoder Transformer casting every NLP task as input text to target text.
- **BART**: Encoder-decoder denoising autoencoder that reads noisy text bidirectionally and rebuilds the clean sequence.
- **Span corruption**: T5 pre-training replacing contiguous spans with unique sentinels and predicting only missing spans.
- **Sentinel token**: Placeholder token (`<X>`, `<Y>`, `<extra_id_0>`) standing for a removed text span.
- **Full denoising**: Seq2seq objective reconstructing the entire uncorrupted original sequence.
- **Prefix LM**: Decoder-only mask that is bidirectional on the prefix and causal on the output suffix.
- **Causal LM**: Decoder-only objective predicting the next token at every position from the tokens before it.
- **Teacher forcing**: Feeding true previous target tokens to the decoder during training for parallel loss computation.
- **Adapter layer**: Frozen-backbone bottleneck block (down, ReLU, up, residual) placed after FFN and optionally self-attention.
- **Gradual unfreezing**: Fine-tuning schedule unfreezing layers top-to-bottom to reduce catastrophic forgetting.
- **Catastrophic forgetting**: Losing pre-trained features during large downstream weight updates.
- **Examples-proportional mixing**: Multi-task sampling that caps dataset sizes at $K$ before normalizing.
- **C4**: Filtered, deduplicated 750 GB English corpus (~156B tokens) used to pre-train T5.
- **Deshuffling**: Denoising baseline restoring shuffled tokens; weakest T5 ablation objective.
