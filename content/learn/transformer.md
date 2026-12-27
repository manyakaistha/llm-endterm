A Transformer is the neural network architecture behind modern language models. It reads a sequence of token vectors in parallel, mixes context using attention, transforms each token with a feed-forward network, and stabilizes every step with residual connections and Layer Normalization. On the end-term exam, you count trainable parameters in each sub-layer, compute or compare Batch Normalization and Layer Normalization, identify parts of an encoder-decoder block, and separate real design choices from noise.

:::pre You need
- **Vectors, matrices, and multiplication**: see [the maths page](learn-foundations.html) for vectors, matrix multiplication, powers, logs, softmax, sine and cosine in radians, big-O growth, and bits and bytes.
- **Matrix parameter rule**: a weight matrix of shape $a \times b$ holds $a \times b$ trainable weights, and a bias vector of length $b$ adds $b$ more.
- **Attention basics**: scaled dot-product attention uses queries ($Q$), keys ($K$), and values ($V$), covered in [the attention lesson](learn-attention.html).
- **Mean and population variance**: taught with a worked example inside the normalization section below.
:::

## What gets asked

Counts below cover the 7 end-term papers from May 2025 to May 2026.

| Question family | Papers | Total marks | Marks per part | What you do |
| :--- | :--- | :--- | :--- | :--- |
| LayerNorm vs BatchNorm | 3 of 7 | 6 | 1 to 3 | Compute a normalized value, count $\gamma$ and $\beta$ parameters, or spot batch size 1 failure |
| Parameter counts | 2 of 7 | 6 | 2 | Count weights in multi-head attention, FFN, or embedding tables, or count matrices across layers |
| Modelling pipeline | 1 of 7 | 3 | 3 | Pick valid architectural and training choices for a transformer language model |

Questions on encoder and decoder parts appear heavily in quizzes (9 quiz questions) rather than recent end-term papers, so a short section teaches them first so the parameter counts make visual sense. One older September 2024 question also checked the basic pipeline order: a tokenizer turns text into IDs, the model turns IDs into predictions, and the tokenizer turns predicted IDs back into text.

## Inside an encoder block and a decoder block

Think of an encoder-decoder Transformer as a two-person translation team. The **encoder** reads the whole source sentence at once and writes a rich summary vector for every source token. The **decoder** writes the target sentence one token at a time while looking back at the encoder's summary.

Both stacks start with **token embeddings** (a learned vector per token ID) plus **positional encodings** (order information added element-wise at the bottom of each stack). Attention has no built-in sense of word order, so both the encoder and the decoder need positional encodings.

Inside the encoder, every block has **2 sub-layers**:
1. **Multi-Head Self-Attention** (unmasked): every source token attends to every source token on its left and right.
2. **Position-wise Feed-Forward Network (FFN)**: the same two-layer MLP runs independently on each token vector.

Inside the decoder, every block has **3 sub-layers**:
1. **Masked Multi-Head Self-Attention**: a causal (look-ahead) mask hides future target tokens so position $t$ only sees positions $1$ through $t$. Every decoder layer needs this mask, not only the first layer, because layer 2 would otherwise read layer 1 hidden states from future positions.
2. **Multi-Head Cross-Attention** (encoder-decoder attention): queries ($Q$) come from the decoder's previous sub-layer, while keys ($K$) and values ($V$) come from the final output of the encoder stack. No causal mask is needed here because the entire source sentence is already finished, though a **padding mask** may hide `<PAD>` filler tokens in the source batch.
3. **Position-wise Feed-Forward Network (FFN)**: identical in structure to the encoder FFN.

Each sub-layer is wrapped in an **Add & Norm** step: it adds the sub-layer's input back via a residual (skip) connection, then applies Layer Normalization. For $N = 1$ encoder block and $N = 1$ decoder block, there are $2 + 3 = 5$ Add & Norm layers in total, 2 FFNs, 2 positional encoding additions, 1 masked self-attention layer, and 1 cross-attention layer.

<figure><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 620" role="img" aria-label="One Transformer encoder block beside one decoder block showing residual skip connections, Add and Norm layers, masked self-attention, and cross-attention with K and V from the encoder"><defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#8b99a9"/></marker><marker id="arr-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#86c5ff"/></marker><marker id="arr-y" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#f2c57c"/></marker></defs><text x="34" y="206" text-anchor="start" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Encoder block</text><text x="34" y="225" text-anchor="start" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">2 sub-layers</text><text x="392" y="68" text-anchor="start" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Decoder block</text><text x="392" y="87" text-anchor="start" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">3 sub-layers</text><rect x="30" y="236" width="272" height="292" rx="10" fill="none" stroke="#425164" stroke-width="1.5" stroke-dasharray="6 4"/><rect x="390" y="96" width="282" height="432" rx="10" fill="none" stroke="#425164" stroke-width="1.5" stroke-dasharray="6 4"/><rect x="64" y="552" width="214" height="40" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="171" y="578" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Input + Pos Enc</text><line x1="171" y1="552" x2="171" y2="498" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/><path d="M 171 516 L 48 516 L 48 400 L 72 400" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><rect x="74" y="440" width="194" height="54" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="171" y="463" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Multi-Head</text><text x="171" y="483" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Self-Attention</text><line x1="171" y1="440" x2="171" y2="420" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/><rect x="74" y="382" width="194" height="36" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/><text x="171" y="406" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Add &amp; Norm</text><line x1="171" y1="382" x2="171" y2="352" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/><path d="M 171 368 L 48 368 L 48 270 L 72 270" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><rect x="74" y="302" width="194" height="46" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="171" y="331" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Feed-Forward (FFN)</text><line x1="171" y1="302" x2="171" y2="290" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/><rect x="74" y="252" width="194" height="36" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/><text x="171" y="276" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Add &amp; Norm</text><path d="M 268 270 L 348 270 L 348 325 L 418 325" fill="none" stroke="#86c5ff" stroke-width="2.2" marker-end="url(#arr-b)"/><text x="340" y="306" text-anchor="end" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15" font-weight="600">K, V</text><rect x="408" y="552" width="234" height="40" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="525" y="578" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Shifted Target + Pos Enc</text><line x1="525" y1="552" x2="525" y2="498" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/><path d="M 525 516 L 652 516 L 652 400 L 627 400" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><rect x="420" y="440" width="205" height="54" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.8"/><text x="522" y="463" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Masked Multi-Head</text><text x="522" y="483" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15">Self-Attention</text><line x1="522" y1="440" x2="522" y2="420" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/><rect x="420" y="382" width="205" height="36" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/><text x="522" y="406" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Add &amp; Norm</text><line x1="522" y1="382" x2="522" y2="354" stroke="#f2c57c" stroke-width="2.2" marker-end="url(#arr-y)"/><text x="502" y="373" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" font-weight="600">Q</text><path d="M 522 368 L 652 368 L 652 270 L 627 270" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><rect x="420" y="298" width="205" height="54" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="1.8"/><text x="522" y="321" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Multi-Head</text><text x="522" y="341" text-anchor="middle" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15">Cross-Attention</text><line x1="522" y1="298" x2="522" y2="290" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/><rect x="420" y="252" width="205" height="36" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/><text x="522" y="276" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Add &amp; Norm</text><line x1="522" y1="252" x2="522" y2="224" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/><path d="M 522 238 L 652 238 L 652 132 L 627 132" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr)"/><rect x="420" y="172" width="205" height="46" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="522" y="201" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Feed-Forward (FFN)</text><line x1="522" y1="172" x2="522" y2="152" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/><rect x="420" y="114" width="205" height="36" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/><text x="522" y="138" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Add &amp; Norm</text><line x1="522" y1="114" x2="522" y2="42" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr)"/><rect x="420" y="8" width="205" height="34" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="522" y="31" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Linear + Softmax</text><text x="346" y="405" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">skip arrows</text><text x="346" y="424" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">loop to</text><text x="346" y="443" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Add &amp; Norm</text></svg><figcaption>One encoder block (left, 2 sub-layers) beside one decoder block (right, 3 sub-layers). Residual skip arrows loop around each sub-layer into Add &amp; Norm. In cross-attention, $Q$ comes from the decoder while $K$ and $V$ come from the encoder output.</figcaption></figure>

To check which output length wins in cross-attention, remember $\operatorname{softmax}(QK^\top / \sqrt{d_k}) V$ always outputs one vector per row of $Q$. Because the decoder produces one vector per target token, $Q$ must come from the decoder.

{{pyq:6406532040066}}

{{pyq:6406531961499}}

{{widget:transformer}}

## Counting attention parameters

Multi-Head Attention (MHA) splits the model width $d_{\text{model}}$ across $h$ parallel heads so different heads can track different relationships, much like multiple filters in a convolutional layer. Each head uses projected width:

$$d_k = d_v = \frac{d_{\text{model}}}{h}$$

### Linear layers and matrix counts

A linear projection without bias multiplies an input vector of length $d_{\text{in}}$ by a weight matrix $W$ of shape $d_{\text{in}} \times d_{\text{out}}$ (or its transpose $d_{\text{out}} \times d_{\text{in}}$). Either way, the number of weights is $d_{\text{in}} \times d_{\text{out}}$. If biases are included, add $d_{\text{out}}$ for the bias vector.

For one head $i$, there are three projection matrices $W_i^Q, W_i^K, W_i^V$, each mapping from $d_{\text{model}}$ to $d_k$:
- One matrix in one head: $d_{\text{model}} \times d_k$.
- All three ($Q + K + V$) in one head: $3 \times d_{\text{model}} \times d_k$.
- Across all $h$ heads: $h \times 3 \times d_{\text{model}} \times d_k = 3 d_{\text{model}}^2$, because $h \cdot d_k = d_{\text{model}}$.

Notice that splitting into $h$ heads gives the **exact same** $Q, K, V$ parameter count as a single head of width $d_{\text{model}}$. The $h$ cancels out.

After the $h$ heads finish, their outputs are concatenated back to width $h \cdot d_v = d_{\text{model}}$. One shared output projection matrix $W^O$ of shape $d_{\text{model}} \times d_{\text{model}}$ mixes information across heads. Ignoring biases (the standard convention unless the prompt asks for biases):

$$\text{Params}_{\text{MHA}} = \underbrace{3 d_{\text{model}}^2}_{W^Q,\, W^K,\, W^V} + \underbrace{d_{\text{model}}^2}_{W^O} = 4 d_{\text{model}}^2$$

**Worked example.** Suppose $d_{\text{model}} = 128$ and $h = 4$, so $d_k = d_v = 128 / 4 = 32$. Ignore biases.
1. One head's $W_i^Q$: $128 \times 32 = 4{,}096$.
2. One head's $Q + K + V$: $3 \times 4{,}096 = 12{,}288$.
3. All $4$ heads' $Q + K + V$: $4 \times 12{,}288 = 49{,}152$ (check: $3 \times 128^2 = 3 \times 16{,}384 = 49{,}152$).
4. Output projection $W^O$: $128 \times 128 = 16{,}384$.
5. Complete MHA sub-layer: $49{,}152 + 16{,}384 = 65{,}536$ (check: $4 \times 128^2 = 65{,}536$).

If an exam asks how many distinct weight matrices $W_Q, W_K, W_V$ exist across an encoder stack of $N$ layers with $h$ heads per layer, multiply $N \times h \times 3$. For $N = 6$ and $h = 8$, that is $6 \times 8 \times 3 = 144$ individual matrices. Note that one September 2025 paper wrote "distinct sets" while its official key counted all $144$ individual matrices.

{{pyq:6406532136796}}

## Counting feed-forward and embedding parameters

After attention gathers context across tokens, the position-wise **Feed-Forward Network (FFN)** processes each token vector independently through two linear layers with a nonlinear activation (such as ReLU or GELU, which add $0$ parameters) between them. The first layer $W_1$ expands from $d_{\text{model}}$ to $d_{\text{ff}}$, and the second layer $W_2$ projects back from $d_{\text{ff}}$ to $d_{\text{model}}$:

$$\text{Params}_{\text{FFN}} = \begin{cases} 2 \, d_{\text{model}} \, d_{\text{ff}} & \text{without biases} \\ 2 \, d_{\text{model}} \, d_{\text{ff}} + d_{\text{ff}} + d_{\text{model}} & \text{with biases} \end{cases}$$

Always read whether the question includes biases. In addition, the input stage stores lookup tables with one vector of width $d_{\text{model}}$ per row:
- **Token embeddings**: $\lvert \mathcal{V} \rvert \times d_{\text{model}}$, where $\lvert \mathcal{V} \rvert$ is vocabulary size.
- **Learned positional embeddings** (used in GPT and BERT): $T \times d_{\text{model}}$, where $T$ is maximum sequence length. Fixed sinusoidal positional encodings use a formula and add $0$ trainable parameters.
- **Segment embeddings** (used in BERT): $N_{\text{seg}} \times d_{\text{model}}$ (typically $N_{\text{seg}} = 2$).

There is only one embedding table per type at the bottom of the stack; never multiply embedding tables by the number of layers $N$.

**Worked example.** Let $d_{\text{model}} = 128$, $d_{\text{ff}} = 512$, $\lvert \mathcal{V} \rvert = 1{,}000$, $T = 32$, and $N_{\text{seg}} = 2$.
1. FFN weights only: $W_1$ is $128 \times 512 = 65{,}536$, and $W_2$ is $512 \times 128 = 65{,}536$, total $131{,}072$.
2. FFN biases: $b_1$ adds $512$ and $b_2$ adds $128$, so FFN with biases is $131{,}072 + 512 + 128 = 131{,}712$.
3. Embedding layer total: $(1{,}000 + 32 + 2) \times 128 = 128{,}000 + 4{,}096 + 256 = 132{,}352$.
4. One encoder block (MHA without bias + FFN with bias + 2 LayerNorms of $2 \times 128 = 256$ each): $65{,}536 + 131{,}712 + 512 = 197{,}760$.

:::key Quick ratio for base Transformers
When $d_{\text{ff}} = 4 d_{\text{model}}$ (as in Transformer-Base with $d_{\text{model}} = 512, d_{\text{ff}} = 2{,}048$), MHA is $4 d_{\text{model}}^2 \approx 1.05\text{M}$, FFN is $8 d_{\text{model}}^2 \approx 2.10\text{M}$, and one encoder layer is $\approx 3.15\text{M}$. Remember the ratio 1 : 2 : 3 for MHA : FFN : whole encoder layer.
:::

{{pyq:6406532136806}}

## Normalizing across a layer versus across a batch

Normalization keeps activation values from growing too large or shrinking too close to zero during training. Suppose your layer outputs a mini-batch matrix $X$ where **rows are samples** (or tokens) and **columns are features** ($H$ features per sample). **Layer Normalization (LayerNorm)** and **Batch Normalization (BatchNorm)** use the exact same formula, but along opposite directions.

### Mean, population variance, and standard deviation

Given a list of $n$ numbers $v_1, \dots, v_n$, compute:
1. Mean: $\mu = \frac{1}{n} \sum_{i=1}^{n} v_i$.
2. Population variance (divide by $n$, not $n - 1$): $\sigma^2 = \frac{1}{n} \sum_{i=1}^{n} (v_i - \mu)^2$.
3. Standard deviation: $\sigma = \sqrt{\sigma^2}$.

For example, take $[2, 2, 6, 6]$ ($n = 4$). The mean is $(2 + 2 + 6 + 6) / 4 = 4$. The deviations from $4$ are $-2, -2, +2, +2$, whose squares are $4, 4, 4, 4$. Population variance is $(4 + 4 + 4 + 4) / 4 = 4$, so $\sigma = \sqrt{4} = 2$.

Both LayerNorm and BatchNorm normalize each entry, then apply a learned scale $\gamma$ and shift $\beta$ so the network can adjust the range if needed:

$$\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma \hat{x} + \beta$$

Here $\epsilon$ is a tiny constant that prevents division by zero (assume $\epsilon = 0$ when variance is positive and the question ignores $\epsilon$).

- **LayerNorm** computes $\mu$ and $\sigma^2$ **across each row** (across the $H$ features of one sample). It never mixes samples, so it works identically at batch size $1$ and during inference.
- **BatchNorm** computes $\mu$ and $\sigma^2$ **down each column** (across the $B$ samples in the mini-batch for one feature). At training time with batch size $B = 1$, $\mu = x_1$ and $\sigma^2 = (x_1 - x_1)^2 = 0$, so $x_1 - \mu = 0$ and the statistics become meaningless.

<figure><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 320" role="img" aria-label="Comparison of Layer Normalization across a row and Batch Normalization down a column on a 4 by 2 matrix"><defs><marker id="arr-ln" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#86c5ff"/></marker><marker id="arr-bn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#f2c57c"/></marker></defs><text x="190" y="34" text-anchor="middle" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="17" font-weight="600">LayerNorm: across features</text><text x="515" y="34" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="17" font-weight="600">BatchNorm: across samples</text><text x="155" y="64" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">F1</text><text x="225" y="64" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">F2</text><text x="108" y="99" text-anchor="end" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">S1</text><text x="108" y="143" text-anchor="end" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15" font-weight="600">S2</text><text x="108" y="187" text-anchor="end" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">S3</text><text x="108" y="231" text-anchor="end" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">S4</text><rect x="120" y="74" width="70" height="40" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="190" y="74" width="70" height="40" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="120" y="118" width="140" height="40" rx="4" fill="#1c3044" stroke="#86c5ff" stroke-width="2.2"/><line x1="190" y1="118" x2="190" y2="158" stroke="#86c5ff" stroke-width="1" stroke-dasharray="3 3"/><rect x="120" y="162" width="70" height="40" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="190" y="162" width="70" height="40" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="120" y="206" width="70" height="40" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="190" y="206" width="70" height="40" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="155" y="100" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16">2</text><text x="225" y="100" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16">4</text><text x="155" y="144" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">6</text><text x="225" y="144" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">10</text><text x="155" y="188" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16">2</text><text x="225" y="188" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16">8</text><text x="155" y="232" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16">6</text><text x="225" y="232" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16">12</text><line x1="120" y1="262" x2="256" y2="262" stroke="#86c5ff" stroke-width="2" marker-end="url(#arr-ln)" marker-start="url(#arr-ln)"/><text x="190" y="286" text-anchor="middle" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15">row 2: mean = 8, std = 2</text><text x="190" y="306" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">cell (S2, F1) gives x̂ = -1</text><text x="480" y="64" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" font-weight="600">F1</text><text x="550" y="64" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">F2</text><text x="433" y="99" text-anchor="end" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">S1</text><text x="433" y="143" text-anchor="end" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">S2</text><text x="433" y="187" text-anchor="end" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">S3</text><text x="433" y="231" text-anchor="end" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">S4</text><rect x="445" y="74" width="70" height="172" rx="4" fill="#3a2f1d" stroke="#f2c57c" stroke-width="2.2"/><line x1="445" y1="116" x2="515" y2="116" stroke="#f2c57c" stroke-width="1" stroke-dasharray="3 3"/><line x1="445" y1="160" x2="515" y2="160" stroke="#f2c57c" stroke-width="1" stroke-dasharray="3 3"/><line x1="445" y1="204" x2="515" y2="204" stroke="#f2c57c" stroke-width="1" stroke-dasharray="3 3"/><rect x="515" y="74" width="70" height="40" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="515" y="118" width="70" height="40" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="515" y="162" width="70" height="40" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><rect x="515" y="206" width="70" height="40" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="480" y="100" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">2</text><text x="550" y="100" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16">4</text><text x="480" y="144" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">6</text><text x="550" y="144" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16">10</text><text x="480" y="188" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">2</text><text x="550" y="188" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16">8</text><text x="480" y="232" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">6</text><text x="550" y="232" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16">12</text><line x1="606" y1="78" x2="606" y2="242" stroke="#f2c57c" stroke-width="2" marker-end="url(#arr-bn)" marker-start="url(#arr-bn)"/><text x="515" y="286" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15">col 1: mean = 4, std = 2</text><text x="515" y="306" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">cell (S2, F1) gives x̂ = +1</text></svg><figcaption>The same $4 \times 2$ matrix normalized in two directions. LayerNorm operates horizontally across features inside one sample, while BatchNorm operates vertically down one feature across samples.</figcaption></figure>

**Worked example.** On the matrix above, find the output for sample 2, feature 1 ($x_{2,1} = 6$) with $\gamma = 3$, $\beta = -2$, and $\epsilon = 0$.
- **LayerNorm** uses row 2, $[6, 10]$ ($H = 2$):
  1. $\mu = (6 + 10) / 2 = 8$.
  2. $\sigma^2 = \frac{(6 - 8)^2 + (10 - 8)^2}{2} = \frac{4 + 4}{2} = 4$, so $\sigma = 2$.
  3. $\hat{x}_{2,1} = (6 - 8) / 2 = -1$.
  4. $y_{2,1} = 3(-1) + (-2) = -5$.
- **BatchNorm** uses column 1, $[2, 6, 2, 6]^\top$ ($B = 4$):
  1. $\mu = (2 + 6 + 2 + 6) / 4 = 4$.
  2. $\sigma^2 = \frac{(2 - 4)^2 + (6 - 4)^2 + (2 - 4)^2 + (6 - 4)^2}{4} = \frac{16}{4} = 4$, so $\sigma = 2$.
  3. $\hat{x}_{2,1} = (6 - 4) / 2 = +1$.
  4. $y_{2,1} = 3(1) + (-2) = 1$.

Notice that the exact same number ($6$) receives opposite signs depending on whether you normalize across the row or down the column.

**Trainable parameters.** For a layer with $H$ features, **both** LayerNorm and BatchNorm learn one scale $\gamma_i$ and one shift $\beta_i$ per feature, adding $2H$ trainable parameters (for example, $2 \times 256 = 512$ when $H = 256$). BatchNorm also stores a running mean and running variance ($H$ values each) for inference, but those are non-trainable tracking buffers, not parameters updated by gradient descent.

{{pyq:6406531859499}}

{{pyq:6406531863525}}

{{widget:norm}}

## Design choices in a language model

When an exam asks which items are valid design choices for building a transformer language model, keep two groups:
- **Architectural choices** (affect model structure, parameter count, and compute): number of layers, hidden width $d_{\text{model}}$, number of attention heads $h$, vocabulary size $\lvert \mathcal{V} \rvert$, and normalization type or placement (LayerNorm versus RMSNorm, pre-norm versus post-norm).
- **Training choices** (affect optimization and convergence): learning rate schedule (such as warmup followed by cosine decay), optimizer, and batch size.

Ignore cosmetic engineering details like source-code font style, editor theme, or variable names. They change neither the computation nor the learned weights.

{{pyq:6406531422518}}

## Do not lose marks here

- **Forgetting** $W^O$ **in MHA**: Total MHA weights without bias are $4 d_{\text{model}}^2$, not $3 d_{\text{model}}^2$. Do not multiply $d_{\text{model}}^2$ by $h$ either; $h \cdot d_k$ already equals $d_{\text{model}}$.
- **Counting one FFN matrix instead of two**: An FFN expands and contracts, so without bias it is $2 d_{\text{model}} d_{\text{ff}}$, not $d_{\text{model}} d_{\text{ff}}$. Check whether biases ($+ d_{\text{ff}} + d_{\text{model}}$) are requested.
- **Wrong positional embedding count**: Learned positional embeddings cost $T \times d_{\text{model}}$ (once, not multiplied by $N$ layers). Fixed sinusoidal encodings cost $0$.
- **Wording trap on "distinct sets"**: When asked for distinct sets of $(W_Q, W_K, W_V)$ across $6$ layers and $8$ heads, the official September 2025 key counts individual matrices: $6 \times 8 \times 3 = 144$, not $48$ trios.
- **Normalizing along the wrong axis**: LayerNorm normalizes each **row** (sample across features). BatchNorm normalizes each **column** (feature across samples).
- **Sample variance instead of population variance**: Divide by $H$ (or $B$), not $H - 1$ (or $B - 1$). On $[6, 10]$, dividing by $1$ gives $\hat{x} = -0.7071$ instead of $-1$.
- **Wrong norm parameter count**: Both LayerNorm and BatchNorm have $2H$ trainable parameters ($\gamma$ and $\beta$), not $H$ and not $0$. Do not count BatchNorm's running mean and running variance as trainable (that would wrongly give $4H$).
- **Mixing up decoder sub-layers and masks**: Masked self-attention is masked in **every** decoder layer, not only layer 1. Cross-attention takes $Q$ from the decoder and $K, V$ from the encoder, and needs no causal mask (only source padding masking).
- **Confusing `+` circles with Add & Norm**: The `+` below attention adds positional encoding to embeddings. Only boxes receiving a curved residual skip arrow are Add & Norm layers ($5$ total for $N = 1$ encoder + $N = 1$ decoder).

## Two-minute recap

- Encoder block has 2 sub-layers (unmasked self-attention, FFN); decoder block has 3 (masked self-attention, cross-attention, FFN); each sub-layer ends in Add & Norm.
- In cross-attention, $Q$ comes from the decoder and $K, V$ come from the encoder final output; every decoder self-attention layer applies a causal mask.
- Both encoder and decoder use token embeddings and positional encodings; learned positional tables cost $T \times d_{\text{model}}$, fixed sinusoidal costs $0$.
- MHA weights without bias: $3 d_{\text{model}}^2$ for $Q, K, V$ plus $d_{\text{model}}^2$ for $W^O$, giving $4 d_{\text{model}}^2$ total (independent of $h$ when $d_k = d_{\text{model}} / h$).
- FFN weights: $2 d_{\text{model}} d_{\text{ff}}$ without bias, or $2 d_{\text{model}} d_{\text{ff}} + d_{\text{ff}} + d_{\text{model}}$ with bias; base ratio ($d_{\text{ff}} = 4 d_{\text{model}}$) is roughly $1 : 2 : 3$ for MHA : FFN : encoder block.
- LayerNorm normalizes each row across features (safe at batch size 1); BatchNorm normalizes each column across samples (fails at batch size 1 during training).
- Use population variance (divide by $H$ or $B$), then compute $y = \gamma \hat{x} + \beta$; both LayerNorm and BatchNorm add $2H$ trainable parameters.
- Valid LM design choices include both architectural settings (layers, vocabulary size, norm type) and training settings (learning rate schedule).

## Key terms

- **Encoder block**: A Transformer layer with two sub-layers (unmasked multi-head self-attention and a position-wise FFN), each followed by Add & Norm.
- **Decoder block**: A Transformer layer with three sub-layers (masked self-attention, cross-attention, and FFN), each followed by Add & Norm.
- **Add & Norm**: A wrapper that adds a sub-layer's input via a residual skip connection and applies Layer Normalization.
- **Masked multi-head self-attention**: Decoder self-attention that applies a causal mask so each token cannot attend to future target positions.
- **Cross-attention**: Attention where queries come from the decoder and keys and values come from the final output of the encoder.
- **Padding mask**: An attention mask that hides `<PAD>` filler tokens so softmax assigns them zero weight.
- **Causal mask**: A look-ahead attention mask that hides future positions during autoregressive decoding and training.
- **Output projection matrix**: The single matrix $W^O$ of shape $d_{\text{model}} \times d_{\text{model}}$ that mixes concatenated head outputs back into model width.
- **Position-wise feed-forward network**: A two-layer MLP with a nonlinear activation applied identically and independently to each token vector.
- **Token embedding matrix**: A lookup table of size $\lvert \mathcal{V} \rvert \times d_{\text{model}}$ mapping each vocabulary token ID to a learned vector.
- **Learned positional embedding**: A lookup table of size $T \times d_{\text{model}}$ storing a trainable vector for each sequence position.
- **Sinusoidal positional encoding**: A fixed mathematical position vector that adds zero trainable parameters to the model.
- **Layer Normalization**: Normalization computed across the features of each single sample, followed by learned scale $\gamma$ and shift $\beta$.
- **Batch Normalization**: Normalization computed across all samples in a mini-batch for each feature, followed by learned scale $\gamma$ and shift $\beta$.
- **Running statistics**: Non-trainable moving mean and variance buffers stored by Batch Normalization for use during inference.
