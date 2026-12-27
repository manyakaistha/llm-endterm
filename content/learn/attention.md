Self-attention lets each token look at other tokens and blend their information into a new vector. It powers BERT, GPT, and every modern Transformer. The exam tests hand calculations, matrix shapes, causal and prefix masks, and counting scores, links, and tensor elements.

:::pre You need
- Vectors, matrix multiplication, transpose ($K^\top$), and powers: see [the maths page](learn-foundations.html).
- Exponentials ($e^x$), softmax, and basic variance intuition: covered briefly below and in [the maths page](learn-foundations.html).
- Big-O notation ($T^2$) and bytes (`float32` = 4 bytes = 32 bits): see [the maths page](learn-foundations.html).
- Token embeddings: each input token is mapped to a row vector of length $d_{\text{model}}$ before attention runs.
:::

## What gets asked

Counts cover the 7 end-term papers from May 2025 to May 2026.

| Pattern | Papers | Marks | Per part | Task |
| :--- | :---: | :---: | :---: | :--- |
| Attention by hand | 2/7 | 10 | 2 to 3 | Compute $O = (AV)W_O$ or reordered scores |
| Counting scores and links | 2/7 | 9 | 3 | Count scores, BERT vs GPT links, or volume |
| Causal masks | 3/7 | 6 | 2 | Decoder masking and $0 / -\infty$ matrices |
| Prefix masks | 2/7 | 4 | 2 | Non-infinity entries in Prefix LM |

Matrix shapes appeared in both January 2024 end-term papers (4 questions, 14 marks) and four January 2026 quiz questions. Later pages on [Transformers](learn-transformer.html), [fast attention](learn-fastattn.html), and the [KV cache](learn-kvcache.html) build directly on them.

## How self-attention works from zero

Picture a library search. Each token turns its embedding vector into three roles: a **query** ($\boldsymbol{q}$, what it is looking for), a **key** ($\boldsymbol{k}$, the label on its shelf), and a **value** ($\boldsymbol{v}$, the content inside the book). To update token $i$, self-attention compares $\boldsymbol{q}_i$ against every key $\boldsymbol{k}_j$ in the sequence, converts those similarity scores into weights that sum to $1$, and returns the weighted average of all value vectors $\boldsymbol{v}_j$.

### Quick refresher: dot product and row-wise softmax

Two operations drive every hand calculation:

1. **Dot product** measures how aligned two vectors of the same length are. Multiply matching positions and add them up:
   $$[2, -1, 3] \cdot [1, 4, 0.5] = 2(1) + (-1)(4) + 3(0.5) = 2 - 4 + 1.5 = -0.5$$
   Larger positive dot products mean higher similarity. Orthogonal vectors give $0$.

2. **Softmax** turns a row of raw real scores $[s_1, \dots, s_T]$ into positive probabilities that sum to $1$:
   $$\operatorname{softmax}(s)_j = \frac{e^{s_j}}{\sum_{m=1}^{T} e^{s_m}}$$
   For scores $[1, 2, 0]$, the exponentials are $[e^1, e^2, e^0] \approx [2.7183, 7.3891, 1.0000]$. Their sum is $11.1074$. Dividing each entry by $11.1074$ gives $[0.2447, 0.6652, 0.0900]$. The biggest score ($2$) receives the biggest weight ($0.6652$), and the order is strictly preserved.

### The scaled dot-product attention equations

Stack $T$ token embeddings as rows of $X \in \mathbb{R}^{T \times d_{\text{model}}}$. Using learned weight matrices $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}$, and $W_O \in \mathbb{R}^{d_v \times d_{\text{model}}}$:

$$Q = X W_Q, \qquad K = X W_K, \qquad V = X W_V$$
$$S = \frac{Q K^\top}{\sqrt{d_k}}, \qquad A = \operatorname{softmax}(S)\text{ (row-wise)}$$
$$Z = A V, \qquad O = Z W_O$$

- $Q, K, V$ are the query, key, and value matrices (one row per token).
- $S$ holds the scaled **attention logits** (pre-softmax scores). Entry $S_{ij}$ scores query token $i$ attending to key token $j$.
- $A$ is the **attention weight matrix**. Softmax runs **across each row**, so every row sums to $1$. Columns do not have to sum to $1$.
- $Z = AV$ is the **context matrix** (weighted sum of value rows).
- $O = ZW_O$ is the final **output projection** of the attention layer.

:::note Row-vector vs column-vector convention
Most end-term papers stack tokens as **rows** ($X \in \mathbb{R}^{T \times d_{\text{model}}}$, giving $QK^\top$ and $AVW_O$). A few quiz questions stack tokens as **columns** ($X \in \mathbb{R}^{d_{\text{model}} \times T}$, writing $Q = W_Q X$, $Q^\top K$, and multiplying by $V^\top$). Both compute the exact same pairwise dot products; check the shape of $X$ in the prompt first.
:::

### Why divide by $\sqrt{d_k}$

Suppose the entries of $\boldsymbol{q}$ and $\boldsymbol{k}$ are independent with mean $0$ and variance $1$. Their dot product sums $d_k$ such products, so its variance is $d_k$ (standard deviation $\sqrt{d_k}$). For $d_k = 64$, typical raw scores swing near $\pm 8$. Large gaps push softmax into **saturation** near $0$ and $1$, where the slope $p(1-p)$ vanishes and training stalls. Compare two 2-element scores:

- Unscaled spread of $8$: $\operatorname{softmax}([8, 0]) = [0.999665, 0.000335]$, slope $p(1-p) = 0.000335$.
- Scaled spread of $1$: $\operatorname{softmax}([1, 0]) = [0.731059, 0.268941]$, slope $p(1-p) = 0.196612$.

Dividing by $\sqrt{d_k}$ rescales the variance back to $1$, keeping gradients healthy and avoiding overflow in $e^x$. It does not change matrix shapes, parameter counts, or vector lengths, and it is not what makes rows sum to $1$ (softmax does that).

### Full worked numeric example

Take the 3-token input sequence `"cat chased mice"` ($T = 3$, $d_{\text{model}} = 2$, $d_k = d_v = 2$) with no positional encodings:

$$X = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 0 & 2 \end{bmatrix}, \quad W_Q = \begin{bmatrix} 1 & 0.5 \\ 0 & 1 \end{bmatrix}, \quad W_K = \begin{bmatrix} 1 & 0 \\ 0.5 & 1 \end{bmatrix}, \quad W_V = \begin{bmatrix} 0.5 & 1 \\ 1 & 0 \end{bmatrix}, \quad W_O = \begin{bmatrix} 0.5 & 1 \\ 1 & -0.5 \end{bmatrix}$$

**Step 1. Project to** $Q, K, V$.
$$Q = XW_Q = \begin{bmatrix} 1 & 0.5 \\ 1 & 1.5 \\ 0 & 2 \end{bmatrix}, \quad K = XW_K = \begin{bmatrix} 1 & 0 \\ 1.5 & 1 \\ 1 & 2 \end{bmatrix}, \quad V = XW_V = \begin{bmatrix} 0.5 & 1 \\ 1.5 & 1 \\ 2 & 0 \end{bmatrix}$$

**Step 2. Compute raw scores** $QK^\top$.
For example, row 1 (`chased`, $[1, 1.5]$) times column 2 (`mice`, $[1, 2]$) is $1(1) + 1.5(2) = 4$.
$$QK^\top = \begin{bmatrix} 1 & 2 & 2 \\ 1 & 3 & 4 \\ 0 & 2 & 4 \end{bmatrix}$$

**Step 3. Scale by** $\sqrt{d_k} = \sqrt{2} \approx 1.4142$.
$$S = \frac{QK^\top}{\sqrt{2}} \approx \begin{bmatrix} 0.7071 & 1.4142 & 1.4142 \\ 0.7071 & 2.1213 & 2.8284 \\ 0 & 1.4142 & 2.8284 \end{bmatrix}$$

**Step 4. Apply row-wise softmax to get** $A$.
- Row 0 (`cat`): exponentials $[2.0281, 4.1133, 4.1133]$, sum $10.2547 \implies [0.1978, 0.4011, 0.4011]$.
- Row 1 (`chased`): exponentials $[2.0281, 8.3421, 16.9188]$, sum $27.2890 \implies [0.0743, 0.3057, 0.6200]$.
- Row 2 (`mice`): exponentials $[1.0000, 4.1133, 16.9188]$, sum $22.0321 \implies [0.0454, 0.1867, 0.7679]$.

Notice every row sums to $1.0000$. Column 2 sums to $1.7890$, which is completely valid.

**Step 5. Compute the final vector for `"chased"` (row 1).**
First take the weighted sum of rows of $V$ using row 1 of $A$:
$$\boldsymbol{z}_1 = 0.0743[0.5, 1] + 0.3057[1.5, 1] + 0.6200[2, 0]$$
- First entry: $0.03715 + 0.45855 + 1.2400 = 1.7357$.
- Second entry: $0.0743 + 0.3057 + 0 = 0.3800$.

Now apply $W_O$:
$$\boldsymbol{o}_1 = [1.7357, 0.3800] \begin{bmatrix} 0.5 & 1 \\ 1 & -0.5 \end{bmatrix} = [1.7357(0.5) + 0.3800(1),\; 1.7357(1) + 0.3800(-0.5)] = [1.2479, 1.5457]$$
The sum of its elements is $1.2479 + 1.5457 = 2.7936$ (unrounded arithmetic gives $2.7935$).

**Exam shortcut:** if a question gives you $A$ and asks for one word's output, skip $W_Q$ and $W_K$. Build $X$ in **sentence order**, compute $V = XW_V$, pick that word's row in $A$, multiply by $V$, then by $W_O$.

{{widget:attention}}

{{pyq:6406531422523}}

### Order does not matter without positions or masks

Without positional encodings (vectors that inject word position, covered on [the positions page](learn-positions.html)) or a causal mask, self-attention is **permutation equivariant**. Shuffling the input tokens shuffles the rows and columns of $A$ in the same way, leaving the attention weight between any pair of words unchanged.

Verify on `"mice cat chased"` above: each word keeps the exact same $\boldsymbol{q}$ and $\boldsymbol{k}$, and the softmax denominator sums over the same three keys in a new order. In `"cat chased mice"`, `cat` $\to$ `mice` is $A_{0,2} = 0.4011$. In `"mice cat chased"`, `cat` moves to row $1$ and `mice` to column $0$, and $A'_{1,0}$ is still $0.4011$. Do not answer $-1$ ("insufficient information") when a question asks for an attention score on a reordered sentence with no positional encodings.

{{pyq:6406531425143}}

## Matrix shapes and multi-head splits

To check any matrix multiplication, line up $(m \times n)(n \times p) = (m \times p)$. The inner dimensions must match; the outer dimensions survive.

<figure><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 250" width="700" height="250" role="img" aria-label="Self-attention data flow and matrix shapes from X through Q, K, V, scores, softmax, context Z, and output O"><defs><marker id="arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#8b99a9"/></marker></defs><rect x="0" y="0" width="700" height="250" fill="#141b23" rx="8"/><rect x="14" y="92" width="84" height="66" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="56" y="120" text-anchor="middle" fill="#e9eef4" font-size="17" font-weight="600">X</text><text x="56" y="143" text-anchor="middle" fill="#b4c0cd" font-size="15">T × d</text><path d="M 98 110 L 122 110 L 122 46 L 142 46" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr1)"/><path d="M 98 125 L 142 125" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr1)"/><path d="M 98 140 L 122 140 L 122 204 L 142 204" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr1)"/><rect x="146" y="14" width="112" height="64" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/><text x="202" y="42" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Q = XW<tspan dy="4" font-size="12">Q</tspan></text><text x="202" y="65" text-anchor="middle" fill="#86c5ff" font-size="15">T × d<tspan dy="3" font-size="12">k</tspan></text><rect x="146" y="93" width="112" height="64" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/><text x="202" y="121" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">K = XW<tspan dy="4" font-size="12">K</tspan></text><text x="202" y="144" text-anchor="middle" fill="#86c5ff" font-size="15">T × d<tspan dy="3" font-size="12">k</tspan></text><rect x="146" y="172" width="112" height="64" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/><text x="202" y="200" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">V = XW<tspan dy="4" font-size="12">V</tspan></text><text x="202" y="223" text-anchor="middle" fill="#f2c57c" font-size="15">T × d<tspan dy="3" font-size="12">v</tspan></text><path d="M 258 46 L 284 46 L 284 74 L 302 74" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr1)"/><path d="M 258 125 L 284 125 L 284 96 L 302 96" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr1)"/><rect x="306" y="48" width="126" height="74" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="369" y="75" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">QK<tspan dy="-6" font-size="12">T</tspan><tspan dy="6"> / √d</tspan><tspan dy="3" font-size="12">k</tspan></text><text x="369" y="99" text-anchor="middle" fill="#b4c0cd" font-size="15">scores (S)</text><text x="369" y="116" text-anchor="middle" fill="#86c5ff" font-size="15">T × T</text><path d="M 432 85 L 456 85" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr1)"/><rect x="460" y="48" width="110" height="74" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="515" y="77" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">softmax</text><text x="515" y="98" text-anchor="middle" fill="#b4c0cd" font-size="15">row-wise A</text><text x="515" y="116" text-anchor="middle" fill="#86c5ff" font-size="15">T × T</text><path d="M 515 122 L 515 148 L 492 148 L 492 168" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr1)"/><path d="M 258 204 L 424 204" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr1)"/><rect x="428" y="172" width="118" height="64" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/><text x="487" y="199" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Z = A V</text><text x="487" y="222" text-anchor="middle" fill="#f2c57c" font-size="15">T × d<tspan dy="3" font-size="12">v</tspan></text><path d="M 546 204 L 574 204" fill="none" stroke="#8b99a9" stroke-width="1.6" marker-end="url(#arr1)"/><rect x="578" y="172" width="108" height="64" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="632" y="199" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">O = ZW<tspan dy="4" font-size="12">O</tspan></text><text x="632" y="222" text-anchor="middle" fill="#b4c0cd" font-size="15">T × d</text><text x="369" y="28" text-anchor="middle" fill="#86c5ff" font-size="15">d<tspan dy="3" font-size="12">q</tspan><tspan dy="-3"> = d</tspan><tspan dy="3" font-size="12">k</tspan><tspan dy="-3"> required; d</tspan><tspan dy="3" font-size="12">v</tspan><tspan dy="-3"> is free</tspan></text></svg><figcaption>Single-head self-attention shapes with $d = d_{\text{model}}$. Queries and keys must share width $d_k$; values can use any width $d_v$.</figcaption></figure>

Two constraints decide almost every shape question:

1. **In** $QK^\top$, **only** $d_q = d_k$ **is required.** Multiplying $(T \times d_q)$ by $(d_k \times T)$ cancels the inner dimension and outputs $(T \times T)$. The score matrix reveals **only** the sequence length $T$, never $d_k$ or $d_{\text{model}}$.
2. **The value width** $d_v$ **is independent of** $d_q$ **and** $d_k$. Because $A$ is $(T \times T)$ and $V$ is $(T \times d_v)$, $AV$ works for any positive integer $d_v$. Implementations often set $d_q = d_k = d_v$ for convenience, not because the math forces it.

In **Multi-Head Attention**, $h$ heads run in parallel with smaller per-head width $d_k = d_v = d_{\text{model}} / h$. For example, if $T = 6$, $d_{\text{model}} = 128$, and $h = 4$:

| Tensor | Formula | Shape |
| :--- | :--- | :--- |
| Input $X$ | One row per token | $6 \times 128$ |
| Per-head $W_Q^i, W_K^i, W_V^i$ | Split width $128 / 4 = 32$ | $128 \times 32$ |
| Per-head $Q_i, K_i, V_i$ | $X W^i$ | $6 \times 32$ |
| Attention weights $A_i$ | $\operatorname{softmax}(Q_i K_i^\top / \sqrt{32})$ | $6 \times 6$ |
| Per-head output $Z_i$ | $A_i V_i$ | $6 \times 32$ |
| Concatenated heads | Stitch $h = 4$ heads side by side | $6 \times 128$ |
| Output projection $W_O$ | Mix across heads | $128 \times 128$ |
| Final layer output $O$ | Same shape as input | $6 \times 128$ |

Concatenating all $h$ heads restores $T \times d_{\text{model}}$; it does **not** multiply $d_{\text{model}}$ by $h$. Likewise, stacking $N$ encoder or decoder layers preserves shape $T \times d_{\text{model}}$ (or $B \times T \times d_{\text{model}}$ with batch size $B$) because every layer feeds residual connections of the same width. See [the Transformer page](learn-transformer.html) for parameter counts and the feed-forward block that follows.

{{pyq:6406531961498}}

{{pyq:640653820872}}

## Causal masks for autoregressive decoding

An **encoder** (such as BERT) reads the full input at once using **bidirectional** self-attention: every real token attends to both earlier and later real tokens. It may use a padding mask to ignore empty filler tokens, but it does **not** hide future real tokens.

An **autoregressive decoder** (such as GPT) generates one token at a time. During training, all target tokens are fed in parallel for speed, so the decoder adds a **causal mask** (look-ahead mask) $M$ before softmax so position $i$ can never peek at future positions $j > i$:

$$A = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right), \qquad M_{ij} = \begin{cases} 0 & \text{if } j \le i \text{ (allowed)} \\ -\infty & \text{if } j > i \text{ (blocked)} \end{cases}$$

Because $e^{-\infty} = 0$, every future entry gets weight $0$ after softmax. Each token **can** attend to itself ($j = i$, the main diagonal holds $0$).

### Worked example: why mask with $-\infty$ before softmax

Take row 3 (token 3, 1-indexed) of a 4-token raw score matrix: $[1.5, 0.5, 2.5, 3.0]$. Token 4 is in the future, so it must be blocked. Compare three ways of handling position 4:

| Method | Pre-softmax row | Exponentials | Sum | Output row | Problem |
| :--- | :--- | :--- | :---: | :--- | :--- |
| Unmasked | $[1.5, 0.5, 2.5, 3.0]$ | $[4.4817, 1.6487, 12.1825, 20.0855]$ | $38.3984$ | $[0.1167, 0.0429, 0.3173, 0.5231]$ | Leaks token 4 |
| Add $-\infty$ before softmax | $[1.5, 0.5, 2.5, -\infty]$ | $[4.4817, 1.6487, 12.1825, 0]$ | $18.3129$ | $[0.2447, 0.0900, 0.6652, 0]$ | Correct |
| Set score to `0` before softmax | $[1.5, 0.5, 2.5, 0]$ | $[4.4817, 1.6487, 12.1825, 1]$ | $19.3129$ | $[0.2321, 0.0854, 0.6308, 0.0518]$ | Wrong: $e^0 = 1$ leaks $5.18\%$ |
| Multiply by `0` after softmax | $[1.5, 0.5, 2.5, 3.0]$ | $[4.4817, 1.6487, 12.1825, 20.0855]$ | $38.3984$ | $[0.1167, 0.0429, 0.3173, 0]$ | Wrong: sums to $0.4769$ |

Masking **after** softmax fails for two reasons: every row before the last sums to less than $1$, and the future score ($3.0$) sits inside the denominator ($38.3984$), so changing token 4 still changes token 3's weights on past tokens. Only the final token ($i = T$) matches true causal attention because it has no future keys.

:::trap Checking whether a causal attention matrix is valid
A matrix is valid for causal attention only if **all three** hold: (1) every entry strictly above the main diagonal ($j > i$) is $0$, (2) every entry is $\ge 0$, and (3) every single row sums to $1$. Checking only the upper triangle misses broken row sums. Also count `[BOS]` as index $0$ when a question uses zero-based indexing.
:::

{{pyq:6406532124837}}

{{pyq:6406531425135}}

## Prefix masks for understanding plus generation

A **Prefix Language Model (Prefix LM)** blends both masks inside a single sequence of length $T$. The first $P$ tokens form a task **prefix** (such as a prompt or instruction), and the remaining $T - P$ tokens form the **target** written left to right:

- **Prefix rows** ($1 \le i \le P$): attend **bidirectionally** to all prefix tokens ($1 \le j \le P$), and block the target ($j > P$ gets $-\infty$).
- **Target rows** ($P < i \le T$): attend **causally** to the entire prefix plus all target tokens up to $i$ ($1 \le j \le i$), and block future tokens ($j > i$ gets $-\infty$).

<figure><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 265" width="700" height="265" role="img" aria-label="Comparison of 5 by 5 attention masks for Bidirectional Encoder, Causal GPT Decoder, and Prefix LM with prefix length 2"><rect x="0" y="0" width="700" height="265" fill="#141b23" rx="8"/><text x="122" y="28" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Bidirectional (T = 5)</text><text x="350" y="28" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Causal (T = 5)</text><text x="578" y="28" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Prefix LM (T = 5, P = 2)</text><g font-size="15" text-anchor="middle" dominant-baseline="central"><rect x="42" y="42" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="58" y="58" fill="#86c5ff">0</text><rect x="74" y="42" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="90" y="58" fill="#86c5ff">0</text><rect x="106" y="42" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="122" y="58" fill="#86c5ff">0</text><rect x="138" y="42" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="154" y="58" fill="#86c5ff">0</text><rect x="170" y="42" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="186" y="58" fill="#86c5ff">0</text><rect x="42" y="74" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="58" y="90" fill="#86c5ff">0</text><rect x="74" y="74" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="90" y="90" fill="#86c5ff">0</text><rect x="106" y="74" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="122" y="90" fill="#86c5ff">0</text><rect x="138" y="74" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="154" y="90" fill="#86c5ff">0</text><rect x="170" y="74" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="186" y="90" fill="#86c5ff">0</text><rect x="42" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="58" y="122" fill="#86c5ff">0</text><rect x="74" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="90" y="122" fill="#86c5ff">0</text><rect x="106" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="122" y="122" fill="#86c5ff">0</text><rect x="138" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="154" y="122" fill="#86c5ff">0</text><rect x="170" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="186" y="122" fill="#86c5ff">0</text><rect x="42" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="58" y="154" fill="#86c5ff">0</text><rect x="74" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="90" y="154" fill="#86c5ff">0</text><rect x="106" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="122" y="154" fill="#86c5ff">0</text><rect x="138" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="154" y="154" fill="#86c5ff">0</text><rect x="170" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="186" y="154" fill="#86c5ff">0</text><rect x="42" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="58" y="186" fill="#86c5ff">0</text><rect x="74" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="90" y="186" fill="#86c5ff">0</text><rect x="106" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="122" y="186" fill="#86c5ff">0</text><rect x="138" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="154" y="186" fill="#86c5ff">0</text><rect x="170" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="186" y="186" fill="#86c5ff">0</text></g><text x="122" y="222" text-anchor="middle" fill="#b4c0cd" font-size="15">25 allowed</text><g font-size="15" text-anchor="middle" dominant-baseline="central"><rect x="270" y="42" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="286" y="58" fill="#86c5ff">0</text><rect x="302" y="42" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="318" y="58" fill="#8b99a9">-∞</text><rect x="334" y="42" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="350" y="58" fill="#8b99a9">-∞</text><rect x="366" y="42" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="382" y="58" fill="#8b99a9">-∞</text><rect x="398" y="42" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="414" y="58" fill="#8b99a9">-∞</text><rect x="270" y="74" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="286" y="90" fill="#86c5ff">0</text><rect x="302" y="74" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="318" y="90" fill="#86c5ff">0</text><rect x="334" y="74" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="350" y="90" fill="#8b99a9">-∞</text><rect x="366" y="74" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="382" y="90" fill="#8b99a9">-∞</text><rect x="398" y="74" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="414" y="90" fill="#8b99a9">-∞</text><rect x="270" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="286" y="122" fill="#86c5ff">0</text><rect x="302" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="318" y="122" fill="#86c5ff">0</text><rect x="334" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="350" y="122" fill="#86c5ff">0</text><rect x="366" y="106" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="382" y="122" fill="#8b99a9">-∞</text><rect x="398" y="106" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="414" y="122" fill="#8b99a9">-∞</text><rect x="270" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="286" y="154" fill="#86c5ff">0</text><rect x="302" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="318" y="154" fill="#86c5ff">0</text><rect x="334" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="350" y="154" fill="#86c5ff">0</text><rect x="366" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="382" y="154" fill="#86c5ff">0</text><rect x="398" y="138" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="414" y="154" fill="#8b99a9">-∞</text><rect x="270" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="286" y="186" fill="#86c5ff">0</text><rect x="302" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="318" y="186" fill="#86c5ff">0</text><rect x="334" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="350" y="186" fill="#86c5ff">0</text><rect x="366" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="382" y="186" fill="#86c5ff">0</text><rect x="398" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="414" y="186" fill="#86c5ff">0</text></g><text x="350" y="222" text-anchor="middle" fill="#b4c0cd" font-size="15">15 allowed, 10 masked</text><g font-size="15" text-anchor="middle" dominant-baseline="central"><rect x="498" y="42" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="514" y="58" fill="#86c5ff">0</text><rect x="530" y="42" width="32" height="32" fill="#2c261b" stroke="#f2c57c" stroke-width="1.8"/><text x="546" y="58" fill="#f2c57c" font-weight="600">0</text><rect x="562" y="42" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="578" y="58" fill="#8b99a9">-∞</text><rect x="594" y="42" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="610" y="58" fill="#8b99a9">-∞</text><rect x="626" y="42" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="642" y="58" fill="#8b99a9">-∞</text><rect x="498" y="74" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="514" y="90" fill="#86c5ff">0</text><rect x="530" y="74" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="546" y="90" fill="#86c5ff">0</text><rect x="562" y="74" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="578" y="90" fill="#8b99a9">-∞</text><rect x="594" y="74" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="610" y="90" fill="#8b99a9">-∞</text><rect x="626" y="74" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="642" y="90" fill="#8b99a9">-∞</text><rect x="498" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="514" y="122" fill="#86c5ff">0</text><rect x="530" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="546" y="122" fill="#86c5ff">0</text><rect x="562" y="106" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="578" y="122" fill="#86c5ff">0</text><rect x="594" y="106" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="610" y="122" fill="#8b99a9">-∞</text><rect x="626" y="106" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="642" y="122" fill="#8b99a9">-∞</text><rect x="498" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="514" y="154" fill="#86c5ff">0</text><rect x="530" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="546" y="154" fill="#86c5ff">0</text><rect x="562" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="578" y="154" fill="#86c5ff">0</text><rect x="594" y="138" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="610" y="154" fill="#86c5ff">0</text><rect x="626" y="138" width="32" height="32" fill="#171e27" stroke="#425164" stroke-width="1"/><text x="642" y="154" fill="#8b99a9">-∞</text><rect x="498" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="514" y="186" fill="#86c5ff">0</text><rect x="530" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="546" y="186" fill="#86c5ff">0</text><rect x="562" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="578" y="186" fill="#86c5ff">0</text><rect x="594" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="610" y="186" fill="#86c5ff">0</text><rect x="626" y="170" width="32" height="32" fill="#1e2732" stroke="#86c5ff" stroke-width="1"/><text x="642" y="186" fill="#86c5ff">0</text></g><text x="578" y="222" text-anchor="middle" fill="#b4c0cd" font-size="15">16 allowed, 9 masked</text><text x="350" y="248" text-anchor="middle" fill="#b4c0cd" font-size="15"><tspan fill="#86c5ff">0 = allowed</tspan>   ·   <tspan fill="#8b99a9">-∞ = blocked</tspan>   ·   <tspan fill="#f2c57c">extra prefix link</tspan></text></svg><figcaption>Additive mask matrices $M$ for $T = 5$. Prefix LM adds the strictly upper triangle of the $P \times P$ prefix block to the causal mask.</figcaption></figure>

Counting **non-infinity (allowed)** entries gives:

$$\text{Allowed} = P^2 + \sum_{i=P+1}^{T} i = \frac{T(T+1)}{2} + \frac{P(P-1)}{2}$$

**Worked example** ($T = 8, P = 3$):
- Method 1 (block + target rows): prefix block is $3^2 = 9$. Target rows $4, 5, 6, 7, 8$ add $4 + 5 + 6 + 7 + 8 = 30$. Total $= 9 + 30 = 39$.
- Method 2 (causal shortcut): pure causal count is $\frac{8 \times 9}{2} = 36$. Extra upper-triangular prefix entries are $\frac{3 \times 2}{2} = 3$. Total $= 36 + 3 = 39$.

See [the BERT and GPT page](learn-bertgpt.html) and [the T5 and BART page](learn-t5bart.html) for which pretrained models use bidirectional, causal, and prefix objectives.

{{widget:mask}}

{{pyq:6406531863542}}

## Counting scores, links, masked cells, and tensor volume

Every counting question reduces to one line from this table. Here $B$ is batch size, $T$ is padded sequence length, $h$ is number of heads, $L$ is number of layers, $P$ is prefix length, and $d_{\text{model}}$ is embedding width.

| Quantity | Formula | Why |
| :--- | :--- | :--- |
| Scalar scores (batch, $h$ heads, 1 layer) | $B \times h \times T^2$ | Each sequence and head has its own $T \times T$ score matrix |
| Extra scores from adding heads $h_1 \to h_2$ | $B \times (h_2 - h_1) \times T^2$ | Subtract the original total when asked for **additional** scores |
| Score memory (bytes, `float32`) | $B \times h \times T^2 \times 4$ | One `float32` takes $32 / 8 = 4$ bytes |
| Allowed bidirectional links (BERT, $L$ layers) | $L \times T^2$ | Every token attends to all $T$ tokens in every layer |
| Allowed causal links (GPT, $L$ layers) | $L \times \frac{T(T+1)}{2}$ | Lower triangle **including** the main diagonal |
| Masked ($-\infty$) entries in 1 causal mask | $\frac{T(T-1)}{2}$ | Strictly upper triangle above the main diagonal |
| Non-infinity entries in 1 Prefix LM mask | $\frac{T(T+1)}{2} + \frac{P(P-1)}{2}$ | Causal mask plus strictly upper triangle of $P \times P$ prefix |
| Final encoder/decoder output volume | $B \times T \times d_{\text{model}}$ | Layers $L$ and heads $h$ do not change output shape; padding stays |

**Worked example** ($B = 6, h = 4, T = 16, d_{\text{model}} = 256$):
- Single head, one sentence: $16^2 = 256$ scores.
- Single head across the batch: $6 \times 256 = 1{,}536$ scores (never $(6 \times 16)^2 = 9{,}216$; sentences do not attend across batch rows).
- All 4 heads across the batch: $6 \times 4 \times 256 = 6{,}144$ scores. Doubling $h$ from $4$ to $8$ adds $6{,}144$ more scores (new total $12{,}288$; a $100\%$ increase, not $200\%$).
- Memory in `float32`: $6{,}144 \times 4 = 24{,}576$ bytes ($24.576$ KB at $1\text{ KB} = 10^3$ bytes).
- One causal mask: $\frac{16 \times 17}{2} = 136$ allowed links and $\frac{16 \times 15}{2} = 120$ masked ($-\infty$) entries. Check: $136 + 120 = 256 = 16^2$.
- Final output tensor volume: $6 \times 16 \times 256 = 24{,}576$ elements.

Notice why $T^2$ matters at long contexts: doubling sequence length quadruples the score matrix. That quadratic cost drives [fast attention](learn-fastattn.html) and the [KV cache](learn-kvcache.html).

{{pyq:6406532136802}}

{{pyq:6406532136797}}

## Do not lose marks here

- **Vocabulary order vs sentence order:** use the word's position in the input sentence, not its index in $E$.
- **Forgetting** $W_O$: when $W_O$ is given, compute $O = (AV)W_O$, not $Z = AV$.
- **Masking with `0` or after softmax:** pre-softmax `0` leaves $e^0 = 1 > 0$; post-softmax masking leaks future logits in the denominator and breaks row sums.
- **Causal diagonal and** $\arg\max$: allowed links are $\frac{T(T+1)}{2}$, masked $-\infty$ cells are $\frac{T(T-1)}{2}$, and the highest causal weight uses only columns $j \le i$.
- **Prefix LM count:** add $\frac{P(P-1)}{2}$ to the causal count $\frac{T(T+1)}{2}$.
- **Batch score count:** compute $B \times h \times T^2$, never $(B \times T)^2$.
- **Volume distractors:** output volume is $B \times T \times d_{\text{model}}$; keep padding, ignore $L$ and $h$.
- **Head concatenation and** $d_v$: concat restores $d_{\text{model}}$ (not $h \cdot d_{\text{model}}$); $d_q = d_k$ is forced, $d_v$ is free.
- **Percent increase:** doubling $32$ MB to $64$ MB is a $100\%$ increase, not $200\%$.

## Two-minute recap

- Scaled dot-product attention computes $Q = XW_Q$, $K = XW_K$, $V = XW_V$, $A = \operatorname{softmax}(QK^\top / \sqrt{d_k})$ row-wise, $Z = AV$, and $O = ZW_O$.
- Dividing by $\sqrt{d_k}$ resets dot-product variance from $d_k$ back to $1$ so softmax does not saturate and kill gradients.
- Without positional encodings or causal masks, reordering input words leaves every pair's attention weight unchanged (permutation equivariance).
- $QK^\top$ has shape $T \times T$, requiring $d_q = d_k$ while leaving $d_v$ free and hiding $d_k$.
- Multi-head attention splits $d_{\text{model}}$ into $h$ heads of width $d_{\text{model}}/h$; concatenation and stacked layers preserve $T \times d_{\text{model}}$.
- Encoders use bidirectional attention (no future mask); decoders add a causal mask with $0$ for $j \le i$ and $-\infty$ for $j > i$ before softmax.
- Prefix LM keeps the $P \times P$ prefix block bidirectional and target rows causal, giving $\frac{T(T+1)}{2} + \frac{P(P-1)}{2}$ non-infinity entries.
- Counting formulas: $B \times h \times T^2$ scores, $L \times T^2$ BERT links, $L \times \frac{T(T+1)}{2}$ GPT links, $\frac{T(T-1)}{2}$ causal $-\infty$ cells, and $B \times T \times d_{\text{model}}$ output volume.

## Key terms

- **Query ($Q$)**: Vector representation of what a token is looking for when scoring other tokens in attention.
- **Key ($K$)**: Vector representation compared against queries via dot products to compute raw attention scores.
- **Value ($V$)**: Vector representation holding token content that gets averaged using the attention weights.
- **Scaled dot-product attention**: Computing $\operatorname{softmax}(QK^\top / \sqrt{d_k})V$ to blend values according to scaled query-key similarity.
- **Attention logits ($S$)**: Raw pre-softmax similarity scores $QK^\top / \sqrt{d_k}$ before probabilities are formed.
- **Attention weight matrix ($A$)**: Row-stochastic $T \times T$ matrix produced by row-wise softmax whose entries are non-negative and sum to $1$ per row.
- **Context vector ($Z$)**: Weighted sum of value vectors $AV$ before the final output projection $W_O$.
- **Output projection ($W_O$)**: Learned matrix multiplying $Z$ (or concatenated heads) to produce the final attention layer output $O$.
- **Scaling factor ($\sqrt{d_k}$)**: Divisor that keeps dot-product variance near $1$ to prevent softmax saturation and vanishing gradients.
- **Permutation equivariance**: Property that reordering input tokens reorders attention outputs without changing pairwise attention weights when no positions or masks are used.
- **Multi-head attention**: Running $h$ attention heads in parallel with width $d_{\text{model}} / h$, concatenating them back to $d_{\text{model}}$, and projecting with $W_O$.
- **Bidirectional self-attention**: Attention with no future-blocking mask so every token attends to both earlier and later tokens, as in encoders like BERT.
- **Causal mask**: Additive $T \times T$ mask with $0$ on or below the diagonal and $-\infty$ strictly above it so tokens cannot attend to future positions.
- **Prefix language modeling (Prefix LM)**: Hybrid mask where the first $P$ prefix tokens attend bidirectionally to each other and later tokens attend causally.
- **Tensor volume**: Total number of scalar elements in a tensor, calculated as the product of its dimension sizes ($B \times T \times d_{\text{model}}$).
