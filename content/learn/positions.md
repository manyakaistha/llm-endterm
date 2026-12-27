Self-attention compares every token with every other token at once, so without help it ignores word order. Position encodings are numbers, vectors, rotations, or score penalties that tell a Transformer where each token sits or how far apart two tokens are. This is the largest topic in recent end-term papers, tested via counts, score arithmetic, 2D and 4D rotations in radians, and sign checks.

:::pre You need
- Vectors, dot products, matrix multiplication, and length ($\lVert v \rVert_2$): [the maths page](learn-foundations.html).
- Powers, logs, and softmax: [the maths page](learn-foundations.html).
- Sine and cosine in radians ($\pi\text{ rad} = 180^\circ$): [the maths page](learn-foundations.html).
- Attention scores $Q K^\top$: [the attention page](learn-attention.html).
- Zero-based indexing: length $T$ runs from $0$ to $T - 1$.
:::

## What gets asked

Window: the 7 end-term papers from May 2025 to May 2026.

| Pattern | Papers | Marks | Per part |
| :--- | :--- | :--- | :--- |
| Relative offsets and biases | 6 of 7 | 17 | 1 to 3 |
| ALiBi bias and signs | 5 of 7 | 13 | 2 to 3 |
| Longer sequences | 5 of 7 | 12 | 2 to 3 |
| RoPE rotations by hand | 3 of 7 | 11 | 1 to 3 |
| Relative score calculations | 2 of 7 | 11 | 2 to 3 |
| New parameters | 2 of 7 | 6 | 2 |
| Relative clipping | 2 of 7 | 6 | 3 |
| Vector counts ($T$ vs $2T-1$) | 2 of 7 | 5 | 2 to 3 |
| Method matching | 1 of 7 | 5 | 2 to 3 |
| Why add position | 1 of 7 | 3 | 3 |
| Sinusoidal formula and norm | 1 of 7 | 2 | 2 |
| Where RoPE applies | 1 of 7 | 2 | 2 |

## Why order must be added

Without position signals, unmasked self-attention treats a sentence as an unordered set. Swapping two rows of $X$ leaves every dot product identical and swaps the output rows the same way (**permutation equivariance**; **permutation invariance** when pooled). In `"dog bit man"` versus `"man bit dog"`, `"bit"` scores and averages `"dog"` and `"man"` identically, so it cannot tell who bit whom.

Dropping position encodings entirely is **NoPE** (No Positional Encoding). In an unmasked encoder, shuffling tokens only shuffles outputs. In a decoder, the **causal mask** adds weak implicit order because token $0$ sees $1$ token, token $1$ sees $2$, and token $t$ sees $t + 1$.

Modern LLMs still add explicit encodings (RoPE or ALiBi) for **inductive bias**: a built-in hint that lets attention learn syntax and distance directly rather than inferring index from prefix length.

Position enters a Transformer at one of three places:

1. **Added to input** $X$ ($X \leftarrow X + P$): sinusoidal and learned **APE**, before $Q, K, V$.
2. **Applied to** $Q$ **and** $K$ **after projection, before** $Q K^\top$: **RoPE** ($V$ untouched).
3. **Added to scores after** $Q K^\top$, **before softmax**: **T5 bias** and **ALiBi**.

## Sinusoidal values and their fixed length

The original Transformer assigns each position $\text{pos}$ a fixed vector of sine and cosine waves (zero learned weights):

$$PE_{(\text{pos},\, 2i)} = \sin\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right), \qquad PE_{(\text{pos},\, 2i+1)} = \cos\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right)$$

Here $\text{pos}$ is the zero-based word position, $d_{\text{model}}$ is even, and $i \in \{0, \dots, d_{\text{model}}/2 - 1\}$. Angles are in **radians**.

Sine versus cosine depends on the **dimension index** ($2i$ even, $2i + 1$ odd), never on whether the word position $\text{pos}$ is even or odd. Every single word position receives a vector containing both sine entries (at dimensions $0, 2, 4, \dots$) and cosine entries (at dimensions $1, 3, 5, \dots$). Pairing them lets a fixed shift from $\text{pos}$ to $\text{pos} + k$ be written as a linear rotation inside each 2D pair, because $\sin(\theta + \phi)$ and $\cos(\theta + \phi)$ are linear combinations of $\sin\theta$ and $\cos\theta$.

Watch the exponent trap for odd dimension indices. If a question asks for index $k = 5$ (the 6th element, zero-based), you solve $2i + 1 = 5$ to get $i = 2$, so the exponent uses $2i = 4$, never $5$ and never $2 \times 5 = 10$.

### Worked example

Let $d_{\text{model}} = 64$, 3rd word ($\text{pos} = 2$, zero-based), and 4th element (index $3$, zero-based):

1. Index $3$ is odd: solve $2i + 1 = 3 \Rightarrow i = 1$, so $2i = 2$. Pick cosine.
2. Exponent and denominator: $2i / d_{\text{model}} = 2 / 64 = 0.03125$, giving $10000^{0.03125} = 1.333521$.
3. Angle in radians: $2 / 1.333521 = 1.499788\text{ rad}$.
4. Value: $\cos(1.499788) = 0.070948$.

For a tiny $d_{\text{model}} = 4$ vector at $\text{pos} = 2$, pair $i = 0$ uses denominator $10000^{0/4} = 1$ (angle $2 / 1 = 2\text{ rad}$) and pair $i = 1$ uses denominator $10000^{2/4} = 100$ (angle $2 / 100 = 0.02\text{ rad}$):

$$PE_{(2)} = [\sin(2),\; \cos(2),\; \sin(0.02),\; \cos(0.02)] = [0.9093,\; -0.4161,\; 0.0200,\; 0.9998]$$

Low-index pairs oscillate quickly from one word to the next, while high-index pairs drift slowly across long documents, like the second hand and hour hand of a clock.

### Fixed squared norm and dot products

Each sine-cosine pair shares the same angle $\theta_i$, and $\sin^2\theta_i + \cos^2\theta_i = 1$:

$$\lVert PE_{(\text{pos})} \rVert_2^2 = \sum_{i=0}^{d_{\text{model}}/2 - 1} (\sin^2\theta_i + \cos^2\theta_i) = \frac{d_{\text{model}}}{2}$$

Every position has the exact same **squared** norm: $2$ for $d_{\text{model}} = 4$, $32$ for $d_{\text{model}} = 64$, $256$ for $d_{\text{model}} = 512$. (The unsquared norm is $\sqrt{d_{\text{model}}/2}$.)

For offset $k$, the dot product equals:

$$PE_{(p)} \cdot PE_{(p+k)} = \sum_{i=0}^{d_{\text{model}}/2 - 1} \cos(k\,\omega_i), \qquad \omega_i = 10000^{-2i/d_{\text{model}}}$$

This stays bounded in $[-d_{\text{model}}/2,\; +d_{\text{model}}/2]$ and peaks at $k = 0$, oscillating downward as $\lvert k \rvert$ grows (at $d_{\text{model}} = 64$: $32.0000$ at $k=0$, $30.9168$ at $k=1$, $28.3039$ at $k=2$, $23.5040$ at $k=5$, $21.0516$ at $k=10$). It never grows to $\infty$.

By contrast, **one-hot positional encoding** puts $1$ at index $p$ and $0$ elsewhere. For any $p \neq q$, $e_p \cdot e_q = 0$ and $\lVert e_p - e_q \rVert_2 = \sqrt{2} \approx 1.4142$, independent of distance. One-hot cannot encode relative distance.

:::key Sinusoidal summary
Radians, dimension index selects $\sin$ (even) or $\cos$ (odd), squared norm is $d_{\text{model}}/2$, and dot products stay inside $[-d_{\text{model}}/2, d_{\text{model}}/2]$.
:::

## Learned absolute vectors

BERT and GPT-2 replace the fixed sine-cosine waves with a **learned lookup table** of shape $[T, d_{\text{model}}]$. Row $0$ is a trainable vector $p_0$ for position $0$, row $1$ is $p_1$ for position $1$, and the last row is $p_{T-1}$. During a forward pass, the model adds row $i$ to token embedding $x_i$: $h_i = x_i + p_i$.

Growing the maximum length from $T_1$ to $T_2$ requires adding $(T_2 - T_1)$ new vectors, or $(T_2 - T_1) \times d_{\text{model}}$ new scalar weights. For $d_{\text{model}} = 512$ and $T = 256 \to 1024$: you need $1024 - 256 = 768$ new vectors, which equals $768 \times 512 = 393{,}216$ new trainable weights. Check every other layer in a Transformer block: attention projections ($W_Q, W_K, W_V, W_O$), feed-forward weights and biases ($W_1, b_1, W_2, b_2$), and LayerNorm scales and shifts depend only on hidden sizes ($d_{\text{model}}, d_k, n_h, d_{\text{ff}}$), never on sequence length $T$. They add $0$ parameters when $T$ grows. If the model used fixed sinusoidal APE instead of learned APE, doubling $T$ would also add $0$ trainable parameters in total.

Learned APE has two practical limits that drove later methods:

1. **Hard length cap (context budget).** There is no row past index $T - 1$, so feeding a longer input triggers an index-out-of-range crash. In a causal decoder like GPT, the prompt and the generated reply share the same context window $T$: $\text{max output length} \le T - L_{\text{input}}$. With $T = 512$ and a $320$-token prompt (already including any start token), the model can generate at most $512 - 320 = 192$ tokens.
2. **Shift sensitivity.** Each slot vector $p_i$ is trained independently from scratch. During pre-training, sentence openings sit at $i = 0$ and always receive $p_0$. If you test a grammatical sentence shifted right by $k$ slots (for instance $k = 400$ in GPT-2), it receives vectors trained for mid-document positions instead of sentence openings. Because $p_{i+k} - p_{j+k} \neq p_i - p_j$, learned absolute vectors are not shift-invariant and perplexity worsens.

{{pyq:6406531863535}}

## Relative offsets, vector counts, pairs, and clipping

Relative Positional Encoding (RPE) uses the signed distance between query $i$ and key $j$ instead of raw slot indices.

### Offset sign order

Always check whether the prompt writes $j - i$ or $i - j$. For `"the quick fox jumps fast"` (`0:the, 1:quick, 2:fox, 3:jumps, 4:fast`) and current token `"jumps"` ($i = 3$):

- $j - i$: $(-3, -2, -1, 0, +1)$ (left is negative, right is positive).
- $i - j$: $(+3, +2, +1, 0, -1)$ (left is positive, right is negative).

### Vector counts

Offsets run from $-(T - 1)$ to $+(T - 1)$ with one zero:

$$\text{Distinct relative offsets} = 2T - 1$$

For $T = 8$: $-7$ through $+7$, giving $15$ vectors (not $16$). Learned vectors for length $T$: APE $= T$, unclipped RPE $= 2T - 1$, ALiBi $= 0$, NoPE $= 0$.

### Pairs at one signed distance

In the $T \times T$ matrix, a fixed signed offset $+k$ (or $-k$, $0 \le k < T$) forms one diagonal with $T - k$ ordered pairs. For $T = 5$ and $j - i = +2$, there are $5 - 2 = 3$ pairs: $(0, 2), (1, 3), (2, 4)$. Under $i - j = +2$, the count is still $3$ (reversed). Do not include $-2$ when $+2$ is asked.

### Distance clipping

Clipping caps offsets to $[-k, k]$:

$$c(r) = \max(-k,\; \min(r, k))$$

1. **Table size:** $\min(2k + 1, 2T - 1)$ vectors. Whenever $k < T - 1$, the table stays fixed at $2k + 1$, independent of sequence length $T$. Any distance beyond $+k$ shares the $+k$ entry, and any distance below $-k$ shares the $-k$ entry. Clipping gives up exact resolution at large distances in exchange for a compact table that can still run on sequences longer than training length.
2. **Modified pairs:** a cell $(i, j)$ in the $T \times T$ matrix changes if and only if $\lvert r \rvert > k$. Cells on the boundary $\lvert r \rvert = k$ stay unchanged because $c(\pm k) = \pm k$. On the positive side $r > k$, the distances $k + 1, k + 2, \dots, T - 1$ have counts $(T - k - 1), (T - k - 2), \dots, 1$. That arithmetic sum equals $\frac{(T - k)(T - k - 1)}{2}$. By symmetry, the negative side $r < -k$ has the exact same count. Adding both triangles gives:

$$\text{Modified pairs} = (T - k)(T - k - 1) \qquad (0 \le k < T)$$

Check $T = 6, k = 2$ in the grid below: the formula gives $(6 - 2)(6 - 2 - 1) = 4 \times 3 = 12$ modified cells. Count them directly: $6$ amber cells in the upper-right triangle ($r \in \{-3, -4, -5\}$) and $6$ amber cells in the lower-left triangle ($r \in \{+3, +4, +5\}$). The remaining $36 - 12 = 24$ cells keep their exact offsets. On a larger grid with $T = 64$ and $k = 8$, clipping modifies $(64 - 8)(64 - 8 - 1) = 56 \times 55 = 3{,}080$ pairs while shrinking the lookup table from $2(64) - 1 = 127$ vectors down to $2(8) + 1 = 17$.

<figure><svg viewBox="0 0 700 356" role="img" aria-label="6 by 6 grid of relative offsets r = i minus j showing 12 cells clipped at k = 2"><rect width="700" height="356" fill="#121820"/><text x="242" y="26" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600" text-anchor="middle">Relative offset r = i − j (T = 6, clip k = 2)</text><text x="50" y="193" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">row i</text><text x="242" y="348" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">column j (key position)</text><text x="132" y="46" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">0</text><text x="176" y="46" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">1</text><text x="220" y="46" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">2</text><text x="264" y="46" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">3</text><text x="308" y="46" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">4</text><text x="352" y="46" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">5</text><text x="94" y="83" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">0</text><rect x="110" y="56" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="131" y="82" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">0</text><rect x="154" y="56" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="175" y="82" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−1</text><rect x="198" y="56" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="219" y="82" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−2</text><rect x="242" y="56" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="263" y="82" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−3</text><rect x="286" y="56" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="307" y="82" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−4</text><rect x="330" y="56" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="351" y="82" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−5</text><text x="94" y="127" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">1</text><rect x="110" y="100" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="131" y="126" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+1</text><rect x="154" y="100" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="175" y="126" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">0</text><rect x="198" y="100" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="219" y="126" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−1</text><rect x="242" y="100" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="263" y="126" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−2</text><rect x="286" y="100" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="307" y="126" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−3</text><rect x="330" y="100" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="351" y="126" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−4</text><text x="94" y="171" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">2</text><rect x="110" y="144" width="42" height="42" rx="4" fill="#193047" stroke="#86c5ff" stroke-width="2"/><text x="131" y="170" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+2</text><rect x="154" y="144" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="175" y="170" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+1</text><rect x="198" y="144" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="219" y="170" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">0</text><rect x="242" y="144" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="263" y="170" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−1</text><rect x="286" y="144" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="307" y="170" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−2</text><rect x="330" y="144" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="351" y="170" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−3</text><text x="94" y="215" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">3</text><rect x="110" y="188" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="131" y="214" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+3</text><rect x="154" y="188" width="42" height="42" rx="4" fill="#193047" stroke="#86c5ff" stroke-width="2"/><text x="175" y="214" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+2</text><rect x="198" y="188" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="219" y="214" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+1</text><rect x="242" y="188" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="263" y="214" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">0</text><rect x="286" y="188" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="307" y="214" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−1</text><rect x="330" y="188" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="351" y="214" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−2</text><text x="94" y="259" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">4</text><rect x="110" y="232" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="131" y="258" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+4</text><rect x="154" y="232" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="175" y="258" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+3</text><rect x="198" y="232" width="42" height="42" rx="4" fill="#193047" stroke="#86c5ff" stroke-width="2"/><text x="219" y="258" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+2</text><rect x="242" y="232" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="263" y="258" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+1</text><rect x="286" y="232" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="307" y="258" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">0</text><rect x="330" y="232" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="351" y="258" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">−1</text><text x="94" y="303" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">5</text><rect x="110" y="276" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="131" y="302" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+5</text><rect x="154" y="276" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="175" y="302" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+4</text><rect x="198" y="276" width="42" height="42" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="219" y="302" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+3</text><rect x="242" y="276" width="42" height="42" rx="4" fill="#193047" stroke="#86c5ff" stroke-width="2"/><text x="263" y="302" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+2</text><rect x="286" y="276" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="307" y="302" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">+1</text><rect x="330" y="276" width="42" height="42" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="351" y="302" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">0</text><rect x="408" y="72" width="22" height="22" rx="4" fill="#1e2732" stroke="#425164" stroke-width="1"/><text x="440" y="89" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Kept: |r| ≤ 2 (24 cells)</text><rect x="408" y="114" width="22" height="22" rx="4" fill="#193047" stroke="#86c5ff" stroke-width="2"/><text x="440" y="131" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15">r = +2: T − 2 = 4 pairs</text><rect x="408" y="156" width="22" height="22" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="2"/><text x="440" y="173" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15">Clipped: |r| &gt; 2 (12 cells)</text><text x="408" y="220" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Upper triangle: 6 cells</text><text x="408" y="244" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Lower triangle: 6 cells</text><text x="408" y="274" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" font-weight="600">(T−k)(T−k−1) = 4 × 3 = 12</text><text x="408" y="302" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Table size: 2k + 1 = 5</text></svg><figcaption>Offset grid for $T = 6$, $k = 2$: $2T - 1 = 11$ distinct values, $T - 2 = 4$ pairs on the $+2$ diagonal, and $12$ clipped corner cells.</figcaption></figure>

{{pyq:6406531863537}}

{{pyq:6406531425139}}

{{widget:relpos}}

## Calculating relative attention scores

Exams test three relative score formulas.

### 1. Naive additive sum

Some exam problems introduce a simple baseline that adds every relative vector $\boldsymbol{p}_{j-i}$ directly onto token embedding $\boldsymbol{x}_i$:

$$\boldsymbol{h}_i = \boldsymbol{x}_i + \sum_{j=0}^{T-1} \boldsymbol{p}_{j-i}$$

Let $T = 4$, $d = 2$, rows $\boldsymbol{x}_0 = [1,1], \boldsymbol{x}_1 = [2,2], \boldsymbol{x}_2 = [3,3], \boldsymbol{x}_3 = [4,4]$, and $\boldsymbol{p}_k = [k/4, k/4]$. For token $i = 2$:

1. Read zero-based row $2$: $\boldsymbol{x}_2 = [3, 3]$.
2. List offsets $j - 2$ for $j = 0, 1, 2, 3$: $-2, -1, 0, +1$, which sum to $-2$.
3. Sum the positional vectors: $[-2/4, -2/4] = [-0.5, -0.5]$.
4. Add to $\boldsymbol{x}_2$: $\boldsymbol{h}_2 = [3 - 0.5, 3 - 0.5] = [2.5, 2.5]$. The sum of its elements is $2.5 + 2.5 = 5.0$.

This requires $T$ additions per token ($T^2$ total), which is why practical models drop input-level sums and move relative position inside the attention score.

### 2. Shaw-style key addition

Shaw et al. (2018) add a learned $d$-dimensional relative vector $\boldsymbol{p}_{j-i}$ to the projected key vector inside the dot product:

$$e_{ij} = (x_i W_Q)\,(x_j W_K + \boldsymbol{p}_{j-i})^\top$$

Do **not** divide by $\sqrt{d_k}$ unless the prompt explicitly asks for a scaled score. Let $W_Q = I$, $W_K = 2I$, current token $i = 3$ ($x_3 = [4,4,4,4]$), key token $j = 1$ ($x_1 = [1,1,1,1]$), and $\boldsymbol{p}_k = [k/5, k/5, k/5, k/5]$:

1. Compute offset: $j - i = 1 - 3 = -2$, so $\boldsymbol{p}_{-2} = [-0.4, -0.4, -0.4, -0.4]$.
2. Project query and key: $x_3 W_Q = [4,4,4,4]$ and $x_1 W_K = 2 \cdot [1,1,1,1] = [2,2,2,2]$.
3. Add the relative vector to the key: $[2,2,2,2] + [-0.4,-0.4,-0.4,-0.4] = [1.6, 1.6, 1.6, 1.6]$.
4. Take the dot product: $e_{3,1} = 4 \times (4 \times 1.6) = 4 \times 6.4 = 25.6$.

### 3. T5 scalar bias

Instead of a full $d$-dimensional vector per distance, T5 adds a single learned **scalar** $b(d)$ per relative distance to the content-only attention logit $s(i, j)$. That cuts positional parameter count drastically compared with Shaw et al.:

$$s_{\text{final}}(i, j) = s(i, j) + b(d)$$

With $d = i - j$, base logits $s(3,1) = s(3,5) = 1.5$, and learned biases $b(2) = 0.5$ and $b(-2) = -0.4$:
- For $(3, 1)$: $d = 3 - 1 = +2 \Rightarrow s_{\text{final}}(3, 1) = 1.5 + 0.5 = 2.0$.
- For $(3, 5)$: $d = 3 - 5 = -2 \Rightarrow s_{\text{final}}(3, 5) = 1.5 + (-0.4) = 1.1$.

(Older 2024 pattern: **Transformer-XL** decomposes $e_{ij}$ into four terms using relative distance vectors $R_{i-j}$ and global learned biases $u$ and $v$. Always check matrix shapes: every key term, whether content $x_j$ or relative $R_{i-j}$, must be multiplied by a key projection matrix $W_{K,E}^\top$ or $W_{K,R}^\top$.)

{{pyq:6406532136813}}

{{pyq:6406531422529}}

## RoPE: rotating queries and keys

**RoPE** applies a position-dependent rotation **after** $Q = X W_Q$ and $K = X W_K$, and **before** computing $Q K^\top$. Think of two clock hands pinned at the origin. Each token turns its hands forward by an angle proportional to its word position, so the angle separating a query hand and a key hand depends only on how many tokens sit between them. Input embeddings $X$ and value vectors $V$ are never rotated.

### 2D rotation in radians

For a 2D vector $[a, b]^\top$ and an angle $\alpha$ in **radians**, RoPE rotates counterclockwise using:

$$R(\alpha) = \begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix}, \qquad R(\alpha)\begin{bmatrix} a \\ b \end{bmatrix} = \begin{bmatrix} a\cos\alpha - b\sin\alpha \\ a\sin\alpha + b\cos\alpha \end{bmatrix}$$

Check on $[2, 5]^\top$:

- $90^\circ$ ($\pi/2\text{ rad}$): $\cos(\pi/2) = 0, \sin(\pi/2) = 1$, giving $[2(0) - 5(1),\; 2(1) + 5(0)]^\top = [-5, 2]^\top$.
- $60^\circ$ ($\pi/3\text{ rad}$): $\cos(\pi/3) = 0.5, \sin(\pi/3) = 0.8660$, giving $[2(0.5) - 5(0.8660),\; 2(0.8660) + 5(0.5)]^\top = [-3.3301,\; 4.2321]^\top$.
- Length is preserved: $\sqrt{2^2 + 5^2} = 5.3852 = \sqrt{(-3.3301)^2 + 4.2321^2}$.

Because $R(\alpha)$ is **orthogonal**, transposing it reverses the turn: $R(\alpha)^\top = R(-\alpha)$. Multiplying a reverse turn by $\alpha$ with a forward turn by $\beta$ produces one net turn by $\beta - \alpha$:

$$R(\alpha)^\top R(\beta) = R(-\alpha) R(\beta) = R(\beta - \alpha)$$

### General $d$-dimensional RoPE

Pair adjacent coordinates $(1,2), (3,4), \dots, (d-1, d)$ and rotate pair $i$ by $p\theta_i\text{ rad}$ using fixed geometric frequencies (zero trainable parameters):

$$\theta_i = 10000^{-2(i-1)/d}, \qquad i = 1, \dots, \frac{d}{2}$$

Pair $1$ turns quickly ($\theta_1 = 1\text{ rad}$ per step), while later pairs turn much more slowly. These $2 \times 2$ blocks sit along the diagonal of the $d \times d$ matrix $R_{\Theta, p}^d$, with zeros everywhere else. When $q_m = R_{\Theta, m}^d W_Q x_m$ meets $k_n = R_{\Theta, n}^d W_K x_n$:

$$q_m^\top k_n = (W_Q x_m)^\top \left(R_{\Theta, m}^d\right)^\top R_{\Theta, n}^d (W_K x_n) = (W_Q x_m)^\top R_{\Theta, n-m}^d (W_K x_n)$$

The absolute positions $m$ and $n$ cancel out. Only their difference $n - m$ survives.

<figure><svg viewBox="0 0 700 282" role="img" aria-label="RoPE splits a 4D projected vector into two 2D pairs rotated at different frequencies, so the dot product depends only on n minus m"><rect width="700" height="282" fill="#121820"/><text x="350" y="28" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600" text-anchor="middle">RoPE in 4 dimensions: two separate 2D rotations</text><rect x="26" y="66" width="128" height="108" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="90" y="90" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">u = W_Q xₘ</text><rect x="40" y="102" width="100" height="28" rx="4" fill="#193047" stroke="#86c5ff" stroke-width="1.5"/><text x="90" y="121" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">(u₁, u₂)</text><rect x="40" y="138" width="100" height="28" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="1.5"/><text x="90" y="157" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">(u₃, u₄)</text><line x1="154" y1="116" x2="218" y2="96" stroke="#86c5ff" stroke-width="2"/><polygon points="218,96 208,93 211,103" fill="#86c5ff"/><line x1="154" y1="152" x2="218" y2="170" stroke="#f2c57c" stroke-width="2"/><polygon points="218,170 211,163 208,173" fill="#f2c57c"/><rect x="224" y="60" width="230" height="60" rx="8" fill="#193047" stroke="#86c5ff" stroke-width="1.5"/><text x="339" y="85" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" font-weight="600" text-anchor="middle">Rotate pair 1 by m·θ₁</text><text x="339" y="107" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">θ₁ = 1 (fast turn)</text><rect x="224" y="138" width="230" height="60" rx="8" fill="#3b2f1b" stroke="#f2c57c" stroke-width="1.5"/><text x="339" y="163" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" font-weight="600" text-anchor="middle">Rotate pair 2 by m·θ₂</text><text x="339" y="185" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">θ₂ = 0.01 (slow turn)</text><line x1="454" y1="90" x2="520" y2="112" stroke="#86c5ff" stroke-width="2"/><polygon points="520,112 513,104 510,114" fill="#86c5ff"/><line x1="454" y1="168" x2="520" y2="148" stroke="#f2c57c" stroke-width="2"/><polygon points="520,148 510,145 513,155" fill="#f2c57c"/><rect x="526" y="66" width="148" height="108" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="600" y="90" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">rotated qₘ</text><rect x="540" y="102" width="120" height="28" rx="4" fill="#193047" stroke="#86c5ff" stroke-width="1.5"/><text x="600" y="121" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">R(mθ₁)(u₁,u₂)</text><rect x="540" y="138" width="120" height="28" rx="4" fill="#3b2f1b" stroke="#f2c57c" stroke-width="1.5"/><text x="600" y="157" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">R(mθ₂)(u₃,u₄)</text><rect x="26" y="218" width="648" height="44" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="350" y="246" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15" text-anchor="middle">Dot product with kₙ = Rₙv:  qₘᵀkₙ = uᵀ(RₘᵀRₙ)v = uᵀR(n−m)v</text></svg><figcaption>RoPE rotates each 2D pair separately. Inside $q_m^\top k_n$, the two rotations merge into one by $n - m$.</figcaption></figure>

### Full 4D worked example

Let $d = 4$, $m = 2$, $n = 5$ ($n - m = 3$):

$$x_2 = \begin{bmatrix} 1 \\ 2 \\ 0 \\ 1 \end{bmatrix}, \quad x_5 = \begin{bmatrix} 2 \\ 0 \\ 1 \\ 3 \end{bmatrix}, \quad W_Q = \begin{bmatrix} 1 & 0 & 0 & 1 \\ 0 & 1 & 1 & 0 \\ 1 & 0 & -1 & 0 \\ 0 & 1 & 0 & -1 \end{bmatrix}, \quad W_K = \begin{bmatrix} 0 & 1 & 1 & 0 \\ 1 & 0 & 0 & 1 \\ 0 & 1 & -1 & 0 \\ 1 & 0 & 0 & -1 \end{bmatrix}$$

1. **Project row by row:**
   - $u = W_Q x_2 = [1+1,\; 2+0,\; 1-0,\; 2-1]^\top = [2, 2, 1, 1]^\top$.
   - $v = W_K x_5 = [0+1,\; 2+3,\; 0-1,\; 2-3]^\top = [1, 5, -1, -1]^\top$.
2. **Frequencies:** $\theta_1 = 10000^{0} = 1$, $\theta_2 = 10000^{-2/4} = 10000^{-0.5} = 0.01$.
3. **Relative matrix** $R_{\Theta, 3}^4$: pair 1 rotates by $3(1) = 3\text{ rad}$ ($\cos 3 = -0.9900$, $\sin 3 = 0.1411$); pair 2 rotates by $3(0.01) = 0.03\text{ rad}$ ($\cos 0.03 = 0.9996$, $\sin 0.03 = 0.0300$).

$$R_{\Theta, 3}^4 = \begin{bmatrix} -0.9900 & -0.1411 & 0 & 0 \\ 0.1411 & -0.9900 & 0 & 0 \\ 0 & 0 & 0.9996 & -0.0300 \\ 0 & 0 & 0.0300 & 0.9996 \end{bmatrix}$$

Check both blocks when asked for the maximum entry: here $\cos(0.03) \approx 0.9996$ in block 2 beats every entry in block 1.

4. **Rotate** $v$ **and dot with** $u$:
   - Block 1 on $[1, 5]^\top$: $[1(-0.9900) - 5(0.1411),\; 1(0.1411) + 5(-0.9900)]^\top = [-1.6956, -4.8088]^\top$.
   - Block 2 on $[-1, -1]^\top$: $[-1(0.9996) - (-1)(0.0300),\; -1(0.0300) + (-1)(0.9996)]^\top = [-0.9696, -1.0295]^\top$.
   - Pair contributions: $2(-1.6956) + 2(-4.8088) = -13.0089$ and $1(-0.9696) + 1(-1.0295) = -1.9991$.
   - Final unnormalized score: $-13.0089 + (-1.9991) = -15.0080 \approx -15.01$.

**Direct check using separate rotations** ($m = 2, n = 5$): rotating $u$ by $2\text{ rad}$ ($\cos 2 = -0.4161, \sin 2 = 0.9093$) and $0.02\text{ rad}$ ($\cos 0.02 = 0.9998, \sin 0.02 = 0.0200$) gives $q_2 = [-2.6509, 0.9863, 0.9798, 1.0198]^\top$. Rotating $v$ by $5\text{ rad}$ ($\cos 5 = 0.2837, \sin 5 = -0.9589$) and $0.05\text{ rad}$ ($\cos 0.05 = 0.9988, \sin 0.05 = 0.0500$) gives $k_5 = [5.0783, 0.4594, -0.9488, -1.0487]^\top$. Their dot product $q_2^\top k_5$ is $-15.0080 \approx -15.01$, matching the relative-matrix path identically. (Divide by $\sqrt{4} = 2$ only if a scaled score is requested, giving $-7.50$.)

{{pyq:6406531863534}}

{{widget:rope}}

## ALiBi and its signs

**ALiBi** subtracts a fixed linear penalty **after** computing $Q K^\top$:

$$\text{score}_h(i, j) = q_i^\top k_j - m_h \cdot \lvert i - j \rvert$$

The head slope $m_h > 0$ is a fixed geometric constant chosen before training (never learned by backpropagation): papers often use $m_h = 2^{-8h/H}$ for $1$-based $h = 1, \dots, H$, while exams often simplify to $m_h = 1/2^h$ for zero-based $h = 0, \dots, H - 1$. A steep slope (like $m = 1$) shrinks distant logits quickly, giving a head a narrow local window. A gentle slope (like $m = 1/8 = 0.125$) lets a head attend far back into the context.

In a causal decoder, future keys ($j > i$) are masked to $-\infty$, and visible keys satisfy $j \le i$ so $-\lvert i - j \rvert = j - i \le 0$. For $T = 4$, the combined bias plus causal mask matrix is:

$$\begin{bmatrix} 0 & -\infty & -\infty & -\infty \\ -m_h & 0 & -\infty & -\infty \\ -2m_h & -m_h & 0 & -\infty \\ -3m_h & -2m_h & -m_h & 0 \end{bmatrix}$$

For visible keys ($j \le i$), this gives $q_i^\top k_j + m_h (j - i)$.

**Worked example:** $H = 4$, $m_h = 1/2^h$, query $i = 4$, visible keys $j = 1, 2, 4$, raw scores $[2.0, 2.5, 1.8]$.

- $h = 0$ ($m = 1.0$): distances are $3, 2, 0$, biases $[-3.0, -2.0, 0]$, final scores $[-1.0, 0.5, 1.8]$ (closest token $j = 4$ wins).
- $h = 2$ ($m = 0.25$): biases $[-0.75, -0.5, 0]$, final scores $[1.25, 2.0, 1.8]$ (stronger content match $j = 2$ wins).
- $h = 3$ ($m = 0.125$): biases $[-0.375, -0.25, 0]$, final scores $[1.625, 2.25, 1.8]$ (distant keys stay competitive).

:::trap Three ALiBi sign traps
1. **Positive slope** ($m > 0$): subtract $m \lvert i - j \rvert$ so larger distance produces a more negative penalty.
2. **Negative slope given** (e.g. $m = -0.25$): compute $m \lvert i - j \rvert$ once. For $i = 4$ and $j = 2, 4, 7$, absolute distances are $2, 0, 3$, so biases are $(-0.25)(2) = -0.5$, $0$, and $(-0.25)(3) = -0.75$. Never negate twice and never drop the absolute value on $j = 7$.
3. **Flipping to** $+m \lvert i - j \rvert$: softmax turns additive logit shifts into multiplicative factors: $\exp(q_i^\top k_j + m \lvert i - j \rvert) = \exp(q_i^\top k_j) \cdot \exp(m \lvert i - j \rvert)$. For $m = 0.5$ and equal raw scores at distances $0$ and $6$, standard $-m$ gives weights $[0.9526, 0.0474]$ (distance $6$ is $0.0498\times$ distance $0$). Flipping to $+m$ gives $[0.0474, 0.9526]$ (distance $6$ is $20.09\times$ distance $0$), exponentially rewarding the farthest token and overwhelming semantic similarity. Softmax is invariant only to adding the same constant across every key, never to a term varying with $j$.
:::

{{pyq:6406532124856}}

## Extra parameters and longer sequences

**Length generalization** means keeping accuracy on sequences longer than training length without retraining. It is about accuracy, not speed or memory ([fast attention](learn-fastattn.html), [KV cache](learn-kvcache.html)). Training across varied lengths helps.

| Method | Where applied | Learned params ($T$) | Extra params as $T$ grows | Longer sequences (no retraining) |
| :--- | :--- | :--- | :--- | :--- |
| Sinusoidal APE | Added to $X$ | $0$ | $0$ | Evaluates, degrades past $T$ |
| Learned APE | Added to $X$ | $T \times d_{\text{model}}$ | $(T_2 - T_1) \times d_{\text{model}}$ | Crashes past $T - 1$ |
| RPE (Shaw / T5) | Inside $Q K^\top$ | $2T-1$ or $2k+1$ | $0$ if clipped | Clips far tokens together |
| RoPE | Rotates $Q, K$ | $0$ (fixed $\theta_i$) | $0$ | Vanilla RoPE degrades on big jumps without scaling |
| ALiBi | After $Q K^\top$ | $0$ (fixed $m_h$) | $0$ | Best out-of-the-box extrapolation |
| NoPE | Nowhere | $0$ | $0$ | Unmasked: fails; causal: weak implicit order |

RoPE and ALiBi both store zero trainable positional parameters. While implementations often cache larger sine and cosine arrays in memory for speed, those cached tables are deterministic constants, not weights updated by backpropagation.

Why does each method behave differently when sequences suddenly grow longer?

- **Learned APE** hits a hard table limit: positions $T$ and beyond were never learned and cause index errors.
- **Sinusoidal APE** can still evaluate formulas past $T$, but outputs degrade sharply because the model never trained on those combinations of wave phases.
- **RPE** handles longer sequences better than APE by reusing relative offsets, though unclipped offsets lack trained entries and clipped offsets collapse every far distance into one bucket.
- **RoPE** evaluates cleanly for any position $m$, but without scaling tricks (such as position interpolation or YaRN) and continual fine-tuning, unseen large rotation angles cause quality to drop sharply on big jumps like $512 \to 4096$.
- **ALiBi** extrapolates best out of the box without retraining because its linear penalty $-m_h \lvert i - j \rvert$ has no fixed table limit, depends only on distance, and keeps attention smoothly focused on nearby context.

{{pyq:6406532136815}}

{{pyq:6406531859504}}

## Do not lose marks here

- **Sinusoidal index:** odd *dimension* uses cosine ($2i + 1 = 5 \Rightarrow 2i = 4$), not odd *word* position.
- **Squared norm:** $d_{\text{model}}/2$ ($256$ at $d = 512$), not $\sqrt{d_{\text{model}}/2} = 16$.
- **Radians:** use radians for sinusoidal PE and RoPE unless degrees are printed.
- **Offset order:** check $j - i$ vs $i - j$ before subtracting.
- **RPE count:** $2T - 1$, never $2T$.
- **Signed pairs:** $+k$ has $T - k$ pairs; ignore $-k$.
- **Clipping:** $\lvert r \rvert = k$ is unchanged; $(T - k)(T - k - 1)$ counts $\lvert r \rvert > k$.
- **Scaling:** Shaw $e_{ij}$ and RoPE $q_m^\top k_n$ skip $\sqrt{d_k}$ unless asked.
- **RoPE max entry:** check every block, not only block $1$.
- **ALiBi negative slope:** multiply $m \lvert i - j \rvert$ once; keep absolute value.
- **Stage:** APE hits $X$, RoPE hits $Q, K$ only, ALiBi hits scores after $Q K^\top$.

## Two-minute recap

- Unmasked attention ignores order; causal masking gives weak order (NoPE); explicit PE gives inductive bias.
- Sinusoidal PE uses $\sin(2i), \cos(2i+1)$ in radians, constant squared norm $d_{\text{model}}/2$, bounded dot products.
- Learned APE stores $[T, d_{\text{model}}]$ weights, caps prompt plus output at $T$, and degrades when shifted.
- Length $T$ has $2T - 1$ offsets, $T - k$ pairs at $+k$, and $(T - k)(T - k - 1)$ clipped pairs.
- Relative scores: naive sum onto $x_i$, Shaw key addition, or T5 scalar bias $s(i, j) + b(d)$.
- RoPE rotates $Q, K$ in 2D pairs at $\theta_i = 10000^{-2(i-1)/d}$, so scores depend only on $n - m$.
- ALiBi subtracts $m_h \lvert i - j \rvert$ after $Q K^\top$; $+m_h$ exponentially boosts distant keys.
- RoPE, ALiBi, sinusoidal APE, and NoPE add $0$ weights when $T$ grows; ALiBi extrapolates best out of the box.

## Key terms

- **Permutation equivariance**: Swapping input tokens swaps output rows the same way because attention ignores order.
- **Inductive bias**: A built-in structural prior guiding learning toward order or locality.
- **Sinusoidal positional encoding**: Fixed sine and cosine waves in radians with squared norm $d_{\text{model}}/2$.
- **One-hot positional encoding**: A single $1$ at index $p$ with constant distance $\sqrt{2}$ between any two positions.
- **Learned absolute positional encoding**: A trainable table of $T$ slot vectors, capped at length $T$.
- **Shift sensitivity**: Accuracy drop when learned absolute inputs are shifted right by $k$ slots.
- **Relative positional encoding**: Encoding the signed offset between query $i$ and key $j$ instead of slot indices.
- **Distance clipping**: Capping offsets to $[-k, k]$ for at most $2k + 1$ entries.
- **T5 scalar bias**: A learned scalar per relative distance added after $Q K^\top$.
- **RoPE**: Rotary Positional Embedding rotating $Q$ and $K$ pairs so dot products depend only on $n - m$.
- **Orthogonal rotation matrix**: A length-preserving matrix satisfying $R(\alpha)^\top R(\beta) = R(\beta - \alpha)$.
- **ALiBi**: Subtracting fixed head-specific linear distance penalties $m_h \lvert i - j \rvert$ before softmax.
- **NoPE**: Decoder setup with no explicit position encoding, relying on the causal mask.
- **Length generalization**: Keeping accuracy on sequences longer than training length without retraining.
