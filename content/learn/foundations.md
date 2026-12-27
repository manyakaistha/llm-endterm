This page teaches the small set of maths and machine learning ideas that every other lesson on this site assumes. The end-term exam turns these ideas into short hand-calculations: dot products, small matrix multiplications, softmax probabilities, 2D rotations in radians, parameter counts, variance and memory size in megabytes. Learn the sections in order, then come back to any section when another topic links here.

:::pre You need
- Basic Python: lists, zero-based indexing (`a[0]` is the first item), and reading a shape tuple like `(4, 2)`.
- School arithmetic: adding and multiplying negative numbers and decimals.
- Order of operations: brackets first, then powers, then multiply or divide, then add or subtract.
- Fractions and percentages: knowing that `0.25` equals `1/4` and that probabilities in one choice add up to `1`.
:::

## 1. What a language model does

A language model reads text and assigns a probability to every possible next piece of text. It never reads letters directly. It converts text into numbers, mixes those numbers through stacked layers, and turns the final scores into probabilities.

Here is each stage for the short prompt `"the cat sat"`, with a toy vocabulary of three candidate next words (`"on"`, `"down"`, `"up"`):

1. **Text.** The raw string you type: `"the cat sat"`.
2. **Tokens.** A tokenizer splits the text into small pieces called tokens (words, parts of words, or punctuation). Here there are $T = 3$ tokens: `"the"`, `"cat"`, `"sat"`.
3. **Token IDs.** Each token in the model's fixed list (the **vocabulary**) has an integer index. Suppose the IDs are `[14, 92, 51]`.
4. **Embeddings.** The model looks up one row of learned numbers (an **embedding vector**) for each token ID. A vector of length $d_{\text{model}} = 2$ gives a table of shape `(3, 2)`.
5. **Model layers.** Stacked Transformer layers mix information across the tokens so the last token's vector summarizes the context.
6. **Scores (logits).** The final layer outputs one raw number per vocabulary token, called a **logit**. Logits can be negative, zero, or greater than `1`. Suppose the logits for `["on", "down", "up"]` are `[2.0, 1.0, 0.0]`.
7. **Probabilities.** Softmax (Section 5) converts logits into non-negative numbers that sum to `1`: `[0.6652, 0.2447, 0.0900]`.
8. **Next token.** A decoding rule picks the next token from those probabilities. Choosing the largest probability (`"on"`) is greedy decoding.

<figure><svg viewBox="0 0 700 220" role="img" aria-label="Pipeline from raw text through tokens, token IDs, embeddings, model layers, logits, softmax probabilities, and the predicted next token">
<defs><marker id="arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#8b99a9"/></marker></defs>
<rect x="16" y="20" width="148" height="64" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="90" y="46" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="600">Text</text>
<text x="90" y="68" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">"the cat sat"</text>
<line x1="164" y1="52" x2="185" y2="52" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/>
<rect x="189" y="20" width="148" height="64" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="263" y="46" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="600">Tokens</text>
<text x="263" y="68" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">the, cat, sat</text>
<line x1="337" y1="52" x2="358" y2="52" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/>
<rect x="362" y="20" width="148" height="64" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="436" y="46" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="600">Token IDs</text>
<text x="436" y="68" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">14, 92, 51</text>
<line x1="510" y1="52" x2="531" y2="52" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/>
<rect x="535" y="20" width="148" height="64" rx="8" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="609" y="46" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="600">Embeddings</text>
<text x="609" y="68" text-anchor="middle" fill="#86c5ff" font-family="system-ui,sans-serif" font-size="15">shape (3, d)</text>
<path d="M609,84 L609,108 L90,108 L90,128" fill="none" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/>
<rect x="16" y="132" width="148" height="64" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="90" y="158" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="600">Layers</text>
<text x="90" y="180" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">attention + FFN</text>
<line x1="164" y1="164" x2="185" y2="164" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/>
<rect x="189" y="132" width="148" height="64" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="263" y="158" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="600">Logits</text>
<text x="263" y="180" text-anchor="middle" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">2.0, 1.0, 0.0</text>
<line x1="337" y1="164" x2="358" y2="164" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/>
<rect x="362" y="132" width="148" height="64" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="436" y="158" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="600">Softmax</text>
<text x="436" y="180" text-anchor="middle" fill="#f2c57c" font-family="system-ui,sans-serif" font-size="15">0.67, 0.24, 0.09</text>
<line x1="510" y1="164" x2="531" y2="164" stroke="#8b99a9" stroke-width="2" marker-end="url(#arr1)"/>
<rect x="535" y="132" width="148" height="64" rx="8" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="609" y="158" text-anchor="middle" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="600">Next token</text>
<text x="609" y="180" text-anchor="middle" fill="#86c5ff" font-family="system-ui,sans-serif" font-size="15">"on" (top pick)</text>
</svg><figcaption>One forward pass of a next-token language model. Raw text becomes integer IDs, then vectors, then scores (logits), and finally probabilities.</figcaption></figure>

To generate a longer reply, the model appends `"on"` to the prompt and runs the same pipeline again.

Used on [Tokenizers](learn-tokenizers.html) and [Decoding](learn-decoding.html).

## 2. Vectors, dot product, matrix shapes and transpose

A **vector** is an ordered list of numbers, like $\mathbf{u} = [2, -1, 3]$. You can write it across a row (a row vector) or stacked down a column (a column vector).

The **dot product** of two vectors of the same length multiplies matching entries and adds the results. It outputs one single number (a scalar):

$$\mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^{n} u_i v_i$$

Here $u_i$ is the $i$-th entry of $\mathbf{u}$, $v_i$ is the $i$-th entry of $\mathbf{v}$, and $n$ is the vector length. When vectors point in the same direction, the dot product is large and positive. Attention uses dot products to measure how strongly a query matches a key.

A **matrix** is a grid of numbers written with its shape as `(rows, columns)`. The **transpose** of a matrix $A$, written $A^\top$ or $A^T$, flips rows into columns. If $A$ has shape $(m, n)$, then $A^\top$ has shape $(n, m)$.

**Worked example.** Compute the dot product of $\mathbf{u} = [2, -1, 3]$ and $\mathbf{v} = [4, 2, -1]$:

$$\mathbf{u} \cdot \mathbf{v} = (2)(4) + (-1)(2) + (3)(-1) = 8 - 2 - 3 = 3$$

Now transpose the `(2, 3)` matrix $A$:

$$A = \begin{bmatrix} 1 & 2 & 0 \\ 3 & -1 & 4 \end{bmatrix} \quad \Longrightarrow \quad A^\top = \begin{bmatrix} 1 & 3 \\ 2 & -1 \\ 0 & 4 \end{bmatrix}$$

Row 1 of $A$ (`[1, 2, 0]`) becomes column 1 of $A^\top$. Row 2 (`[3, -1, 4]`) becomes column 2. The shape changes from `(2, 3)` to `(3, 2)`.

In self-attention, if input $X$ has shape $(T, d_{\text{model}})$ = `(5, 4)` and weight matrix $W_Q$ has shape `(4, 2)`, then $Q = X W_Q$ has shape `(5, 2)`. With $K$ also `(5, 2)`, transposing gives $K^\top$ of shape `(2, 5)`, so $Q K^\top$ has shape `(5, 5)`. Notice the inner `2` cancels out.

Used on [Attention by hand and masks](learn-attention.html) and [Position encodings](learn-positions.html).

## 3. Multiplying matrices by hand

You can multiply $A$ by $B$ to get $C = AB$ only when the number of **columns** in $A$ equals the number of **rows** in $B$:

$$(m, k) \times (k, n) = (m, n)$$

Here $m$ is rows of $A$, $k$ is the shared inner size, and $n$ is columns of $B$. Order matters: $AB$ is usually not equal to $BA$.

To fill entry $C_{r, c}$ (row $r$, column $c$ of the result), take the dot product of **row** $r$ **of** $A$ with **column** $c$ **of** $B$.

**Worked example.** Multiply a `(2, 2)` matrix by a `(2, 3)` matrix:

$$A = \begin{bmatrix} 1 & 3 \\ 2 & -1 \end{bmatrix}, \qquad B = \begin{bmatrix} 2 & 0 & 4 \\ 1 & 5 & -2 \end{bmatrix}$$

Inner sizes match (`2` and `2`), so $C = AB$ has shape `(2, 3)`. Compute each entry:

- Row 1, Col 1: $(1)(2) + (3)(1) = 2 + 3 = 5$
- Row 1, Col 2: $(1)(0) + (3)(5) = 0 + 15 = 15$
- Row 1, Col 3: $(1)(4) + (3)(-2) = 4 - 6 = -2$
- Row 2, Col 1: $(2)(2) + (-1)(1) = 4 - 1 = 3$
- Row 2, Col 2: $(2)(0) + (-1)(5) = 0 - 5 = -5$
- Row 2, Col 3: $(2)(4) + (-1)(-2) = 8 + 2 = 10$

$$C = AB = \begin{bmatrix} 5 & 15 & -2 \\ 3 & -5 & 10 \end{bmatrix}$$

Exam attention questions often multiply one row vector on the left of a matrix, like $\boldsymbol{z} W_O$. That uses the exact same rule for a `(1, 2)` by `(2, 2)` product:

$$[0.5, -1] \begin{bmatrix} 2 & 4 \\ 1 & -2 \end{bmatrix} = [(0.5)(2) + (-1)(1),\ (0.5)(4) + (-1)(-2)] = [0, 4]$$

Used on [Attention by hand and masks](learn-attention.html), [Position encodings](learn-positions.html) and [Transformer parts](learn-transformer.html).

## 4. Exponentials, natural log and log-probabilities

The number $e \approx 2.7183$ is Euler's constant. Raising $e$ to a power $x$ is written $e^x$ or $\exp(x)$. Every output $e^x$ is strictly positive, even when $x$ is negative:

- $e^0 = 1$
- $e^1 \approx 2.7183$
- $e^2 \approx 7.3891$
- $e^{0.5} = \sqrt{e} \approx 1.6487$
- $e^{-1} = 1 / e \approx 0.3679$

The **natural logarithm**, written $\ln(y)$ (or $\log(y)$ in machine learning), reverses $\exp$: if $e^x = y$, then $\ln(y) = x$. For any probability $p$ between `0` and `1`, $\ln(p) \le 0$.

Two rules matter in exams:

1. **Powers:** $a^{b} \cdot a^{c} = a^{b+c}$, and $a^{-b} = 1 / a^{b}$. For example, $10000^{-0.5} = 1 / \sqrt{10000} = 1 / 100 = 0.01$.
2. **Logs turn products into sums:** $\ln(a \cdot b) = \ln(a) + \ln(b)$.

Language models score a whole sentence by multiplying conditional token probabilities. Multiplying many small numbers like `0.001` quickly underflows toward `0` on a computer, so models add **log-probabilities** instead.

**Worked example.** Suppose a two-token sentence has $P(w_1) = 0.5$ and $P(w_2 \mid w_1) = 0.25$:

- Product of probabilities: $0.5 \times 0.25 = 0.125$.
- Log of each probability: $\ln(0.5) \approx -0.6931$ and $\ln(0.25) \approx -1.3863$.
- Sum of log-probabilities: $-0.6931 + (-1.3863) = -2.0794$.
- Convert back with $\exp$: $e^{-2.0794} \approx 0.1250$.

Higher (less negative) log-probability always means higher probability: $-0.6931 > -1.3863$, so $0.5 > 0.25$.

Used on [Decoding](learn-decoding.html) and [Position encodings](learn-positions.html).

## 5. Softmax and temperature

**Softmax** turns a vector of raw scores (logits) $\mathbf{z} = [z_1, z_2, \dots, z_V]$ into a valid probability distribution of length $V$:

$$P(i) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$$

Here $z_i$ is the logit for item $i$, and the denominator sums $e^{z_j}$ across all $V$ items. Every output sits strictly between `0` and `1`, all outputs sum to `1`, and the largest logit gets the largest probability.

:::key Shift invariance
Subtracting the same constant from every logit never changes softmax probabilities, because the factor cancels out between numerator and denominator. In hand calculations, subtracting the largest logit makes every exponent $\le 0$, so you avoid large powers of $e$.
:::

**Worked example.** Compute softmax for logits $\mathbf{z} = [2.0, 1.0, 0.0]$:

1. Exponentiate each logit:
   - $e^{2.0} \approx 7.3891$
   - $e^{1.0} \approx 2.7183$
   - $e^{0.0} = 1.0000$
2. Sum the exponentials: $7.3891 + 2.7183 + 1.0000 = 11.1073$.
3. Divide each exponential by the sum:
   - $P(1) = 7.3891 / 11.1073 \approx 0.6652$
   - $P(2) = 2.7183 / 11.1073 \approx 0.2447$
   - $P(3) = 1.0000 / 11.1073 \approx 0.0900$

Check the sum: $0.6652 + 0.2447 + 0.0900 = 0.9999$ (rounds to `1.0000`). If you subtract `2.0` first to get $[0.0, -1.0, -2.0]$, the exponentials $[1.0000, 0.3679, 0.1353]$ sum to `1.5032`, giving the exact same probabilities $[0.6652, 0.2447, 0.0900]$.

**Temperature scaling** divides every logit by a positive number $T$ before softmax: $P(i) = e^{z_i / T} / \sum_j e^{z_j / T}$, so $T < 1$ sharpens the peak (at $T = 0.5$, $P(1) = 0.8668$) while $T > 1$ flattens the distribution (at $T = 2.0$, $P(1) = 0.5065$).

Used on [Decoding](learn-decoding.html) and [Attention by hand and masks](learn-attention.html).

## 6. Sine, cosine, radians and 2D rotation

In LLM exams, every angle inside $\sin(\theta)$ and $\cos(\theta)$ is measured in **radians**, not degrees. One full circle is $360^\circ = 2\pi \approx 6.2832\text{ rad}$, so:

$$\text{radians} = \text{degrees} \times \frac{\pi}{180}$$

Keep two benchmarks in your head: $90^\circ = \pi/2 \approx 1.5708\text{ rad}$, and $1\text{ rad} \approx 57.30^\circ$.

A **2D rotation** turns a pair of numbers $(x, y)$ counterclockwise around the origin by an angle $\theta$ radians without changing its length $\sqrt{x^2 + y^2}$:

$$\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} x\cos\theta - y\sin\theta \\ x\sin\theta + y\cos\theta \end{bmatrix}$$

Here $(x, y)$ is the input coordinate pair, $\theta$ is the rotation angle in radians, and $(x', y')$ is the rotated pair. Rotary Position Embedding (RoPE) splits a vector of length $d$ into $d/2$ such pairs and rotates pair $i$ ($i = 1, \dots, d/2$) at position $p$ by angle $p\theta_i$, where $\theta_i = 10000^{-2(i-1)/d}$.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="2D vector (3, 1) rotated counterclockwise by 1 radian to (0.78, 3.06), preserving its length of square root of 10">
<defs><marker id="arrB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#86c5ff"/></marker><marker id="arrY" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#f2c57c"/></marker><marker id="arrG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#8b99a9"/></marker></defs>
<line x1="78" y1="202" x2="298" y2="202" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arrG)"/>
<line x1="115" y1="226" x2="115" y2="26" stroke="#8b99a9" stroke-width="1.5" marker-end="url(#arrG)"/>
<text x="307" y="207" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">x</text>
<text x="97" y="34" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">y</text>
<text x="97" y="220" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">0</text>
<path d="M253,156 A145.5,145.5 0 0 0 150.9,61.1" fill="none" stroke="#425164" stroke-width="1.5" stroke-dasharray="5 5"/>
<path d="M159,187 A46,46 0 0 0 126,158" fill="none" stroke="#e9eef4" stroke-width="1.5"/>
<text x="160" y="162" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="15">1 rad</text>
<line x1="115" y1="202" x2="250" y2="157" stroke="#86c5ff" stroke-width="3" marker-end="url(#arrB)"/>
<text x="260" y="160" fill="#86c5ff" font-family="system-ui,sans-serif" font-size="15" font-weight="600">v = (3, 1)</text>
<line x1="115" y1="202" x2="150" y2="65" stroke="#f2c57c" stroke-width="3" marker-end="url(#arrY)"/>
<text x="162" y="57" fill="#f2c57c" font-family="system-ui,sans-serif" font-size="15" font-weight="600">v' = (0.78, 3.06)</text>
<rect x="355" y="34" width="325" height="182" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="377" y="68" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="16" font-weight="600">Rotation by θ = 1 rad (57.3°)</text>
<text x="377" y="100" fill="#b4c0cd" font-family="system-ui,sans-serif" font-size="15">cos(1) = 0.5403,  sin(1) = 0.8415</text>
<text x="377" y="132" fill="#86c5ff" font-family="system-ui,sans-serif" font-size="15">x' = 3(0.5403) - 1(0.8415) = 0.7794</text>
<text x="377" y="160" fill="#f2c57c" font-family="system-ui,sans-serif" font-size="15">y' = 3(0.8415) + 1(0.5403) = 3.0647</text>
<text x="377" y="194" fill="#e9eef4" font-family="system-ui,sans-serif" font-size="15">Length unchanged: √10 ≈ 3.1623</text>
</svg><figcaption>Rotating a 2D vector keeps its length constant on the dashed circle and changes only its angle. Angles must be in radians.</figcaption></figure>

**Worked example.** Rotate $(x, y) = (3, 1)$ by $\theta = 1\text{ rad}$. With $\cos(1) \approx 0.5403$ and $\sin(1) \approx 0.8415$:

- $x' = 3(0.5403) - 1(0.8415) = 1.6209 - 0.8415 = 0.7794$
- $y' = 3(0.8415) + 1(0.5403) = 2.5245 + 0.5403 = 3.0648$ (unrounded: `3.0647`)

Check the length: $\sqrt{3^2 + 1^2} = \sqrt{10} \approx 3.1623$, and $\sqrt{0.7794^2 + 3.0647^2} \approx 3.1623$.

For a RoPE frequency check with $d = 4$ and position $p = 3$: pair $i = 1$ has $\theta_1 = 10000^{0} = 1$, so angle $p\theta_1 = 3\text{ rad}$ ($\cos(3) \approx -0.9900$, $\sin(3) \approx 0.1411$). Pair $i = 2$ has $\theta_2 = 10000^{-2/4} = 10000^{-0.5} = 0.01$, so angle $p\theta_2 = 0.03\text{ rad}$ ($\cos(0.03) \approx 0.9996$, $\sin(0.03) \approx 0.0300$).

Used on [Position encodings](learn-positions.html).

## 7. Layers, weights, biases, heads and parameters

A **layer** is one transformation block inside a neural network. A basic linear layer takes an input vector $\mathbf{x}$ of size $d_{\text{in}}$ and produces an output vector $\mathbf{y}$ of size $d_{\text{out}}$:

$$\mathbf{y} = \mathbf{x} W + \mathbf{b}$$

Here $W$ is the **weight** matrix of shape $(d_{\text{in}}, d_{\text{out}})$ and $\mathbf{b}$ is the **bias** vector of length $d_{\text{out}}$ (one number added per output slot). Every single number inside $W$ and $\mathbf{b}$ that training updates is one **parameter**.

An attention **head** is one parallel attention unit. Its own weight matrices turn the full model vector into shorter vectors of width $d_h$. With $H$ heads and model width $d_{\text{model}}$, each head uses width $d_h = d_{\text{model}} / H$.

An **encoder** reads the whole input at once, letting every token attend to both left and right context to build representations (as in BERT). A **decoder** generates text one token at a time using a causal mask so each token sees only earlier tokens (as in GPT).

**Worked example.** Count parameters in two small pieces:

- A linear layer with $d_{\text{in}} = 4$, $d_{\text{out}} = 3$, and a bias: $W$ has $4 \times 3 = 12$ weights, $\mathbf{b}$ has `3` biases, so total parameters = $12 + 3 = 15$. (Without bias, the answer is `12`.)
- A model with $d_{\text{model}} = 16$ and $H = 4$ heads splits into head dimension $d_h = 16 / 4 = 4$. One attention layer with four projection matrices $W_Q, W_K, W_V, W_O$ of shape `(4, 4)` and no biases has $4 \times (4 \times 4) = 64$ parameters.

Used on [Transformer parts](learn-transformer.html), [Attention by hand and masks](learn-attention.html), [BERT and GPT](learn-bertgpt.html) and [T5, BART and objectives](learn-t5bart.html).

## 8. Mean and variance

Normalization keeps numbers in a steady range as they pass through many layers. It needs two numbers for a list $\mathbf{x} = [x_1, x_2, \dots, x_n]$ of $n$ values:

1. **Mean** ($\mu$): the average value, $\mu = \frac{1}{n} \sum_{i=1}^{n} x_i$.
2. **Population variance** ($\sigma^2$): the average squared gap from the mean, dividing by $n$ (not $n - 1$):

$$\sigma^2 = \frac{1}{n} \sum_{i=1}^{n} (x_i - \mu)^2, \qquad \sigma = \sqrt{\sigma^2}$$

Here $\sigma$ is the **standard deviation**. Layer Normalization centers each token vector by subtracting $\mu$ and divides by $\sigma$ (with a tiny $\epsilon$ added inside the square root in practice to prevent dividing by zero): $\hat{x}_i = (x_i - \mu) / \sigma$.

**Worked example.** Normalize $\mathbf{x} = [2, 4, 4, 6]$ ($n = 4$):

1. Mean: $\mu = (2 + 4 + 4 + 6) / 4 = 16 / 4 = 4$.
2. Squared gaps from $\mu$: $(2-4)^2 = 4$, $(4-4)^2 = 0$, $(4-4)^2 = 0$, $(6-4)^2 = 4$.
3. Variance (divide by $n = 4$): $\sigma^2 = (4 + 0 + 0 + 4) / 4 = 8 / 4 = 2$.
4. Standard deviation: $\sigma = \sqrt{2} \approx 1.4142$.
5. Normalized values: $[-2/1.4142,\ 0,\ 0,\ 2/1.4142] \approx [-1.4142,\ 0,\ 0,\ 1.4142]$.

Check: the new mean is `0.0` and the new variance is `(2 + 0 + 0 + 2) / 4 = 1.0`.

Used on [Transformer parts](learn-transformer.html).

## 9. Growth: $O(T)$, $O(T^2)$ and doubling length

Big-O notation describes how fast work or memory grows as the input sequence length $T$ increases. It drops constant multipliers like `1/2` or `2` and keeps only the fastest-growing term.

- $O(T)$ **(linear):** work grows in step with $T$. Doubling $T$ multiplies the work by `2`.
- $O(T^2)$ **(quadratic):** work grows like $T \times T$. Doubling $T$ multiplies the work by $2^2 = 4$.

**Worked example.** Compare three operations as $T$ doubles from `1,000` to `2,000` to `4,000`:

| Operation | Formula | $T = 1{,}000$ | $T = 2{,}000$ | $T = 4{,}000$ | Effect of doubling $T$ |
| --- | --- | --- | --- | --- | --- |
| Full self-attention pairs | $T^2$ | 1,000,000 | 4,000,000 | 16,000,000 | $\times 4$ |
| Causal half-matrix | $T(T+1)/2$ | 500,500 | 2,001,000 | 8,002,000 | $\approx \times 4$ |
| Block attention ($B = 128$) | $T \cdot B$ | 128,000 | 256,000 | 512,000 | $\times 2$ |

Notice the trap in row 2: causal masking cuts the entries roughly in half, but the dominant term is still $T^2/2$, so it is still $O(T^2)$ and still roughly quadruples when $T$ doubles.

Used on [Fast and sparse attention](learn-fastattn.html) and [KV cache, MQA and GQA](learn-kvcache.html).

## 10. Bits, bytes, KB, MB, GB and precision

Computer memory counts **bits** (`0` or `1`). One **byte** equals `8` bits. Model memory and KV cache questions use binary powers of `1024`:

- $1\text{ KB} = 1024\text{ bytes}$
- $1\text{ MB} = 1024^2 = 1{,}048{,}576\text{ bytes}$
- $1\text{ GB} = 1024^3 = 1{,}073{,}741{,}824\text{ bytes}$

(Decimal SI units use `1000` instead of `1024`; always follow the exact conversion if a question states one.)

A number's **precision** sets how many bits store each scalar:

| Format | Bits per number | Bytes per number | Common use |
| --- | --- | --- | --- |
| FP32 | 32 bits | 4 bytes | Full-precision weights and sums |
| FP16 / BF16 | 16 bits | 2 bytes | Standard inference and KV cache |
| INT8 | 8 bits | 1 byte | Quantized storage |

Total memory in bytes equals $\text{number of elements} \times \text{bytes per element}$.

**Worked example.** A tensor of shape `(2048, 1024)` holds $2048 \times 1024 = 2{,}097{,}152$ numbers.

- **FP32 (4 B):** $2{,}097{,}152 \times 4 = 8{,}388{,}608\text{ B} = 8{,}388{,}608 / 1{,}048{,}576 = 8\text{ MB}$.
- **FP16 (2 B):** $2{,}097{,}152 \times 2 = 4{,}194{,}304\text{ B} = 4\text{ MB}$.
- **INT8 (1 B):** $2{,}097{,}152 \times 1 = 2{,}097{,}152\text{ B} = 2\text{ MB}$.

To convert between `GB` and `MB` in the binary convention, multiply or divide by `1024`: `1.5 GB` equals $1.5 \times 1024 = 1536\text{ MB}$.

Used on [KV cache, MQA and GQA](learn-kvcache.html).

## 11. Calculator routine for number questions

Most lost marks on numerical questions come from calculator settings and rounding, not from forgetting the formula. Follow this five-step routine on every calculation:

1. **Check angle mode first.** Switch the calculator to **RAD** before touching $\sin$ or $\cos$. On $\cos(2)$, radian mode gives `-0.4161`, while degree mode gives `+0.9994` (wrong sign and wrong size).
2. **Write the formula before plugging in.** State shapes, signs ($i - j$ vs $j - i$), and every factor of `2`.
3. **Keep full precision in intermediate steps.** Round only the final answer to the requested decimal places. Using logits `[2.0, 1.0, 0.0]`, exact intermediates give $P(1) = 7.389056 / 11.107338 = 0.6652$. Rounding each $e^z$ to one decimal place first (`7.4`, `2.7`, `1.0`) gives `7.4 / 11.1 = 0.6667`, shifting the answer.
4. **Read the requested unit twice.** Check whether the answer box wants bits or bytes, bytes or MB, KB or GB, or decimal probability vs percentage.
5. **Sanity-check the output.** Probabilities must lie in `[0, 1]` and sum to `1`. A rotated vector must keep the same length. Memory in FP16 must be half of FP32.

Used on [Position encodings](learn-positions.html), [Decoding](learn-decoding.html) and [KV cache, MQA and GQA](learn-kvcache.html).

## Do not lose marks here

- **Degrees instead of radians:** wrong $\cos(2) = 0.9994$; right $\cos(2) = -0.4161$.
- **Multiplying by temperature** $T$: wrong $e^{z_i \cdot T}$; right $e^{z_i / T}$.
- **Dividing variance by** $n - 1$: wrong for LayerNorm; right uses population variance divided by $n$.
- **Confusing bits with bytes for FP16:** wrong `16 bytes` per number; right $16\text{ bits} = 2\text{ bytes}$ per number.
- **Assuming causal attention is** $O(T)$: wrong; $T(T+1)/2$ is still $O(T^2)$ and roughly quadruples when $T$ doubles.
- **Rounding too early in softmax:** wrong `7.4 / 11.1 = 0.6667`; right keeps full precision to get `0.6652`.

## Two-minute recap

- Text flows through tokens, integer IDs, embeddings, layers, raw logits, softmax probabilities, and a decoding rule.
- Dot product multiplies matching entries and adds them; matrix multiply pairs rows of the left matrix with columns of the right: $(m, k) \times (k, n) = (m, n)$.
- Transpose swaps rows and columns; $K$ of shape $(T, d)$ gives $K^\top$ of shape $(d, T)$ and $Q K^\top$ of shape $(T, T)$.
- Logs turn products into sums so models add negative log-probabilities instead of multiplying tiny numbers.
- Softmax turns logits into probabilities summing to `1`; temperature divides logits by $T$ before softmax.
- RoPE uses radians and 2D rotations that preserve vector length: $(x\cos\theta - y\sin\theta,\ x\sin\theta + y\cos\theta)$.
- Parameters are all learnable weights and biases; LayerNorm divides variance by $n$.
- Doubling $T$ multiplies $O(T)$ work by `2` and $O(T^2)$ work (even causal half-matrices) by roughly `4`.
- GPU memory uses $1\text{ byte} = 8\text{ bits}$, $1\text{ MB} = 1024^2\text{ bytes}$, FP32 = `4 B`, FP16 = `2 B`, and INT8 = `1 B`.

## Key terms

- **Bias**: A learnable vector added to a layer's output after multiplying by the weight matrix.
- **Byte**: A unit of computer memory equal to 8 bits.
- **Decoder**: A Transformer architecture that uses causal masking so each token attends only to earlier tokens when generating text.
- **Dot product**: The sum of element-by-element products of two equal-length vectors, returning one scalar number.
- **Embedding**: A learned vector of numbers representing a token ID inside the model.
- **Encoder**: A Transformer architecture that allows every token to attend to both left and right context simultaneously.
- **Head**: One parallel attention unit inside a multi-head layer, operating on width $d_{\text{model}} / H$.
- **Logit**: A raw, unnormalized score produced for a vocabulary token before applying softmax.
- **Parameter**: Any individual learnable number (weight or bias entry) updated during model training.
- **Precision**: The number of bits used to store one numeric value, such as 32 bits for FP32 or 16 bits for FP16.
- **Radian**: The standard unit of angle measure in calculus and LLM formulas, where $2\pi$ radians equals 360 degrees.
- **Softmax**: A function that exponentiates raw scores and divides by their sum so all outputs are positive and total 1.
- **Token**: A small chunk of text (word, subword, or symbol) mapped to one integer ID from the model vocabulary.
- **Transpose**: The matrix operation that turns rows into columns, swapping shape $(m, n)$ to $(n, m)$.
- **Variance**: The average squared distance from the mean, computed by dividing by $n$ in Layer Normalization.
