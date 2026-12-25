Standard self-attention compares every token against every other token, so its time and memory grow with the square of sequence length. Fast and sparse attention methods shrink that cost by restricting which pairs interact, reordering matrix multiplications, or minimizing GPU memory transfers. On the exam, you compute cost formulas, doubling factors, active block or entry counts, permutation masks, sparsity percentages, and distinguish linear attention from Flash Attention.

:::pre You need
- Vectors, matrix multiplication, dot products, powers, softmax, big-O growth, and bytes: [the maths page](learn-foundations.html).
- Queries $Q$, keys $K$, values $V$, and multi-head self-attention: [the attention page](learn-attention.html).
- Floor division $\lfloor x \rfloor$: round down ($\lfloor 3/4 \rfloor = 0$, $\lfloor 9/4 \rfloor = 2$).
- Factorial $n!$: product $1 \times 2 \times \dots \times n$ ($4! = 24$).
- Permutation: an ordering of $n$ distinct indices with no repeats.
:::

## What gets asked

Counts cover the 7 end-term papers from May 2025 to May 2026.

| Pattern | Papers | Marks | Per part | Core task |
|---|---|---|---|---|
| Block attention | 4 of 7 | 19 | 1 to 3 | $\mathcal{O}(TBd)$ or $\mathcal{O}(T^2 d / n)$, block counts, $\pi$, $n!$, sparsity % |
| Sparse patterns | 5 of 7 | 13 | 2 to 3 | Sum $w+r+g$, read mask grids, judge local/global claims |
| Strided local cost | 2 of 7 | 8 | 2 to 3 | $Tcd$ multiplications, doubling factor, single-layer limit |
| Quadratic cost | 3 of 7 | 8 | 1 to 3 | $\mathcal{O}(T^2 d)$, $QK^\top$ bottleneck, $4\times$ attention vs $2\times$ FFN |
| Flash and linear | 2 of 7 | 7 | 2 to 3 | $Q(K^\top V)$ as $\mathcal{O}(Td^2)$, IO-awareness, tiling, fusion, recomputation |

This topic appears in all 7 papers. Almost every mark comes from short arithmetic or knowing which property belongs to which variant.

## Full attention cost and what doubling does

Checking every word in a long article against every other word squares the workload whenever the article doubles. That all-pairs comparison is full self-attention.

### Matrix multiplication cost

Multiplying $(m \times k)$ by $(k \times n)$ fills $m \cdot n$ entries, each a dot product of length $k$ requiring $k$ multiplications. Total multiplication count is $m \cdot k \cdot n$, written $\mathcal{O}(mkn)$. For example, $(3 \times 4)$ times $(4 \times 5)$ uses $3 \times 4 \times 5 = 60$ multiplications. Big-O drops constant factors and keeps the fastest-growing term.

### Cost of one self-attention layer

Let $T$ be sequence length (also written $L$) and $d$ be head dimension, with $Q, K, V \in \mathbb{R}^{T \times d}$:

1. **$QK^\top$:** $(T \times d)(d \times T) \to (T \times T)$ in $\mathcal{O}(T^2 d)$ time and $\mathcal{O}(T^2)$ memory.
2. **Softmax:** touches all $T^2$ entries in $\mathcal{O}(T^2)$ time (dominated by step 1).
3. **$AV$:** $(T \times T)(T \times d) \to (T \times d)$ in $\mathcal{O}(T^2 d)$ time.

Total: **time $\mathcal{O}(T^2 d)$** and **memory $\mathcal{O}(T^2)$**. The primary step that creates the $T \times T$ score matrix is $QK^\top$. Across batch size $B_{\text{batch}}$, $n_h$ heads, and $d_{\text{model}} = n_h d$:

$$\text{MHA memory (elements)} = \underbrace{3 B_{\text{batch}} T d_{\text{model}}}_{Q,\,K,\,V} + \underbrace{B_{\text{batch}} n_h T^2}_{\text{attention matrices}}$$

Other sublayers stay linear in $T$: projections ($XW_Q, XW_K, XW_V$) cost $\mathcal{O}(T d_{\text{model}}^2)$, the position-wise FFN costs $\mathcal{O}(T d_{\text{model}} d_{\text{ff}})$ because it processes each token independently, and layer normalization costs $\mathcal{O}(T d_{\text{model}})$.

### Doubling $T$

With $d_{\text{model}}, d_{\text{ff}}, n_h$ fixed, replace $T$ by $2T$:

- Attention score memory and FLOPs ($QK^\top, AV$): $(2T)^2 / T^2 = \mathbf{4}$.
- FFN FLOPs and projections: $(2T) / T = \mathbf{2}$.

Worked example: $T = 2048$, $n_h = 8$, $d = 64$ ($d_{\text{model}} = 512$), $d_{\text{ff}} = 2048$, FP32 ($4$ bytes/float), batch $1$.
- At $T = 2048$: $Q, K, V$ together hold $3 \times 2048 \times 512 \times 4 = 12{,}582{,}912$ bytes ($12.00\text{ MiB}$). Score matrices hold $8 \times 2048^2 \times 4 = 134{,}217{,}728$ bytes ($128.00\text{ MiB}$). One $QK^\top$ per head does $2048^2 \times 64 = 268{,}435{,}456$ multiplications; the first FFN layer does $2048 \times 512 \times 2048 = 2{,}147{,}483{,}648$ multiplications.
- At $T = 4096$: $Q, K, V$ take $25{,}165{,}824$ bytes ($24.00\text{ MiB}$, **$2\times$**). Score memory hits $536{,}870{,}912$ bytes ($512.00\text{ MiB}$, **$4\times$**), $QK^\top$ hits $1{,}073{,}741{,}824$ (**$4\times$**), and FFN hits $4{,}294{,}967{,}296$ (**$2\times$**).

Do not confuse linear-projection cost with attention-score cost. Computing $Q = XW_Q$ and $K = XW_K$ multiplies $(T \times d_{\text{model}})(d_{\text{model}} \times d_{\text{model}})$, costing $\mathcal{O}(T d_{\text{model}}^2)$. Computing the score matrix $QK^\top$ costs $\mathcal{O}(T^2 d)$.

:::note What counts as a long-sequence fix
Valid fixes cut the $T^2$ growth inside attention: sparse masks, or low-rank projections like **Linformer** that compress $K, V$ to length $k \ll T$ for $\mathcal{O}(kTd)$ time. Widening the FFN or swapping softmax for another pointwise activation on $QK^\top$ keeps the $\mathcal{O}(T^2)$ bottleneck.
:::

{{pyq:6406531863548}}

## The local window: approximate and exact counts

Most sentences depend mainly on nearby words. **Strided local attention** keeps a fixed window of size $c$ centred on each token (roughly $\lfloor c/2 \rfloor$ left and right).

### Cost and doubling $T$

Each of $T$ queries multiplies with $c$ keys of length $d$:

$$\text{Time} = \mathcal{O}(T \cdot c \cdot d), \qquad \text{Score memory} = \mathcal{O}(T \cdot c)$$

With $c$ fixed, cost is **linear in $T$**. Doubling $T$ from $200$ to $400$ with $c = 8, d = 32$:
- $T = 200$: $200 \times 8 \times 32 = 51{,}200$ multiplications.
- $T = 400$: $400 \times 8 \times 32 = 102{,}400$ multiplications.
- Ratio: **$2$** (not $4$).

### Approximate versus exact count

**Approximate (ignoring boundaries):** Assume every query sees all $c$ keys.
- $QK^\top$ entries: $T \cdot c$.
- $QK^\top$ multiplications: $T \cdot c \cdot d$.

Example: $T = 500, c = 8, d = 32 \implies 500 \times 8 = 4{,}000$ scores and $4{,}000 \times 32 = 128{,}000$ multiplications.

**Exact (edges cut off):** Tokens near $0$ and $T - 1$ lack neighbours past the sequence ends. For odd $c = 2k + 1$ ($k$ tokens each side), the first $k$ tokens miss $k + (k-1) + \dots + 1 = k(k+1)/2$ left neighbours, and the last $k$ tokens miss the same on the right. When $T \ge c$:

$$\text{Exact entries} = T \cdot c - k(k+1)$$

Example: $T = 12, c = 5$ ($k = 2$).
- Per-row counts: `[3, 4, 5, 5, 5, 5, 5, 5, 5, 5, 4, 3]`, summing to $54$.
- Formula: $12 \times 5 - 2 \times 3 = 60 - 6 = 54$ (the approximate count $60$ ignores both ends).

When a question gives $T, c, d$ for an even window "$c/2$ left, $c/2$ right" and omits boundaries, use $T \cdot c \cdot d$.

### Dilated attention and single-layer limit

**Dilated attention** spaces the $c$ attended positions by a gap $r$ ($i \pm r, i \pm 2r, \dots$). Each query still reads $c$ keys, so complexity stays $\mathcal{O}(cTd)$ while reach grows.

One local layer has a **limited receptive field**: distant tokens cannot interact directly in that layer. Stacking layers expands the receptive field like dilated convolutions in CNNs. With $c = 5$ ($k = 2$ on each side), token $6$ sees positions $4$ through $8$ after layer $1$ (width $5$), then indirectly reaches $2$ through $10$ after layer $2$ (width $9$), adding $2k$ tokens per layer (capped at $T$). Local attention remains parallel on GPUs and uses less memory than full attention, though it does not always beat full attention on short or global tasks.

{{pyq:6406532124848}}

{{pyq:6406532124851}}

## Block patterns, permutations, and sparsity

**Block attention** splits $T$ tokens into $n$ non-overlapping chunks of size $B$ (also written $b$), where $B = T/n$. The $T \times T$ matrix becomes an $n \times n$ grid of $B \times B$ blocks.

### Complexity in both forms

With one active block per row (e.g., main diagonal), $n = T/B$ blocks each cost $\mathcal{O}(B^2 d)$:

$$\text{Total cost} = \frac{T}{B} \cdot \mathcal{O}(B^2 d) = \mathcal{O}(T B d) = \mathcal{O}\!\left(\frac{T^2}{n} \cdot d\right)$$

Fixed $B$ scales linearly in $T$; fixed $n$ scales as $T^2 / n$. Do not stop at one block's cost $\mathcal{O}((T/n)^2 d)$, and do not divide $T^2$ by $B$.

### Counting active $B \times B$ blocks

A block-sparse kernel skips zero blocks. For $T/B$ block-rows, keeping $1$ main diagonal block plus $k$ random off-diagonal blocks per block-row gives:

$$\text{Active blocks} = \frac{T}{B} \cdot (1 + k)$$

Example: $T = 512, B = 64, k = 2$. There are $512 / 64 = 8$ block-rows and $1 + 2 = 3$ active blocks per row, so $8 \times 3 = 24$ block computations (out of $8^2 = 64$ dense blocks). Do not add only $k$ blocks once for the whole matrix; the wording "per block-row" multiplies $k$ by $T/B$. Only multiply by $B^2$ if asked for scalar entries ($24 \times 64^2 = 98{,}304$).

:::trap Masking after computing $QK^\top$
An older exam question multiplies full $A = \text{softmax}(QK^\top)$ element-wise by a 4-block mask $M$. Because $QK^\top$, softmax, and $A \odot M$ still touch all $T^2$ entries (and Big-O drops $1/4$), complexity stays $\mathcal{O}(T^2)$. Real speedups must skip masked blocks before computing them.
:::

### Permutations $\pi$ and sparsity

A **permutation** $\pi$ of $\{0, \dots, n - 1\}$ sends query row block $r$ to key column block $\pi(r)$. Using 0-based indices $i, j$:

$$M_{ij} = \begin{cases} 1 & \text{if } \pi\!\left(\left\lfloor \frac{in}{T} \right\rfloor\right) = \left\lfloor \frac{jn}{T} \right\rfloor, \\ 0 & \text{otherwise} \end{cases}$$

Since $b = T/n$, $\lfloor in/T \rfloor = \lfloor i/b \rfloor$. The **identity permutation** $(0, 1, \dots, n-1)$ keeps the diagonal blocks and matters most empirically; random permutations add long-range links. In multi-head block attention, different heads can use different permutations so the model gathers local and distant context in parallel.

<figure><svg viewBox="0 0 700 320" role="img" aria-label="4 by 4 block permutation attention mask for T equals 16, n equals 4, and pi equals (2, 0, 3, 1)"><text x="224" y="26" fill="#e9eef4" font-family="sans-serif" font-size="16" font-weight="bold" text-anchor="middle">Key column block j (b = 4 tokens each)</text><text x="140" y="48" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">0</text><text x="140" y="65" fill="#b4c0cd" font-family="sans-serif" font-size="15" text-anchor="middle">0-3</text><text x="196" y="48" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">1</text><text x="196" y="65" fill="#b4c0cd" font-family="sans-serif" font-size="15" text-anchor="middle">4-7</text><text x="252" y="48" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">2</text><text x="252" y="65" fill="#b4c0cd" font-family="sans-serif" font-size="15" text-anchor="middle">8-11</text><text x="308" y="48" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">3</text><text x="308" y="65" fill="#b4c0cd" font-family="sans-serif" font-size="15" text-anchor="middle">12-15</text><text x="18" y="184" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle" transform="rotate(-90 18 184)">Query row block r</text><text x="102" y="96" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="end">r=0</text><text x="102" y="115" fill="#b4c0cd" font-family="sans-serif" font-size="15" text-anchor="end">0-3</text><rect x="112" y="72" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="140" y="105" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><rect x="168" y="72" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="196" y="105" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><rect x="224" y="72" width="56" height="56" fill="#86c5ff" stroke="#425164" stroke-width="1.5"/><text x="252" y="105" fill="#131922" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">1</text><rect x="280" y="72" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="308" y="105" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><text x="102" y="152" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="end">r=1</text><text x="102" y="171" fill="#b4c0cd" font-family="sans-serif" font-size="15" text-anchor="end">4-7</text><rect x="112" y="128" width="56" height="56" fill="#86c5ff" stroke="#425164" stroke-width="1.5"/><text x="140" y="161" fill="#131922" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">1</text><rect x="168" y="128" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="196" y="161" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><rect x="224" y="128" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="252" y="161" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><rect x="280" y="128" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="308" y="161" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><text x="102" y="208" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="end">r=2</text><text x="102" y="227" fill="#b4c0cd" font-family="sans-serif" font-size="15" text-anchor="end">8-11</text><rect x="112" y="184" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="140" y="217" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><rect x="168" y="184" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="196" y="217" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><rect x="224" y="184" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="252" y="217" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><rect x="280" y="184" width="56" height="56" fill="#86c5ff" stroke="#425164" stroke-width="1.5"/><text x="308" y="217" fill="#131922" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">1</text><text x="102" y="264" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="end">r=3</text><text x="102" y="283" fill="#b4c0cd" font-family="sans-serif" font-size="15" text-anchor="end">12-15</text><rect x="112" y="240" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="140" y="273" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><rect x="168" y="240" width="56" height="56" fill="#86c5ff" stroke="#425164" stroke-width="1.5"/><text x="196" y="273" fill="#131922" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">1</text><rect x="224" y="240" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="252" y="273" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><rect x="280" y="240" width="56" height="56" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="308" y="273" fill="#8b99a9" font-family="sans-serif" font-size="15" text-anchor="middle">0</text><rect x="368" y="72" width="310" height="224" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/><text x="386" y="102" fill="#e9eef4" font-family="sans-serif" font-size="16" font-weight="bold">Read row by row (top to bottom):</text><text x="392" y="134" fill="#b4c0cd" font-family="monospace" font-size="15">r=0 → col 2 · π(0)=2</text><text x="392" y="160" fill="#b4c0cd" font-family="monospace" font-size="15">r=1 → col 0 · π(1)=0</text><text x="392" y="186" fill="#b4c0cd" font-family="monospace" font-size="15">r=2 → col 3 · π(2)=3</text><text x="392" y="212" fill="#b4c0cd" font-family="monospace" font-size="15">r=3 → col 1 · π(3)=1</text><line x1="386" y1="230" x2="660" y2="230" stroke="#425164" stroke-width="1"/><text x="386" y="254" fill="#86c5ff" font-family="sans-serif" font-size="16" font-weight="bold">π = (2, 0, 3, 1)</text><text x="386" y="279" fill="#f2c57c" font-family="sans-serif" font-size="15">Col-by-col trap: (1, 3, 0, 2)</text></svg><figcaption>Read a permutation mask row by row to find π(r). Scanning columns gives the inverse permutation.</figcaption></figure>

Entry check for $T=16, n=4, b=4, \pi=(2,0,3,1)$:
- $M[0,1]$: $r=0$, col $0$, $\pi(0)=2 \ne 0 \implies 0$.
- $M[3,10]$: $r=0$, col $2$, $\pi(0)=2 \implies 1$.
- $M[4,1]$: $r=1$, col $0$, $\pi(1)=0 \implies 1$.
- $M[15,7]$: $r=3$, col $1$, $\pi(3)=1 \implies 1$. Sum: $3$.

Key counts:
- **Possible permutations:** $n!$ (for $n=4$, $4! = 24$; not $n^n$ or $T!$).
- **Non-zero entries:** $nb^2 = T^2 / n$.
- **Sparsity (% zeros):** $\left(1 - \frac{1}{n}\right) \times 100\%$. For $T=24, n=4$ ($b=6$): $576 - 144 = 432$ zeros out of $576$, so **$75\%$** sparsity ($25\%$ density).

{{pyq:6406531863533}}

{{pyq:6406531422533}}

## Random and global tokens

Think of a transit map. A local window lets you walk to neighbouring stations, global tokens act as a central hub wired to every station, and random tokens add a few direct cross-city links. Two shortcuts restore long-range links while keeping cost linear in $T$:

- **Global tokens ($g$):** Special tokens (like `[CLS]`) attend to the entire sequence and are attended to by every token ($\mathcal{O}(gTd)$). **Longformer** combines local windows with global tokens.
- **Random tokens ($r$):** Each query also attends to $r$ random keys, creating short hops across long documents.

**BigBird** combines local ($w$), random ($r$), and global ($g$) tokens. Treating sets as disjoint, each token performs:

$$\text{Scores per token} = w + r + g$$

Add them; never multiply. Total time is $\mathcal{O}((w+r+g)Td)$, linear in $T$ for constants $w, r, g$. The random links are what let BigBird approximate full attention when layers are stacked.

Example: $T = 2048, w = 16, r = 4, g = 8$. Per token: $16 + 4 + 8 = 28$ scores. Whole layer: $2048 \times 28 = 57{,}344$ scores versus $2048^2 = 4{,}194{,}304$ for full attention ($73.1\times$ fewer).

**Reformer** (LSH attention) hashes similar vectors into shared buckets for $\mathcal{O}(T \log T)$ cost, requiring $W_Q = W_K$ ($Q = K$).

{{pyq:6406531863543}}

{{pyq:6406532124849}}

## Recognising patterns from a picture

Check any mask grid in this four-step order:

1. **Full row or column filled:** **Local + global attention**.
2. **Disjoint square blocks** along the diagonal: **Sparse block attention** (one block per row off-diagonal: permuted block attention).
3. **Uniform diagonal band** (or parallel dashed offsets): **Strided local** (or dilated local).
4. **Irregular scattered cells** with no full line or band: **Random local attention**.

<figure><svg viewBox="0 0 700 220" role="img" aria-label="Four 6 by 6 attention mask patterns: strided local, local plus global, random local, and sparse block"><text x="94" y="22" fill="#b4c0cd" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">(a)</text><rect x="22" y="32" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="46" y="32" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="70" y="32" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="94" y="32" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="118" y="32" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="142" y="32" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="22" y="56" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="46" y="56" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="70" y="56" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="94" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="118" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="142" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="22" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="46" y="80" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="70" y="80" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="94" y="80" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="118" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="142" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="22" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="46" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="70" y="104" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="94" y="104" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="118" y="104" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="142" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="22" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="46" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="70" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="94" y="128" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="118" y="128" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="142" y="128" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="22" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="46" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="70" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="94" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="118" y="152" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="142" y="152" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="22" y="32" width="144" height="144" fill="none" stroke="#8b99a9" stroke-width="1.5"/><text x="94" y="200" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">Strided local</text><text x="264" y="22" fill="#b4c0cd" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">(b)</text><rect x="192" y="32" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="216" y="32" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="240" y="32" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="264" y="32" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="288" y="32" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="312" y="32" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="192" y="56" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="216" y="56" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="240" y="56" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="264" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="288" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="312" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="192" y="80" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="216" y="80" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="240" y="80" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="264" y="80" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="288" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="312" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="192" y="104" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="216" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="240" y="104" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="264" y="104" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="288" y="104" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="312" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="192" y="128" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="216" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="240" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="264" y="128" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="288" y="128" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="312" y="128" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="192" y="152" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="216" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="240" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="264" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="288" y="152" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="312" y="152" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="192" y="32" width="144" height="144" fill="none" stroke="#8b99a9" stroke-width="1.5"/><text x="264" y="200" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">Local + global</text><text x="434" y="22" fill="#b4c0cd" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">(c)</text><rect x="362" y="32" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="386" y="32" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="410" y="32" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="434" y="32" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="458" y="32" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="482" y="32" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="362" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="386" y="56" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="410" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="434" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="458" y="56" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="482" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="362" y="80" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="386" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="410" y="80" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="434" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="458" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="482" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="362" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="386" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="410" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="434" y="104" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="458" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="482" y="104" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="362" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="386" y="128" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="410" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="434" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="458" y="128" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="482" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="362" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="386" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="410" y="152" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="434" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="458" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="482" y="152" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="362" y="32" width="144" height="144" fill="none" stroke="#8b99a9" stroke-width="1.5"/><text x="434" y="200" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">Random local</text><text x="604" y="22" fill="#b4c0cd" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">(d)</text><rect x="532" y="32" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="556" y="32" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="580" y="32" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="604" y="32" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="628" y="32" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="652" y="32" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="532" y="56" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="556" y="56" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="580" y="56" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="604" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="628" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="652" y="56" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="532" y="80" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="556" y="80" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="580" y="80" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="604" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="628" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="652" y="80" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="532" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="556" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="580" y="104" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="604" y="104" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="628" y="104" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="652" y="104" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="532" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="556" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="580" y="128" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="604" y="128" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="628" y="128" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="652" y="128" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="532" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="556" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="580" y="152" width="24" height="24" fill="#1e2732" stroke="#425164" stroke-width="1"/><rect x="604" y="152" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="628" y="152" width="24" height="24" fill="#f2c57c" stroke="#425164" stroke-width="1"/><rect x="652" y="152" width="24" height="24" fill="#86c5ff" stroke="#425164" stroke-width="1"/><rect x="532" y="32" width="144" height="144" fill="none" stroke="#8b99a9" stroke-width="1.5"/><text x="604" y="200" fill="#e9eef4" font-family="sans-serif" font-size="15" font-weight="bold" text-anchor="middle">Sparse block</text></svg><figcaption>Blue marks diagonal self-attention; amber marks off-diagonal attended cells; dark cells are masked out.</figcaption></figure>

Explore how these masks change active cells and sparsity below.

{{widget:mask}}

## Linear attention

Standard $\text{softmax}(QK^\top / \sqrt{d})V$ traps $Q$ and $K$ inside the exponential, forcing you to build the $T \times T$ matrix first. **Kernel-based linear attention** replaces that exponential with a factorizable feature map $\phi: \mathbb{R}^d \to \mathbb{R}^r$, so matrix associativity moves the parentheses:

$$(\phi(Q)\phi(K)^\top)V = \phi(Q)(\phi(K)^\top V)$$

In exam notation, this becomes $Q(K^\top V)$ with $Q, K, V \in \mathbb{R}^{T \times d}$:

1. $S = K^\top V$: $(d \times T)(T \times d) \to (d \times d)$ in $\mathcal{O}(Td^2)$.
2. $QS$: $(T \times d)(d \times d) \to (T \times d)$ in $\mathcal{O}(Td^2)$.
3. Total: **$\mathcal{O}(Td^2)$**, linear in $T$ and **quadratic in $d$**.

Example: $T = 4096, d = 64$. Full $(QK^\top)V$ takes $2 \times 4096^2 \times 64 = 2{,}147{,}483{,}648$ multiplications; reordered $Q(K^\top V)$ takes $2 \times 4096 \times 64^2 = 33{,}554{,}432$ (**$64\times$ fewer**, equal to $T/d$). Notice the crossover: reordering only helps when $T > d$. If $T = 32$ and $d = 64$, then $T^2 d = 65{,}536$ is smaller than $T d^2 = 131{,}072$. With $r$ random features (Performer), cost is $\mathcal{O}(Trd)$ and row normalization reuses the same associative trick via $\phi(Q)(\phi(K)^\top \mathbf{1})$ so the $T \times T$ matrix is never built.

{{pyq:6406532136810}}

## Flash Attention

On modern GPUs, **moving data** between slow, large **HBM** ($40$ to $80\text{ GB}$, $\sim 1.5\text{ TB/s}$) and tiny, fast on-chip **SRAM** ($\sim 20\text{ MB}$, $\sim 19\text{ TB/s}$) limits speed more than arithmetic. Standard attention is **memory-bandwidth bound** because of repeated HBM round trips:
- Read $Q, K$ from HBM, compute $S = QK^\top$, write the $T \times T$ matrix $S$ back to HBM.
- Read $S$ from HBM, apply mask, softmax, and dropout, write $P$ back to HBM.
- Read $P, V$ from HBM, compute $O = PV$, write $O$ back to HBM.

**Flash Attention** is **IO-aware**: it cuts HBM reads and writes using three techniques:

1. **Tiling:** split $Q, K, V$ into blocks that fit in SRAM and compute **online safe-softmax** using a running max $m$ and running sum $\ell$.
2. **Kernel fusion:** merge MatMul, masking, softmax, and dropout into one kernel so intermediates stay in SRAM.
3. **Recomputation:** skip storing the $\mathcal{O}(T^2)$ matrix in HBM and recompute tiles in SRAM during backpropagation from saved $\mathcal{O}(T)$ statistics $(m, \ell)$.

:::key Flash Attention is exact
Flash Attention is not sparse, low-rank, or approximate. It computes the **exact** attention output (up to floating-point rounding), keeps $\mathcal{O}(T^2 d)$ FLOPs, cuts memory from $\mathcal{O}(T^2)$ to $\mathcal{O}(T)$, and reduces HBM transfers from $\mathcal{O}(Td + T^2)$ to $\mathcal{O}(T^2 d^2 / M)$ (SRAM size $M$). Typical speedup is $2\times$ to $4\times$.
:::

### Online safe-softmax check

Split $x = [1, 2, 0, 3, 1]$ into $x_A = [1, 2, 0]$ and $x_B = [3, 1]$:
- Block A: $m_A = 2$, $f_A \approx [0.3679, 1.0000, 0.1353]$, $\ell_A \approx 1.5032$.
- Block B: $m_B = 3$, $f_B \approx [1.0000, 0.1353]$, $\ell_B \approx 1.1353$.
- New max $m = 3$: rescale by $\beta_A = e^{2-3} \approx 0.3679$ and $\beta_B = e^{3-3} = 1$.
- Combined $\ell = \beta_A \ell_A + \beta_B \ell_B \approx 1.6883$; $f / \ell \approx [0.0802, 0.2179, 0.0295, 0.5923, 0.0802]$, matching direct softmax.

| Method | Time | Memory | Exact? |
|---|---|---|---|
| Full | $\mathcal{O}(T^2 d)$ | $\mathcal{O}(T^2)$ | Yes |
| Strided / dilated | $\mathcal{O}(cTd)$ | $\mathcal{O}(cT)$ | No |
| Global + local | $\mathcal{O}((c+g)Td)$ | $\mathcal{O}((c+g)T)$ | No |
| BigBird | $\mathcal{O}((w+r+g)Td)$ | $\mathcal{O}((w+r+g)T)$ | No |
| Block ($\pi$) | $\mathcal{O}(T^2 d / n)$ | $\mathcal{O}(T^2 / n)$ | No |
| Linformer | $\mathcal{O}(kTd)$ | $\mathcal{O}(kT)$ | No |
| Linear / Performer | $\mathcal{O}(Td^2)$ / $\mathcal{O}(Trd)$ | $\mathcal{O}(Td+d^2)$ | No |
| Flash Attention | $\mathcal{O}(T^2 d)$ | $\mathcal{O}(T)$ | Yes |

{{pyq:6406532124853}}

## Do not lose marks here

- **Doubling full attention vs FFN:** wrong: both $4\times$; right: attention $4\times$, FFN $2\times$.
- **Doubling local attention:** wrong: $4\times$; right: $2\times$ because $\mathcal{O}(Tcd)$ is linear in $T$.
- **Exact local entries:** wrong: $Tc$; right: $Tc - k(k+1)$ for odd $c = 2k+1$ with edges cut off.
- **Block complexity:** wrong: $\mathcal{O}((T^2/B)d)$ or $\mathcal{O}((T/n)^2 d)$; right: $\mathcal{O}(TBd) = \mathcal{O}(T^2 d / n)$.
- **Active blocks:** wrong: $(T/B)^2$ or times $B^2$; right: $(T/B)(1+k)$.
- **Masking after $QK^\top$:** wrong: $\mathcal{O}(T^2/4)$; right: still $\mathcal{O}(T^2)$.
- **Reading $\pi$:** wrong: column by column (inverse $\pi^{-1}$); right: row by row.
- **Permutations and sparsity:** wrong: $n^n$ or density %; right: $n!$ permutations and zero-entry % $(1 - 1/n) \times 100\%$.
- **Hybrid budget:** wrong: $w \times r \times g$; right: $w + r + g$.
- **Linear attention and Flash:** wrong: $\mathcal{O}(Td)$, or calling Flash low-rank; right: linear attention is $\mathcal{O}(Td^2)$, and Flash is exact with tiling, fusion, and recomputation.

## Two-minute recap

- Full attention is $\mathcal{O}(T^2 d)$ time ($QK^\top$ builds $T \times T$) and $\mathcal{O}(T^2)$ memory; doubling $T$ gives $4\times$ attention, $2\times$ FFN.
- Local attention costs $\mathcal{O}(Tcd)$ (doubling $T$ gives $2\times$); exact odd-window count is $Tc - k(k+1)$.
- Diagonal block attention costs $\mathcal{O}(TBd) = \mathcal{O}(T^2 d/n)$; $1$ diagonal plus $k$ random blocks gives $(T/B)(1+k)$ blocks.
- Permutations have $n!$ orderings, read row by row into $\pi(r)$, and have $(1 - 1/n)\times 100\%$ zero sparsity.
- BigBird sums $w + r + g$ keys per token; on a grid, spot full row/col (global), disjoint blocks (block), band (strided), or dots (random).
- Linear attention reorders $Q(K^\top V)$ for $\mathcal{O}(Td^2)$ time (linear in $T$, quadratic in $d$).
- Flash Attention is exact and IO-aware, cutting memory to $\mathcal{O}(T)$ via SRAM tiling, online softmax, kernel fusion, and recomputation.

## Key terms

- **Full self-attention**: All-pairs attention costing $\mathcal{O}(T^2 d)$ time and $\mathcal{O}(T^2)$ memory.
- **Strided local attention**: Attention restricted to a window of $c$ neighbours per token ($\mathcal{O}(Tcd)$).
- **Dilated attention**: Local attention with fixed gaps between attended keys to widen reach at $\mathcal{O}(Tcd)$ cost.
- **Receptive field**: Input positions that can influence a token through one or more layers.
- **Block attention**: Attention over $n$ non-overlapping chunks of size $B = T/n$.
- **Permutation ($\pi$)**: One-to-one mapping assigning each query block $r$ to key block $\pi(r)$.
- **Sparsity**: Percentage of zero entries in an attention mask matrix.
- **Global token**: Special token that attends to and is attended to by every position.
- **Random token**: Random key added to a query's set for short long-range paths.
- **BigBird**: Sparse attention combining local, random, and global tokens ($w + r + g$ keys per query).
- **Linformer**: Low-rank method projecting $K, V$ from $T$ to $k \ll T$ for $\mathcal{O}(kTd)$ time.
- **Linear attention**: Kernel-factorized attention reordered as $Q(K^\top V)$ for $\mathcal{O}(Td^2)$ time.
- **Flash Attention**: Exact IO-aware algorithm using SRAM tiling, online softmax, kernel fusion, and recomputation.
- **HBM**: Large, slower off-chip GPU memory holding full tensors.
- **SRAM**: Tiny, fast on-chip GPU memory used for Flash Attention tiles.
- **Tiling**: Splitting large $Q, K, V$ matrices into small blocks that fit inside on-chip SRAM.
- **Online safe-softmax**: Exact block-wise softmax using a running max and running exponential sum.
