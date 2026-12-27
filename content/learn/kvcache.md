A KV cache saves the key and value vectors of every past token in GPU memory during autoregressive generation, so the model does not recompute them at each new step. It changes inference speed and memory, never model training or accuracy. On the end-term exam, you calculate cache sizes in bytes and megabytes, compare Multi-Head, Grouped-Query, and Multi-Query attention, and identify the serving bottleneck that PagedAttention removes.

:::pre You need
- Vectors, dot products, matrix shapes, powers of two, softmax, big-O growth, and bits and bytes: see [the maths page](learn-foundations.html).
- Queries ($Q$), keys ($K$), values ($V$), and the causal mask: see [the attention page](learn-attention.html).
- How FlashAttention differs from KV caching: see [the fast attention page](learn-fastattn.html).
- A **Transformer layer** stacks attention and a feed-forward network; a model has $L$ layers.
- **FP32** takes 4 bytes per value, **FP16/BF16** takes 2 bytes, and **INT8** takes 1 byte.
:::

## What gets asked

Counts cover the 7 end-term papers from May 2025 to May 2026.

| Pattern | Papers (of 7) | Total marks | Marks per part | What you do |
| :--- | :---: | :---: | :---: | :--- |
| KV cache size | 4 | 11 | 2 to 4 | Compute KV cache memory per token (bytes) or total (MB). |
| KV cache tradeoff | 3 | 7 | 1 to 3 | Identify what caching saves, costs, and how it fails if unbounded. |
| MQA GQA heads | 1 | 6 | 3 | State GQA key/value head count and how MQA shares heads. |
| Paged attention | 1 | 2 | 2 | Identify the fragmentation problem PagedAttention removes. |

One January 2024 question (2 marks) also tested that MQA, GQA, and PagedAttention keep full attention with $O(T)$ per-step cost. That fact appears below.

## What decoding recomputes and what gets cached

Imagine reading a book one word at a time and rewriting your notes for page 1 every time you turn a page. Naive decoding does that waste. To generate token 4, a decoder attends to tokens 1 to 4. Without a cache, it runs all 4 tokens through every layer and recomputes $K_1, V_1, K_2, V_2, K_3, V_3$ even though those vectors already existed at step 3.

### Causal attention and why past keys stay fixed

Decoder attention applies a **causal mask**: token $i$ attends only to positions $1, \dots, i$, never to future tokens $j > i$. Adding token $x_4$ leaves the hidden states at positions 1, 2, and 3 untouched. Multiplying those unchanged hidden states by $W_K$ and $W_V$ gives the exact same $k_1, k_2, k_3$ and $v_1, v_2, v_3$.

**Worked check** (step 4, one head, $d_h = 2$). Steps 1 to 3 already saved $K_{1:3} = [[1, 0], [0, 1], [1, 1]]$ and $V_{1:3} = [[1, 2], [3, 1], [0, 4]]$. When token $x_4$ arrives, the model computes only $q_4 = [1, 1]$, $k_4 = [2, 0]$, and $v_4 = [2, 2]$, appends $k_4$ and $v_4$ to the cache, and runs attention for $q_4$ alone:

1. Dot products $q_4 \cdot k_j$: $[1, 1, 2, 2]$.
2. Divide by $\sqrt{2} \approx 1.4142$: $[0.7071, 0.7071, 1.4142, 1.4142]$.
3. Softmax weights: $[0.1651, 0.1651, 0.3349, 0.3349]$.
4. Weighted sum of $V_{1:4}$:

$$0.1651[1, 2] + 0.1651[3, 1] + 0.3349[0, 4] + 0.3349[2, 2] \approx [1.330, 2.505]$$

Positions 1 to 3 are never projected again, and $q_1, q_2, q_3$ are never recomputed.

<figure><svg viewBox="0 0 700 270" role="img" aria-label="Comparison of naive decoding recomputing all past keys and values versus KV-cached decoding computing only the newest token">
<text x="20" y="28" fill="#f2c57c" font-family="sans-serif" font-size="15" font-weight="bold">Without KV cache (step 4): recompute all past K and V</text>
<rect x="20" y="42" width="110" height="44" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="75" y="69" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">K1, V1</text>
<rect x="142" y="42" width="110" height="44" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="197" y="69" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">K2, V2</text>
<rect x="264" y="42" width="110" height="44" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="319" y="69" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">K3, V3</text>
<rect x="386" y="42" width="110" height="44" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="441" y="69" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">K4, V4</text>
<text x="197" y="108" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">recomputed again (wasted)</text>
<line x1="20" y1="90" x2="374" y2="90" stroke="#f2c57c" stroke-width="1.2" stroke-dasharray="4,3"/>
<line x1="496" y1="64" x2="528" y2="64" stroke="#8b99a9" stroke-width="1.5"/>
<polygon points="528,59 538,64 528,69" fill="#8b99a9"/>
<rect x="540" y="39" width="140" height="50" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="610" y="61" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">q4 attends to</text>
<text x="610" y="80" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">all 4 K, V rows</text>
<line x1="20" y1="128" x2="680" y2="128" stroke="#425164" stroke-width="1"/>
<text x="20" y="158" fill="#86c5ff" font-family="sans-serif" font-size="15" font-weight="bold">With KV cache (step 4): read past K and V, compute only token 4</text>
<rect x="20" y="172" width="354" height="50" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5" stroke-dasharray="5,4"/>
<rect x="28" y="180" width="104" height="34" rx="4" fill="#1a2430" stroke="#8b99a9" stroke-width="1"/>
<text x="80" y="202" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">K1, V1</text>
<rect x="145" y="180" width="104" height="34" rx="4" fill="#1a2430" stroke="#8b99a9" stroke-width="1"/>
<text x="197" y="202" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">K2, V2</text>
<rect x="262" y="180" width="104" height="34" rx="4" fill="#1a2430" stroke="#8b99a9" stroke-width="1"/>
<text x="314" y="202" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">K3, V3</text>
<text x="197" y="246" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">read from KV cache (no recompute)</text>
<rect x="386" y="172" width="110" height="50" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="2"/>
<text x="441" y="202" text-anchor="middle" fill="#86c5ff" font-family="sans-serif" font-size="15" font-weight="bold">K4, V4</text>
<text x="441" y="246" text-anchor="middle" fill="#86c5ff" font-family="sans-serif" font-size="15">new + append</text>
<line x1="496" y1="197" x2="528" y2="197" stroke="#8b99a9" stroke-width="1.5"/>
<polygon points="528,192 538,197 528,202" fill="#8b99a9"/>
<rect x="540" y="172" width="140" height="50" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="610" y="194" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">q4 attends to</text>
<text x="610" y="213" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">all 4 K, V rows</text>
</svg><figcaption>At step 4, naive decoding recomputes past key and value pairs (amber). With a KV cache, past rows are read from memory and only $K_4$, $V_4$, and $q_4$ are computed.</figcaption></figure>

Across generating $T = 1{,}024$ tokens (one layer, one head):

- **Without cache:** $1 + 2 + \dots + 1{,}024 = \frac{1{,}024 \times 1{,}025}{2} = 524{,}800$ token projections.
- **With cache:** $1{,}024$ token projections, which is **512.5 times fewer**.

At step $T$ (fixed head size $d_h$), recomputing all $T$ queries against $T$ keys costs $O(T^2 d_h)$. With a KV cache, one query $q_T$ attends to $T$ cached keys and values, costing $O(T d_h)$, which is **linear in** $T$.

- **Queries are never cached:** past queries $q_1, \dots, q_{t-1}$ are never needed again.
- **Training does not use a KV cache:** the full target sequence is already known, so training runs one parallel forward pass using **teacher forcing**.

{{pyq:6406532136811}}

## The compute-memory trade-off

KV caching trades extra memory for faster generation:

- **Lower latency:** each new token computes $K$ and $V$ once instead of re-projecting all past tokens.
- **Higher memory:** past $K$ and $V$ tensors stay in GPU VRAM for every layer and active request.
- **Same accuracy:** outputs match uncached attention mathematically; caching is exact, not approximate.

Cache memory scales **linearly** with sequence length $S$ (also written $n$ or $T$) and batch size $B$. Because VRAM is finite, allowing the cache to grow without limit causes **GPU memory exhaustion** (out-of-memory, or OOM). It does **not** make per-step latency quadratic; per-step attention remains $O(T)$.

{{pyq:6406531863532}}

## The KV cache memory formula and units

Exam questions ask for memory **per token** (bytes) or **total** cache size across a batch and sequence (MB). Both count stored scalars and multiply by bytes per scalar.

### Bits, bytes, and binary megabytes

One byte equals 8 bits. Standard LLM precisions take:

| Precision | Bits per value | Bytes ($b$) |
| :--- | :---: | :---: |
| FP32 | 32 | 4 |
| FP16 / BF16 | 16 | 2 |
| INT8 / FP8 | 8 | 1 |

GPU memory questions use the **binary** convention: $1\text{ KB} = 1{,}024\text{ bytes}$, $1\text{ MB} = 1{,}024^2 = 1{,}048{,}576\text{ bytes}$, and $1\text{ GB} = 1{,}024^3 = 1{,}073{,}741{,}824\text{ bytes}$.

**Unit check:** $20{,}971{,}520\text{ bytes} \div 1{,}048{,}576 = 20\text{ MB}$. Dividing by $1{,}000{,}000$ gives $20.97\text{ MB}$ and loses the mark.

### The general formula

Each layer stores $n_K$ key vectors and $n_V$ value vectors per token, each of length $d_h$. Across $L$ layers, batch size $B$, sequence length $S$, and $b$ bytes per value:

$$\text{Total bytes} = B \times S \times L \times (n_K + n_V) \times d_h \times b$$

When $n_K = n_V = n_{\text{kv}}$ (almost every model), $(n_K + n_V) = 2 n_{\text{kv}}$:

$$\text{Bytes per token (}B=1\text{)} = 2 \times L \times n_{\text{kv}} \times d_h \times b$$

$$\text{Total bytes} = 2 \times B \times S \times L \times n_{\text{kv}} \times d_h \times b$$

For standard **Multi-Head Attention (MHA)**, $n_{\text{kv}} = H$ and $H \times d_h = d_{\text{model}}$, giving:

$$\text{Total bytes (MHA)} = 2 \times B \times S \times L \times d_{\text{model}} \times b$$

Papers rename symbols slightly: layers $L$ ($n_{\text{layers}}$), query heads $H$ ($n_h, n_Q$), KV heads $n_K, n_V$ ($n_{\text{kv}}, G$), head size $d_h$ ($d_{\text{head}}, d_k$), sequence length $S$ ($n, T$), and precision bytes $b$ ($p$).

### Worked example 1: full size in FP32 (MHA)

Configuration: FP32 ($b = 4$), $L = 18$, $H = 16$ ($n_K = n_V = 16$), $d_h = 64$ ($d_{\text{model}} = 1{,}024$), $B = 2$, $S = 2{,}048$.

1. Values per token per layer: $2 \times 16 \times 64 = 2{,}048$.
2. Values per token across 18 layers: $18 \times 2{,}048 = 36{,}864$.
3. Bytes per token (FP32): $36{,}864 \times 4 = 147{,}456\text{ bytes}$ ($144\text{ KB}$).
4. Total bytes: $147{,}456 \times 2 \times 2{,}048 = 603{,}979{,}776\text{ bytes}$.
5. Convert to MB: $603{,}979{,}776 / 1{,}048{,}576 = 576\text{ MB}$ ($0.5625\text{ GB}$).

Dropping the $K + V$ factor of 2 gives $288\text{ MB}$. Dropping $b = 4$ gives $144\text{ MB}$.

### Worked example 2: full size in FP16 (GQA)

Configuration: FP16 ($b = 2$), $L = 28$, $n_Q = 28$, $n_K = 4$, $n_V = 4$, $d_h = 128$, $B = 2$, $S = 4{,}096$.

1. Exclude $n_Q = 28$; only $K$ and $V$ heads are cached.
2. Values per token per layer: $(4 + 4) \times 128 = 1{,}024$.
3. Values per token across 28 layers: $28 \times 1{,}024 = 28{,}672$.
4. Bytes per token (FP16): $28{,}672 \times 2 = 57{,}344\text{ bytes}$ ($56\text{ KB}$).
5. Total bytes: $57{,}344 \times 2 \times 4{,}096 = 469{,}762{,}048\text{ bytes}$.
6. Convert to MB: $469{,}762{,}048 / 1{,}048{,}576 = 448\text{ MB}$ ($0.4375\text{ GB}$).

Using $n_Q = 28$ instead of $n_K = n_V = 4$ gives $3{,}136\text{ MB}$, which is $7\times$ too high.

:::key Shortcut for powers of two
Cancel $1{,}048{,}576 = 2^{20}$ before multiplying. In Example 2: $S \times d_h \times B = 2^{12} \times 2^7 \times 2^1 = 2^{20} = 1\text{ MB}$, leaving $L \times (n_K + n_V) \times b = 28 \times 8 \times 2 = 448\text{ MB}$.
:::

Practice both forms: per-token bytes and full-sequence megabytes.

{{pyq:6406531863544}}

{{pyq:6406532136809}}

## Multi-Query and Grouped-Query Attention

During decoding, reading cached $K$ and $V$ vectors from GPU memory is the main bottleneck. Sharing $K$ and $V$ heads across query heads shrinks both cache size and memory reads.

- **Multi-Head Attention (MHA):** $H$ query heads, $H$ key heads, and $H$ value heads.
- **Multi-Query Attention (MQA):** $H$ query heads, **1** key head, and **1** value head. Every query head keeps its own projection and attention output, but all share one $K$ and $V$ pair. Cache shrinks by $H\times$.
- **Grouped-Query Attention (GQA):** splits $H$ query heads into $G$ equal groups ($1 < G < H$). Each group of $H/G$ query heads shares 1 key/value head, so $G$ **key/value heads** are trained and cached. Cache shrinks by $(H/G)\times$.

MHA ($G = H$) and MQA ($G = 1$) are the two endpoints of GQA. MQA can lose quality unless uptrained; GQA preserves nearly MHA quality while keeping the cache small.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="Comparison of Multi-Head Attention, Grouped-Query Attention, and Multi-Query Attention for four query heads">
<text x="115" y="28" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="16" font-weight="bold">MHA (G = 4)</text>
<text x="350" y="28" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="16" font-weight="bold">GQA (G = 2)</text>
<text x="585" y="28" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="16" font-weight="bold">MQA (G = 1)</text>
<rect x="20" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="40" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q1</text>
<rect x="70" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="90" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q2</text>
<rect x="120" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="140" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q3</text>
<rect x="170" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="190" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q4</text>
<line x1="40" y1="86" x2="40" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="90" y1="86" x2="90" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="140" y1="86" x2="140" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="190" y1="86" x2="190" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<rect x="20" y="146" width="40" height="36" rx="5" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="40" y="169" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">KV1</text>
<rect x="70" y="146" width="40" height="36" rx="5" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="90" y="169" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">KV2</text>
<rect x="120" y="146" width="40" height="36" rx="5" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="140" y="169" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">KV3</text>
<rect x="170" y="146" width="40" height="36" rx="5" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="190" y="169" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">KV4</text>
<text x="115" y="210" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">4 KV heads cached</text>
<text x="115" y="232" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">1x baseline size</text>
<line x1="232" y1="20" x2="232" y2="235" stroke="#425164" stroke-width="1"/>
<rect x="255" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="275" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q1</text>
<rect x="305" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="325" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q2</text>
<rect x="355" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="375" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q3</text>
<rect x="405" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="425" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q4</text>
<line x1="275" y1="86" x2="294" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="325" y1="86" x2="306" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="375" y1="86" x2="394" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="425" y1="86" x2="406" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<rect x="268" y="146" width="64" height="36" rx="5" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="300" y="169" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">KV1</text>
<rect x="368" y="146" width="64" height="36" rx="5" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="400" y="169" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">KV2</text>
<text x="350" y="210" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">2 KV heads cached</text>
<text x="350" y="232" text-anchor="middle" fill="#86c5ff" font-family="sans-serif" font-size="15">2x smaller cache</text>
<line x1="467" y1="20" x2="467" y2="235" stroke="#425164" stroke-width="1"/>
<rect x="490" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="510" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q1</text>
<rect x="540" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="560" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q2</text>
<rect x="590" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="610" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q3</text>
<rect x="640" y="50" width="40" height="36" rx="5" fill="#1e2732" stroke="#86c5ff" stroke-width="1.5"/>
<text x="660" y="73" text-anchor="middle" fill="#e9eef4" font-family="sans-serif" font-size="15">Q4</text>
<line x1="510" y1="86" x2="562" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="560" y1="86" x2="577" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="610" y1="86" x2="593" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<line x1="660" y1="86" x2="608" y2="146" stroke="#8b99a9" stroke-width="1.5"/>
<rect x="540" y="146" width="90" height="36" rx="5" fill="#1e2732" stroke="#f2c57c" stroke-width="1.5"/>
<text x="585" y="169" text-anchor="middle" fill="#f2c57c" font-family="sans-serif" font-size="15">KV1</text>
<text x="585" y="210" text-anchor="middle" fill="#b4c0cd" font-family="sans-serif" font-size="15">1 KV head cached</text>
<text x="585" y="232" text-anchor="middle" fill="#86c5ff" font-family="sans-serif" font-size="15">4x smaller cache</text>
</svg><figcaption>For 4 query heads, MHA keeps 4 KV heads, GQA ($G=2$) keeps 2 KV heads ($2\times$ smaller), and MQA keeps 1 shared KV head ($4\times$ smaller). All keep all 4 query heads.</figcaption></figure>

### Worked comparison: MHA vs GQA vs MQA

Fix $L = 40$, $H = 32$ query heads, $d_h = 128$, FP16 ($b = 2$), $B = 2$, $S = 4{,}096$. Since $B \times S \times d_h = 2^{20} = 1\text{ MB}$, total MB equals $2 \times L \times G \times b = 160 G\text{ MB}$.

| Variant | KV heads ($G$) | Q per KV | Bytes/token ($B=1$) | Total MB | Total GB | vs MHA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MHA | 32 | 1 | 655,360 B (640 KB) | 5,120 | 5.00 | $1\times$ |
| GQA-8 | 8 | 4 | 163,840 B (160 KB) | 1,280 | 1.25 | $4\times$ smaller |
| GQA-4 | 4 | 8 | 81,920 B (80 KB) | 640 | 0.625 | $8\times$ smaller |
| MQA | 1 | 32 | 20,480 B (20 KB) | 160 | 0.15625 | $32\times$ smaller |

Moving from MHA to GQA-8 saves $3{,}840\text{ MB}$ ($3.75\text{ GB}$). Both MQA and GQA still run **full attention** over every past token, so decoding step $T$ stays $O(T)$.

{{widget:kvcache}}

{{pyq:6406532124850}}

{{pyq:6406532124852}}

## PagedAttention and memory fragmentation

Serving many requests adds a second memory problem: final reply lengths are unknown at arrival. Naive servers pre-allocate one **contiguous** GPU memory block per request sized for the maximum context length, causing two kinds of waste:

- **Internal fragmentation:** unused tail slots inside a request's reserved block.
- **External fragmentation:** unusable gaps between contiguous blocks of different requests.

**PagedAttention** (used in vLLM) applies operating-system virtual memory paging to the KV cache:

1. Split each request's cache into fixed-size **pages** (e.g., 16 tokens per page).
2. Store pages in **non-contiguous** physical GPU memory.
3. Map logical blocks to physical pages with a **block table**.
4. Allocate pages on demand and share pages across requests with identical prompts.

**Worked fragmentation check.** With max context 2,048 tokens, page size 16, and a reply ending at 35 tokens:

- **Naive contiguous block:** reserves 2,048 slots and wastes $2{,}048 - 35 = 2{,}013$ slots ($98.29\%$).
- **PagedAttention:** allocates $\lceil 35 / 16 \rceil = 3$ pages ($48$ slots). Only $13$ slots sit unused ($27.08\%$ of those 3 pages, $0.63\%$ of 2,048), leaving $2{,}000$ slots free for other requests.

PagedAttention still runs exact **full attention** in $O(T)$ time per decoding step; it changes memory layout, not the attention math.

:::trap PagedAttention vs FlashAttention
FlashAttention tiles $Q, K, V$ between HBM and SRAM to speed up attention computation and cut intermediate memory from $O(T^2)$ to $O(T)$. PagedAttention stores the KV cache in non-contiguous pages to remove memory fragmentation during serving.
:::

{{pyq:6406532136808}}

## Do not lose marks here

- **Dropping the factor of 2 for** $K$ **and** $V$: right is $2 \times L \times H \times d_h \times b$ (MHA per token); dropping 2 halves the answer.
- **Dropping precision bytes** $b$: FP16 has two separate factors of 2 (one for $K + V$, one for 2 bytes). FP32 multiplies by $4$.
- **Plugging query heads** $n_Q$ **into GQA size:** use $n_K + n_V$, never $n_Q$. In Example 2, $n_Q = 28$ gives $3{,}136\text{ MB}$ instead of $448\text{ MB}$.
- **Dividing by** $10^6$ **instead of** $1{,}048{,}576$: exams use binary MB ($1024^2 = 1{,}048{,}576\text{ bytes}$).
- **Saying KV caching runs in training:** wrong. Training uses parallel teacher forcing with no cache.
- **Saying KV caching lowers accuracy:** wrong. It produces the exact same mathematical outputs.
- **Saying MQA has 1 query head:** wrong. MQA keeps $H$ query heads and collapses only $K$ and $V$ to $1$ head.
- **Multiplying** $H \times G$ **for GQA:** wrong. GQA trains $G$ KV heads ($1 < G < H$).
- **Confusing PagedAttention with FlashAttention:** PagedAttention removes KV-cache fragmentation; FlashAttention optimizes HBM-to-SRAM tiling.
- **Claiming unbounded caches cause quadratic per-step latency:** wrong. They cause GPU memory exhaustion (OOM); per-step attention stays $O(T)$.

## Two-minute recap

- Causal masking freezes past hidden states, so past $K$ and $V$ vectors stay constant as new tokens arrive.
- KV caching stores past $K$ and $V$ (never $Q$) during inference only, not training.
- It trades extra GPU memory for lower per-token latency, keeps exact accuracy, and crashes with OOM if unbounded.
- Per-token bytes: $2 \times L \times n_{\text{kv}} \times d_h \times b$. Total bytes: multiply by $B \times S$. Divide by $1{,}048{,}576$ for MB.
- In MHA, $n_{\text{kv}} = H$ ($H \times d_h = d_{\text{model}}$). In GQA, $n_{\text{kv}} = G$. In MQA, $n_{\text{kv}} = 1$.
- Cache shrinks by $H / G$ when sharing KV heads across $G$ groups. Never plug $n_Q$ into GQA cache size.
- MQA, GQA, and PagedAttention all compute full attention in $O(T)$ per decoding step.
- PagedAttention splits the KV cache into fixed-size non-contiguous pages via a block table, eliminating fragmentation.

## Key terms

- **KV cache**: GPU memory buffer saving past key and value vectors so decoding avoids recomputing them.
- **Autoregressive decoding**: Generating output one token at a time, feeding each predicted token back as input.
- **Causal mask**: Mask blocking position $i$ from attending to future positions $j > i$.
- **Teacher forcing**: Parallel training over the full target sequence without a KV cache.
- **Multi-Head Attention (MHA)**: Standard attention with one key head and value head per query head.
- **Multi-Query Attention (MQA)**: Variant where all $H$ query heads share one key head and one value head.
- **Grouped-Query Attention (GQA)**: Variant splitting $H$ query heads into $G$ groups sharing $G$ key/value heads.
- **Head dimension ($d_h$)**: Width of each query, key, or value vector inside one head.
- **FP16**: 16-bit floating-point format using 2 bytes per number.
- **FP32**: 32-bit floating-point format using 4 bytes per number.
- **Binary megabyte (MB)**: Memory unit equal to $1{,}024^2 = 1{,}048{,}576$ bytes.
- **GPU memory exhaustion (OOM)**: Crash when an unbounded KV cache exceeds available VRAM.
- **Internal fragmentation**: Unused tail slots inside a pre-allocated block larger than the sequence needs.
- **External fragmentation**: Unusable gaps between contiguous memory blocks of different requests.
- **PagedAttention**: Serving method storing KV cache in fixed-size non-contiguous pages mapped by a block table.
- **Block table**: Table mapping a request's logical token blocks to physical GPU memory pages.
