Symbols: $T$ is the number of tokens, $d$ is the model dimension, $h$ is the number of heads, $d_k$ is the size of one head, $L$ is the number of layers.

## Position encodings

| Method | Formula | Extra learned vectors |
|---|---|---|
| Sinusoidal | $PE_{(\text{pos},2i)}=\sin\dfrac{\text{pos}}{10000^{2i/d}}$<br>$PE_{(\text{pos},2i+1)}=\cos\dfrac{\text{pos}}{10000^{2i/d}}$ | $0$ |
| Learned absolute (APE) | Add $p_{\text{pos}}$ to the token embedding | $T$ |
| Relative (RPE) | One vector per offset $j-i$ | $2T-1$, or $2k+1$ with clipping at $k$ |
| RoPE | Rotate $q$ and $k$, after $W_Q$ and $W_K$ | $0$ |
| ALiBi | $\text{score}_{ij}-m\,\lvert i-j\rvert$, before softmax | $0$ |

| What | Formula |
|---|---|
| Clipped offset | $\max(-k,\min(k,\,j-i))$ |
| Token pairs at distance exactly $r>0$ | $T-r$ in one direction, $2(T-r)$ counting both |
| RoPE angle | $\theta_i=10000^{-2(i-1)/d}$ for pair $i=1,\dots,d/2$, times the position |
| RoPE rotation | $\begin{bmatrix}\cos m\theta&-\sin m\theta\\ \sin m\theta&\cos m\theta\end{bmatrix}\begin{bmatrix}x_1\\x_2\end{bmatrix}$ |
| RoPE score | Depends only on the difference between the two positions |
| Length of a sinusoidal vector | $\lVert PE\rVert^2=d/2$ for every position |

Set your calculator to radians unless the question gives degrees.

## Attention and masks

| What | Formula |
|---|---|
| Attention | $\operatorname{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_k}}\right)V$ |
| Shapes | $Q,K,V$ are $T\times d_k$. The score matrix is $T\times T$. |
| Head size | $d_k=d/h$ |
| Scores for a padded batch | $B\,h\,T^2$ per layer |
| Links with full (BERT) attention | $T^2$ per layer |
| Links with causal (GPT) attention | $\dfrac{T(T+1)}{2}$ per layer |
| Links with a prefix of length $p$ | $p^2+\dfrac{(T-p)(T+p+1)}{2}$ |
| Blocked ($-\infty$) entries in the same prefix mask | $T^2$ minus the row above. The allowed entries are the $0$s |

Some papers leave out $\sqrt{d_k}$. Use the formula the question prints.

## Sparse and fast attention

| Pattern | Entries kept in a $T\times T$ matrix |
|---|---|
| Full | $T^2$ |
| Window of $w$ tokens | About $Tw$, ignoring the edges |
| Window of $c=2k+1$ tokens in total, exact | $Tc-k(k+1)$, so $c=5$, $T=16$ gives $74$ |
| Diagonal blocks of size $b$ | $\dfrac{T}{b}\cdot b^2=Tb$ |
| $k$ equal diagonal blocks | $\dfrac{T^2}{k}$ |
| Window $w$, $r$ random, $g$ global | $w+r+g$ per token, if none overlap |

| What | Formula |
|---|---|
| Sparsity | $\dfrac{\text{zero entries}}{T^2}$ |
| Doubling $T$ | Full attention costs $4\times$, a fixed window costs $2\times$, the feed-forward part costs $2\times$ |
| Cost of a window | $O(T\,w\,d)$ |
| Linear attention | $\phi(Q)\,\big(\phi(K)^\top V\big)$, which costs $O(T\,d^2)$ |
| Flash Attention | Exact answer, less data movement between slow and fast GPU memory |

## KV cache

$$\text{bytes}=2\times L\times B\times T\times h_{\text{kv}}\times d_{\text{head}}\times \text{bytes per number}$$

| What | Value |
|---|---|
| The leading $2$ | Keys and values |
| $h_{\text{kv}}$ | $h$ for ordinary attention, $1$ for multi-query, $g$ for grouped-query with $g$ groups |
| Bytes per number | FP32 is $4$, FP16 is $2$, INT8 is $1$ |
| Units | $1\text{ MB}=1024^2\text{ bytes}$ in most of these papers. Check what the question states. |

With ordinary attention, $h_{\text{kv}}\times d_{\text{head}}=d$.

## Parameters

| Part | Count |
|---|---|
| Multi-head attention, no bias | $4d^2$ when $h\,d_k=d$ ($W_Q,W_K,W_V,W_O$) |
| Feed-forward, no bias | $2\,d\,d_{\text{ff}}$ |
| Feed-forward, with bias | $2\,d\,d_{\text{ff}}+d_{\text{ff}}+d$ |
| Batch or layer normalisation | $2d$ (scale and shift) |
| Token embedding | $\lvert V\rvert\,d$ |
| Learned positions | $T\,d$ |

Batch normalisation averages each feature over the samples. Layer normalisation averages each sample over its features.

## Decoding

| What | How |
|---|---|
| Temperature | $p_i=\dfrac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}$. Large $\tau$ is flatter, small $\tau$ is sharper. |
| Greedy | Take the largest probability each time |
| Beam search | Keep the $B$ partial texts with the largest $\sum\log p$ |
| Top-$k$ | Keep the $k$ largest, then rescale to sum to $1$ |
| Top-$p$ | Keep the smallest set, largest first, whose sum reaches $p$, then rescale |
| Same text every run | Greedy, beam search, and top-$k$ with $k=1$ |

## Tokenizers

| Method | Rule |
|---|---|
| BPE | Merge the most frequent neighbouring pair |
| WordPiece | Merge the largest $\dfrac{\text{count}(ab)}{\text{count}(a)\,\text{count}(b)}$ |
| Unigram | Choose the split with the largest $\sum\log p(\text{token})$ |

## Models and objectives

| Model | Shape | Trained to |
|---|---|---|
| BERT | Encoder | Fill in masked tokens, and judge if sentence B follows A |
| GPT | Decoder | Predict the next token |
| BART | Encoder and decoder | Rebuild clean text from corrupted text |
| T5 | Encoder and decoder | Output only the missing spans, each after its marker |

| What | Formula |
|---|---|
| Tokens seen in training | $\text{steps}\times\text{batch}\times T$ |
| Passes over the data | $\dfrac{\text{tokens seen}}{\text{tokens in the dataset}}$ |
