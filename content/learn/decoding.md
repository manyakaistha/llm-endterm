Decoding turns a language model's next-token probabilities into text, one token at a time. It decides whether you pick the highest score, track several partial sentences, or sample randomly from a filtered pool. Exams test hand calculations for temperature softmax, top-$k$, and top-$p$ sampling, plus spotting deterministic settings.

:::pre You need
- **Powers and** $e^x$: evaluating $e^z$ for positive, zero, and negative numbers; $e^x > 0$ grows fast.
- **Probabilities**: non-negative values summing to $1$; dividing each kept value by their sum rescales them to $1$.
- **Softmax, logs, big-O**: see [the maths page](learn-foundations.html) for vectors, matrix multiplication, powers, logs, softmax, sine and cosine in radians, big-O growth, and bits and bytes.
- **Autoregressive generation**: predicting one token at step $t$, appending it to the prompt, and feeding that prefix into step $t+1$.
:::

## What gets asked

Counts below cover the **7 end-term papers from May 2025 to May 2026**.

| Pattern | Frequency | Marks | Task |
| --- | --- | --- | --- |
| Top-$p$ (nucleus) sampling | 5 of 7 papers | 13 total (2 to 3 each) | Softmax if given logits, sort, add until sum $\ge p$, count, renormalize |
| Same text every run | 3 of 7 papers | 9 total (3 each) | Tell deterministic search from stochastic sampling across $T$, $k$, $p$, beam width |
| Temperature softmax | 2 of 7 papers | 6 total (3 each) | Divide logits by $T$, exponentiate, normalize |
| Strategy choice | 2 of 7 papers | 4 total (2 each) | Match constraints to greedy, beam, exhaustive, top-$k$, or top-$p$ |
| Top-$k$ filtering | 2 of 7 papers | 4 total (2 each) | Scale by $T$, keep top $k$, renormalize |

January 2024 end terms also asked a 4-mark greedy table-reading question (not repeated since), and quizzes covered beam counts and exhaustive runs.

## From logits to probabilities and temperature scaling

Think of temperature like a contrast dial on a screen. A low dial makes the brightest token stand out and pushes the rest toward black. A high dial washes out the gap between tokens so weaker choices become visible again.

### Logits and softmax

At step $t$, the decoder's linear output layer emits one raw score $z_i$ per token $i \in \{1, \dots, V\}$. These **logits** can be negative, zero, or above $1$, and do not sum to $1$. **Softmax** turns them into probabilities:

$$P(i) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$$

Here $V$ is vocabulary size and $e \approx 2.7183$. Exponentiating makes every numerator positive; dividing by $Z = \sum_{j=1}^V e^{z_j}$ forces the probabilities to sum to $1$.

For `rain: 3.0`, `wind: 2.0`, `snow: 1.0`, `fog: 0.0`:

1. Exponentiate: $e^{3.0} \approx 20.0855$, $e^{2.0} \approx 7.3891$, $e^{1.0} \approx 2.7183$, $e^{0.0} = 1.0000$.
2. Sum: $Z = 31.1929$.
3. Divide: `rain` $0.6439$, `wind` $0.2369$, `snow` $0.0871$, `fog` $0.0321$ (sum $1.0000$).

### Scaling by temperature $T$

**Temperature scaling** divides each logit by a positive constant $T > 0$ before softmax:

$$P(i \mid T) = \frac{e^{z_i / T}}{\sum_{j=1}^{V} e^{z_j / T}}$$

- $T = 1$: standard softmax, unchanged.
- $T > 1$ **(high)**: shrinks logit gaps and flattens the distribution. As $T \to \infty$, $P(i \mid T) \to 1/V$ (uniform).
- $0 < T < 1$ **(low)**: widens logit gaps and sharpens the distribution. As $T \to 0^+$, $P(i \mid T)$ approaches a one-hot peak on the largest logit (greedy).

:::key Key fact
Dividing by $T > 0$ preserves token rank order. It reshapes probabilities, never which token is largest.
:::

On `[3.0, 2.0, 1.0, 0.0]`:

- $T = 2.0$: scaled `[1.5, 1.0, 0.5, 0.0]`, exponentials `[4.4817, 2.7183, 1.6487, 1.0000]`, sum `9.8487`. $P(\text{rain}) = 4.4817 / 9.8487 \approx 0.4551$.
- $T = 0.5$: scaled `[6.0, 4.0, 2.0, 0.0]`, exponentials `[403.4288, 54.5982, 7.3891, 1.0000]`, sum `466.4160`. $P(\text{rain}) = 403.4288 / 466.4160 \approx 0.8650$.
- $T = 0.1$: scaled `[30, 20, 10, 0]`, giving $P(\text{rain}) \approx 0.999955$.

Always divide by the printed value of $T$, before softmax, even if the stem labels it loosely.

{{pyq:6406532124840}}

## Top-$k$ sampling: keeping a fixed count

Imagine choosing lunch from a menu board by crossing out everything except the $k$ most popular dishes, then rolling a weighted die over those $k$ dishes. That is **top-$k$ sampling**.

At a given step, sort the vocabulary by probability (or logit) from highest to lowest and keep the top $k$ tokens as the candidate pool $V_k$. Set all other token probabilities to $0$. Because the remaining $k$ probabilities no longer sum to $1$, **renormalize** them by dividing each kept probability by their sum:

$$P'(w) = \begin{cases} \dfrac{P(w)}{\sum_{u \in V_k} P(u)} & \text{if } w \in V_k \\[6pt] 0 & \text{otherwise} \end{cases}$$

Here $V_k$ is the set of the $k$ highest-scoring tokens, $P(w)$ is the original probability of token $w$, and $P'(w)$ is the rescaled sampling probability.

**Worked example A** (temperature plus top-$k$). Given logits `red: 2.4, blue: 2.0, green: 1.5, yellow: 0.8, black: -0.3`, apply $T = 0.5$ and top-$k$ with $k = 3$:

1. Divide by $T = 0.5$: `red: 4.8, blue: 4.0, green: 3.0, yellow: 1.6, black: -0.6`.
2. Rank descending: `red > blue > green > yellow > black` (the order did not change because $T > 0$).
3. Keep the top $k = 3$: `{red, blue, green}` remain eligible, while `yellow` and `black` drop to probability $0$.

Notice that $T = 0.5$ sharpens the softmax weights inside the pool (`red` gets $0.6024$, `blue` gets $0.2707$, `green` gets $0.0996$ before renormalization), but all $3$ tokens stay eligible to be sampled.

**Worked example B (renormalizing kept probabilities).** Given probabilities `oak: 0.36, pine: 0.28, elm: 0.16, birch: 0.12, ash: 0.08`, apply top-$k$ with $k = 2$:

1. Keep the top $2$ tokens: `oak` ($0.36$) and `pine` ($0.28$).
2. Sum only the kept pool: $S = 0.36 + 0.28 = 0.64$.
3. Divide each kept probability by $S$: $P'(\text{oak}) = 0.36 / 0.64 = 0.5625$ and $P'(\text{pine}) = 0.28 / 0.64 = 0.4375$. Check: $0.5625 + 0.4375 = 1.0000$.

Raising $k$ increases diversity by allowing more lower-probability words into the pool, which can hurt coherence if $k$ becomes too large. No value of $k$ can guarantee grammatical correctness.

{{pyq:6406531863526}}

## Top-$p$ (nucleus) sampling: keeping a probability mass

A fixed count $k$ fits poorly when the model's confidence changes from word to word. After `"The capital of France is"`, one token holds almost all the mass, so $k = 5$ lets four bad tokens in. After `"I saw a"`, many nouns share the mass, so $k = 5$ cuts off good choices.

**Top-$p$ (nucleus) sampling** fixes this by capping cumulative probability instead of token count. Sort tokens in descending probability order $w_{(1)}, w_{(2)}, \dots, w_{(V)}$, and take the smallest prefix $V^{(p)}$ whose total probability is at least the threshold $p \in (0, 1]$:

$$V^{(p)} = \{w_{(1)}, \dots, w_{(m)}\} \quad \text{where } m \text{ is the smallest integer with } \sum_{i=1}^{m} P(w_{(i)}) \ge p$$

Then discard tokens outside $V^{(p)}$ and renormalize by the **actual sum of the kept tokens**, $S = \sum_{i=1}^{m} P(w_{(i)})$:

$$P'(w) = \frac{P(w)}{S} \quad \text{for } w \in V^{(p)}$$

Notice the two most frequent exam traps in one formula: you must include the token that first pushes the running sum to or past $p$, and you must divide by $S$, never by $p$.

**Example from raw logits.** Given `north: 2.2`, `south: 1.6`, `east: 0.9`, `west: 0.4`, `up: -0.5` and $p = 0.78$:

1. Exponentiate: `9.0250`, `4.9530`, `2.4596`, `1.4918`, `0.6065`. Sum: $Z = 18.5360$.
2. Softmax and running sum (already sorted descending):
   - `north`: $0.4869$ (sum $0.4869 < 0.78$)
   - `south`: $0.2672$ (sum $0.7541 < 0.78$)
   - `east`: $0.1327$ (sum $0.8868 \ge 0.78$, stop)
   - `west`: $0.0805$, `up`: $0.0327$ (dropped)
3. Pool size: $3$ **tokens**. Stopping at $2$ is wrong because $0.7541 < 0.78$.
4. Kept sum: $S = 0.4869 + 0.2672 + 0.1327 = 0.8868$.
5. Renormalize `north`:

$$P'(\text{north}) = \frac{0.4869}{0.8868} \approx 0.549$$

The others become `south` $0.301$ and `east` $0.150$ (sum $1.000$). Dividing by $p = 0.78$ wrongly gives $0.624$ and a total of $1.137$.

Higher $T$ flattens probabilities and expands the nucleus. On these logits with $p = 0.78$, $T = 0.5$ gives $2$ tokens (sum $0.9246$), while $T = 2.0$ gives $4$ tokens (sum $0.9115$).

<figure><svg viewBox="0 0 700 310" role="img" aria-label="Comparison of Top-k with k equals 3 and Top-p with p equals 0.82 on a peaked distribution and a flat distribution">
<rect x="0" y="0" width="700" height="310" rx="8" fill="#131922"/>
<rect x="16" y="16" width="324" height="248" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="178" y="42" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Confident distribution</text>
<line x1="42" y1="205" x2="316" y2="205" stroke="#8b99a9" stroke-width="1.5"/>
<rect x="52" y="76" width="38" height="129" rx="3" fill="#86c5ff"/>
<text x="71" y="69" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">0.76</text>
<text x="71" y="226" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">t1</text>
<rect x="104" y="181" width="38" height="24" rx="3" fill="#86c5ff"/>
<text x="123" y="174" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">0.14</text>
<text x="123" y="226" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">t2</text>
<rect x="156" y="195" width="38" height="10" rx="2" fill="#425164"/>
<text x="175" y="187" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">0.06</text>
<text x="175" y="226" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">t3</text>
<rect x="208" y="200" width="38" height="5" rx="1" fill="#425164"/>
<text x="227" y="193" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">0.03</text>
<text x="227" y="226" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">t4</text>
<rect x="260" y="202" width="38" height="3" rx="1" fill="#425164"/>
<text x="279" y="195" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">0.01</text>
<text x="279" y="226" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">t5</text>
<line x1="201" y1="60" x2="201" y2="210" stroke="#f2c57c" stroke-width="2" stroke-dasharray="5 4"/>
<text x="207" y="75" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15">k=3</text>
<text x="178" y="251" text-anchor="middle" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15">Top-p keeps 2 (sum 0.90)</text>
<rect x="360" y="16" width="324" height="248" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="522" y="42" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="16" font-weight="600">Uncertain distribution</text>
<line x1="386" y1="205" x2="660" y2="205" stroke="#8b99a9" stroke-width="1.5"/>
<rect x="396" y="129" width="38" height="76" rx="3" fill="#86c5ff"/>
<text x="415" y="121" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">0.27</text>
<text x="415" y="226" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">t1</text>
<rect x="448" y="138" width="38" height="67" rx="3" fill="#86c5ff"/>
<text x="467" y="130" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">0.24</text>
<text x="467" y="226" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">t2</text>
<rect x="500" y="146" width="38" height="59" rx="3" fill="#86c5ff"/>
<text x="519" y="138" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">0.21</text>
<text x="519" y="226" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">t3</text>
<rect x="552" y="160" width="38" height="45" rx="3" fill="#86c5ff"/>
<text x="571" y="152" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">0.16</text>
<text x="571" y="226" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">t4</text>
<rect x="604" y="171" width="38" height="34" rx="3" fill="#425164"/>
<text x="623" y="163" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">0.12</text>
<text x="623" y="226" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">t5</text>
<line x1="545" y1="60" x2="545" y2="210" stroke="#f2c57c" stroke-width="2" stroke-dasharray="5 4"/>
<text x="551" y="75" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15">k=3</text>
<text x="522" y="251" text-anchor="middle" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15">Top-p keeps 4 (sum 0.88)</text>
<rect x="132" y="278" width="16" height="14" rx="2" fill="#86c5ff"/>
<text x="156" y="290" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Kept by top-p (p = 0.82)</text>
<line x1="364" y1="285" x2="392" y2="285" stroke="#f2c57c" stroke-width="2.5" stroke-dasharray="5 4"/>
<text x="402" y="290" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15">Top-k cutoff (k = 3 fixed)</text>
</svg><figcaption>Top-$p$ ($p = 0.82$) shrinks to 2 tokens when confident and expands to 4 when uncertain. Top-$k$ ($k = 3$) keeps 3 tokens in both cases.</figcaption></figure>

Neither top-$k$ nor top-$p$ is always a subset of the other. If $k = 5$, $p = 0.8$, and the top token has probability $0.9$, then top-$p$ has $1$ token while top-$k$ has $5$. On a flat distribution, top-$p$ can exceed $k$.

{{pyq:6406532124839}}

{{widget:decoding}}

## Deterministic vs stochastic decoding

Every decoding method falls into one of two groups:

- **Deterministic (search)** methods follow a fixed scoring rule with no random draw. Given the same prompt and fixed weights, they return the exact same output every run. This group includes **greedy decoding**, **beam search** (for any integer width $k \ge 1$), and **exhaustive search**.
- **Stochastic (sampling)** methods draw randomly from a probability distribution over more than one candidate token. Repeated runs on the same prompt can produce different outputs. This group includes **top-$k$ sampling** ($k > 1$, $T > 0$) and **top-$p$ sampling** (when more than one token is in the nucleus, $T > 0$).

Four exam traps appear repeatedly in MSQ questions on this distinction:

1. **Greedy decoding with** $T = 2$ (or any $T > 0$) is still deterministic. Dividing logits by positive $T$ never changes which token is largest, so $\arg\max_i P(i \mid T) = \arg\max_i z_i$.
2. **Beam search with** $k = 5$ is still deterministic. Tracking five candidate sentences does not introduce random sampling; it always returns the single highest-scoring sequence.
3. **Top-$p$ or top-$k$ with** $T = 1$ is still stochastic. Setting $T = 1$ leaves the softmax probabilities unchanged and does not turn off random sampling. Even a small $p$ like $0.2$ stays random whenever the top token has probability below $0.2$.
4. **Top-$k$ with** $k = 1$, **or temperature** $T = 0$, collapses to greedy decoding and is deterministic.

{{pyq:6406531863547}}

## Greedy, beam, and exhaustive search

Picture walking through a dark maze of sentences. **Greedy decoding** carries one flashlight and always takes the brightest next hallway without looking back. **Beam search** carries $k$ flashlights and keeps the $k$ brightest partial paths alive at each step. **Exhaustive search** walks every possible hallway to find the guaranteed best route.

All three methods rank complete or partial sequences by their joint probability (or equivalently their sum of log-probabilities):

$$P(y_1, \dots, y_L) = \prod_{t=1}^{L} P(y_t \mid y_{<t})$$

Here $L$ is the output length and $y_{<t}$ denotes all tokens generated before step $t$.

### Active beams and decoder cost

For vocabulary size $V$, beam width $k$, and length $L$:

- **Greedy search**: keeps $1$ active beam at every step. Setting beam width $k = 1$ in beam search produces the exact same algorithm as greedy search.
- **Beam search**: keeps $\min(k, V^t)$ active beams at step $t$. At each step it expands those $k$ beams across $V$ next tokens and retains the top $k$ cumulative products, giving complexity $O(k \cdot V \cdot L)$.
- **Exhaustive search**: keeps all $V^t$ sequences at step $t$. To score every sequence of length $L$, you run the decoder on every prefix of length $0, 1, \dots, L - 1$:

$$\text{Decoder runs} = \sum_{t=0}^{L-1} V^t = \frac{V^L - 1}{V - 1}$$

Do not confuse decoder runs with the $V^L$ candidate sequences at the leaves. For $V = 3$ and $L = 3$, there are $3^3 = 27$ leaf sequences, while the total number of decoder runs is $1 + 3 + 9 = \frac{27 - 1}{3 - 1} = 13$.

**Worked example** (greedy vs beam $k = 2$). Consider vocabulary `{go, turn, stop}` ($V = 3$). At $t = 1$, probabilities are `go: 0.50, turn: 0.40, stop: 0.10`. At $t = 2$, the conditional distributions are:

- After `go`: `go: 0.40, turn: 0.35, stop: 0.25`
- After `turn`: `go: 0.70, turn: 0.20, stop: 0.10`
- After `stop`: `go: 0.50, turn: 0.30, stop: 0.20`

Greedy decoding picks `go` at $t = 1$ ($0.50$), then `go` at $t = 2$ ($0.40$), giving `go go` with probability $0.50 \times 0.40 = 0.200$. Beam search with $k = 2$ keeps both `go` ($0.50$) and `turn` ($0.40$) after $t = 1$, expands all $6$ two-token extensions, and finds **`turn go`** with probability $0.40 \times 0.70 = 0.280$.

<figure><svg viewBox="0 0 700 320" role="img" aria-label="Beam search with width 2 unrolled over 2 steps showing turn go winning at 0.280 over greedy path go go at 0.200">
<rect x="0" y="0" width="700" height="320" rx="8" fill="#131922"/>
<text x="72" y="28" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Input</text>
<text x="275" y="28" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Step t = 1</text>
<text x="565" y="28" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Step t = 2 (cumulative)</text>
<line x1="122" y1="150" x2="208" y2="90" stroke="#f2c57c" stroke-width="2.2"/>
<line x1="122" y1="150" x2="208" y2="195" stroke="#86c5ff" stroke-width="2.2"/>
<line x1="122" y1="150" x2="208" y2="255" stroke="#425164" stroke-width="1.5" stroke-dasharray="4 4"/>
<line x1="342" y1="90" x2="462" y2="60" stroke="#f2c57c" stroke-width="2.2"/>
<line x1="342" y1="90" x2="462" y2="102" stroke="#425164" stroke-width="1.5" stroke-dasharray="4 4"/>
<line x1="342" y1="90" x2="462" y2="144" stroke="#425164" stroke-width="1.5" stroke-dasharray="4 4"/>
<line x1="342" y1="195" x2="462" y2="188" stroke="#86c5ff" stroke-width="2.6"/>
<line x1="342" y1="195" x2="462" y2="230" stroke="#425164" stroke-width="1.5" stroke-dasharray="4 4"/>
<line x1="342" y1="195" x2="462" y2="272" stroke="#425164" stroke-width="1.5" stroke-dasharray="4 4"/>
<rect x="22" y="130" width="100" height="40" rx="6" fill="#1e2732" stroke="#8b99a9" stroke-width="1.5"/>
<text x="72" y="155" text-anchor="middle" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">start</text>
<rect x="208" y="70" width="134" height="40" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/>
<text x="275" y="95" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15">go (0.50)</text>
<rect x="208" y="175" width="134" height="40" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="2"/>
<text x="275" y="200" text-anchor="middle" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15">turn (0.40)</text>
<rect x="208" y="236" width="134" height="36" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.5" stroke-dasharray="4 3"/>
<text x="275" y="259" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">stop (0.10)</text>
<rect x="462" y="42" width="212" height="34" rx="6" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/>
<text x="568" y="64" text-anchor="middle" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15">go go: 0.200 (greedy)</text>
<rect x="462" y="84" width="212" height="34" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.2" stroke-dasharray="4 3"/>
<text x="568" y="106" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">go turn: 0.175</text>
<rect x="462" y="126" width="212" height="34" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.2" stroke-dasharray="4 3"/>
<text x="568" y="148" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">go stop: 0.125</text>
<rect x="462" y="170" width="212" height="36" rx="6" fill="#1e2732" stroke="#86c5ff" stroke-width="2.4"/>
<text x="568" y="193" text-anchor="middle" fill="#86c5ff" font-family="system-ui, sans-serif" font-size="15" font-weight="600">turn go: 0.280 (best)</text>
<rect x="462" y="212" width="212" height="34" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.2" stroke-dasharray="4 3"/>
<text x="568" y="234" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">turn turn: 0.080</text>
<rect x="462" y="254" width="212" height="34" rx="6" fill="#1e2732" stroke="#425164" stroke-width="1.2" stroke-dasharray="4 3"/>
<text x="568" y="276" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">turn stop: 0.040</text>
<rect x="74" y="294" width="16" height="12" rx="2" fill="none" stroke="#86c5ff" stroke-width="2"/>
<text x="98" y="305" fill="#e9eef4" font-family="system-ui, sans-serif" font-size="15">Kept in beam (k = 2)</text>
<rect x="284" y="294" width="16" height="12" rx="2" fill="none" stroke="#f2c57c" stroke-width="2"/>
<text x="308" y="305" fill="#f2c57c" font-family="system-ui, sans-serif" font-size="15">Greedy path (k = 1)</text>
<rect x="478" y="294" width="16" height="12" rx="2" fill="none" stroke="#425164" stroke-width="1.5" stroke-dasharray="3 2"/>
<text x="502" y="305" fill="#b4c0cd" font-family="system-ui, sans-serif" font-size="15">Pruned</text>
</svg><figcaption>Beam search with $k = 2$ keeps turn alive after step 1 and finds turn go (0.280), beating greedy go go (0.200). Dashed boxes are pruned.</figcaption></figure>

When a quiz asks for the minimum beam width needed to keep a target sequence alive, rank **cumulative prefix products** at every step, not the single-column rank of each token.

:::trap Beam search vs top-$k$ sampling
Both inspect the top $k$ highest-probability tokens. Beam search **keeps all** $k$ as parallel hypotheses deterministically. Top-$k$ sampling **picks one** token randomly from those $k$ candidates.
:::

In January 2024 end terms (not repeated since), a 4-mark question printed a probability matrix $\hat{Y}$ and asked for the greedy sequence: take the argmax of each row and exclude the input `[start]` token.

{{pyq:6406531529864}}

## Choosing the right strategy

| Strategy | Random? | Active candidates | Compute cost | Main trade-off |
| --- | --- | --- | --- | --- |
| Greedy search | No | 1 token | $O(V \cdot L)$ | Fast, but often loops or misses higher-probability sequences |
| Beam search (width $k$) | No | $k$ sequences | $O(k \cdot V \cdot L)$ | Tracks multiple hypotheses at low cost; still deterministic |
| Exhaustive search | No | $V^t$ sequences | $O(V^L)$ | Finds exact global optimum; intractable for real vocabularies |
| Top-$k$ sampling | Yes | Fixed $k$ tokens | $O(V \cdot L)$ | Adds variety; fixed $k$ can be too wide or too narrow |
| Top-$p$ sampling | Yes | Dynamic pool ($\sum \ge p$) | $O(V \cdot L)$ | Adapts pool to confidence; can still sample odd tokens |

Use this decision rule for scenario questions:

- Need to **consider multiple possible sequences** with **low computational cost** (for example, machine translation or summarization): pick **beam search**. Exhaustive search explodes as $V^L$, while greedy and top-$p$ only track one sequence at a time.
- Need **identical repeatable output**: pick greedy or beam search (never top-$k$ with $k > 1$ or top-$p$).
- Need **natural variation that stays mostly coherent**: pick **top-$p$ sampling** (around $p = 0.9$, moderate $T$).
- Need **wildly different outputs** across runs: combine sampling with a **high temperature** ($T > 1$).

{{pyq:6406532136800}}

## Do not lose marks here

- **Stopping early in top-$p$**: with cumulative sums `0.4869`, `0.7541`, `0.8868` and $p = 0.78$, the pool has **3** tokens, not **2**. Always include the token that crosses $p$.
- **Dividing by** $p$ **when renormalizing**: divide by the actual kept sum $S = 0.8868$, giving `0.549`, not by $p = 0.78$, which wrongly gives `0.624`.
- **Multiplying logits by** $T$: temperature always divides ($z_i / T$), never multiplies ($z_i \cdot T$), and always runs before softmax.
- **Forgetting to renormalize in top-$k$**: after keeping `{0.36, 0.28}`, divide by `0.64`, not `1.00`, giving `0.5625`, not `0.36`.
- **Calling greedy with** $T = 2$ **stochastic**: $T > 0$ preserves rank order, so greedy still outputs the same argmax every run.
- **Calling beam search with** $k = 5$ **stochastic**: beam search is always deterministic; top-$k$ sampling is the random one.
- **Confusing** $T \to 0^+$ **with** $T \to \infty$: $T \to 0^+$ gives a one-hot greedy choice; $T \to \infty$ gives a uniform distribution.
- **Confusing exhaustive runs with leaves**: for $V = 3, L = 3$, leaves $= 3^3 = 27$, while decoder runs $= (27 - 1)/(3 - 1) = 13$.
- **Assuming sampling guarantees grammar**: neither top-$k$ nor top-$p$ guarantees grammatical text.

## Two-minute recap

- Decoding converts next-token logits into generated text by search (deterministic) or sampling (stochastic).
- Temperature-scaled softmax computes $e^{z_i / T} / \sum_j e^{z_j / T}$: $T > 1$ flattens probabilities, $T < 1$ sharpens them, and $T > 0$ never changes token rank order.
- Top-$k$ keeps a fixed count of the $k$ highest-probability tokens, then divides each by the sum of those $k$ probabilities.
- Top-$p$ (nucleus) keeps the smallest descending prefix summing to at least $p$, including the crossing token, then divides each by the actual kept sum $S$ (not $p$).
- Raising $T > 1$ expands the top-$p$ nucleus; lowering $T < 1$ shrinks it.
- Greedy, beam search (any width $k \ge 1$), greedy with any $T > 0$, and exhaustive search are all deterministic; top-$k$ ($k > 1$) and top-$p$ with $T > 0$ are stochastic.
- Beam search with $k = 1$ equals greedy; beam search keeps all $k$ hypotheses deterministically at cost $O(k \cdot V \cdot L)$, whereas exhaustive search costs $O(V^L)$ and requires $(V^L - 1)/(V - 1)$ decoder runs.

## Key terms

- **Decoding**: Algorithm turning next-token probability distributions into an output token sequence.
- **Logit**: Raw score from the decoder's final linear layer before softmax.
- **Softmax**: Function $e^{z_i} / \sum_j e^{z_j}$ mapping logits to positive probabilities summing to one.
- **Temperature**: Positive divisor $T$ before softmax that flattens ($T > 1$) or sharpens ($T < 1$) probabilities.
- **Greedy decoding**: Deterministic strategy picking the highest-probability token at each step without backtracking.
- **Beam search**: Deterministic search keeping the top $k$ partial sequences alive at each step.
- **Beam width**: Integer $k$ setting how many partial sequences beam search keeps.
- **Exhaustive search**: Deterministic search expanding every length-$L$ sequence at exponential cost.
- **Top-$k$ sampling**: Stochastic strategy keeping the $k$ top tokens, renormalizing, and drawing one.
- **Top-$p$ sampling**: Stochastic (nucleus) strategy keeping the smallest prefix summing to at least $p$.
- **Nucleus**: Dynamic set of highest-probability tokens selected by top-$p$ sampling at one step.
- **Renormalization**: Dividing kept probabilities by their own sum so they total one again.
- **Deterministic decoding**: Strategy with no random draw that repeats the same output every run.
- **Stochastic decoding**: Strategy drawing randomly so repeated runs on one prompt can differ.
