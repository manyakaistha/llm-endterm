A tokenizer turns raw text into a sequence of integer IDs so a language model can look up an embedding vector for each piece. On the end term, you build vocabularies and merge tokens by hand with Byte Pair Encoding (BPE) and WordPiece, score competing splits with the Unigram language model (Viterbi decoding), and reason about how vocabulary size affects sequence length and compute cost.

:::pre You need
- Basic counting and multiplying frequencies by how many times each word appears in a corpus.
- Comparing negative numbers: $-0.9$ is greater than $-1.8$, because $-0.9$ sits closer to $0$.
- Powers, natural logarithms, matrix multiplication, and big-O growth: review [the maths page](learn-foundations.html) if any of these feel rusty.
- Softmax and embedding matrices: a vocabulary of size $V$ gives an embedding table of shape $V \times d$ and an output layer producing $V$ logits per token.
:::

## What gets asked

These counts cover the 7 end-term papers from May 2025 to May 2026.

| Pattern | Papers (of 7) | Total marks | Marks per part |
| :--- | :---: | :---: | :---: |
| Unigram best split (Viterbi) | 3 | 8 | 2 to 3 |
| WordPiece merge score | 2 | 4 | 2 |
| Vocabulary size trade-offs | 1 | 3 | 3 |

Byte Pair Encoding (BPE) by hand appeared in 3 end-term papers in 2024 (0 of 7 in the May 2025 to May 2026 window) and appears frequently in quizzes. It also sets up WordPiece, so this lesson teaches both side by side.

## How text becomes token IDs and why vocabulary size matters

A language model cannot read raw text. Input goes through **normalization** (such as lowercasing) and **pre-tokenization** (splitting on spaces or punctuation, when used), then a **subword tokenizer** assigns integer IDs from a fixed **vocabulary** $V$.

<figure><svg viewBox="0 0 700 155" role="img" aria-label="Tokenization pipeline from raw text to embedding matrix">
<defs><marker id="arr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#8b99a9"/></marker></defs>
<rect x="14" y="32" width="114" height="62" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="71" y="59" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Raw text</text>
<text x="71" y="80" text-anchor="middle" fill="#b4c0cd" font-size="15">string</text>
<line x1="128" y1="63" x2="152" y2="63" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr1)"/>
<rect x="155" y="32" width="132" height="62" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="221" y="59" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Normalize &amp;</text>
<text x="221" y="80" text-anchor="middle" fill="#b4c0cd" font-size="15">pre-tokenize</text>
<line x1="287" y1="63" x2="311" y2="63" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr1)"/>
<rect x="314" y="32" width="128" height="62" rx="8" fill="#1e2732" stroke="#86c5ff" stroke-width="1.8"/>
<text x="378" y="59" text-anchor="middle" fill="#86c5ff" font-size="16" font-weight="600">Subword</text>
<text x="378" y="80" text-anchor="middle" fill="#e9eef4" font-size="15">tokenizer</text>
<line x1="442" y1="63" x2="466" y2="63" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr1)"/>
<rect x="469" y="32" width="102" height="62" rx="8" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="520" y="59" text-anchor="middle" fill="#e9eef4" font-size="16" font-weight="600">Token IDs</text>
<text x="520" y="80" text-anchor="middle" fill="#f2c57c" font-size="15">length T</text>
<line x1="571" y1="63" x2="595" y2="63" stroke="#8b99a9" stroke-width="1.8" marker-end="url(#arr1)"/>
<rect x="598" y="32" width="88" height="62" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="1.8"/>
<text x="642" y="59" text-anchor="middle" fill="#f2c57c" font-size="16" font-weight="600">Embed</text>
<text x="642" y="80" text-anchor="middle" fill="#e9eef4" font-size="15">|V| x d</text>
<text x="350" y="128" text-anchor="middle" fill="#b4c0cd" font-size="15">Larger |V| shrinks sequence length T, but grows the |V| x d table and output softmax.</text>
</svg><figcaption>Pipeline from raw text to token embeddings. A fixed context window limits $T$, while $\lvert V \rvert$ sets the embedding and softmax size.</figcaption></figure>

Think of tokens as reusable building blocks. You can cut text at three granularities:

| Granularity | Unit | Vocabulary size $\lvert V \rvert$ | Sequence length $T$ | Main problem |
| :--- | :--- | :--- | :--- | :--- |
| Character | One character | Tiny (roughly 100) | Very long | Attention cost explodes as $O(T^2)$ |
| Word | One whole word | Huge (over 250,000) | Short | Unseen words become **out-of-vocabulary (OOV)** |
| Subword | Common words whole, rare words split | Moderate (30,000 to 100,000) | Moderate | Balances both extremes |

An **out-of-vocabulary (OOV)** word is missing from $V$ (often mapped to `<unk>`). Subword tokenizers prevent word-level OOV by splitting rare words like `unbelievable` into known pieces (`un`, `believ`, `able`) while keeping frequent words whole. Unseen characters remain OOV unless you use byte-level BPE.

Growing $|V|$ trades **sequence length** against **matrix size**:
- Fewer tokens cover the same sentence.
- The **embedding matrix** has shape $|V| \times d$; larger $|V|$ adds rows and memory while hidden width $d$ stays fixed.
- Output projection and softmax cost $O(T d |V|)$.
- Architectural **context length** $T$ stays fixed; larger $|V|$ packs more raw words into $T$ slots without raising $T$. One older key (September 2024, afternoon) used $T$ for the number of tokens in a text, and so marked "a smaller vocabulary increases $T$" as true. Check which meaning the question uses.

**Worked example.** Fix hidden width $d = 768$.
- At $|V| = 32{,}000$, the embedding matrix holds $32{,}000 \times 768 = 24{,}576{,}000$ parameters ($24.58\text{M}$).
- At $|V| = 100{,}000$, it holds $100{,}000 \times 768 = 76{,}800{,}000$ parameters ($76.80\text{M}$), which is $100{,}000 / 32{,}000 = 3.12\times$ larger.
- Now compare a 12-word sentence of 60 characters under word vs character tokenization. Going from $T = 12$ to $T = 60$ multiplies $T$ by $60 / 12 = 5$, which multiplies standard self-attention cost ($O(T^2)$) by $60^2 / 12^2 = 3600 / 144 = 25\times$.

{{pyq:6406531422516}}

{{pyq:6406531040925}}

## Byte Pair Encoding counts raw pairs and builds up

**Byte Pair Encoding (BPE)** builds bottom-up. Start with every unique character plus an end-of-word marker, usually `</w>`, which separates word endings from middles (so `in` inside `inside` differs from `in` at word end). Count `</w>` as **one** token, never as four characters.

Each step:
1. Count every **adjacent** pair inside each word, weighted by word frequency (never across word boundaries).
2. Pick the highest raw count $f$; break ties as instructed (often earliest in $V_0$).
3. Merge every occurrence of $(a,b)$ into $ab$ and append $ab$ to $V$. Keep $a$ and $b$ in $V$ permanently.
4. Update counts and repeat for $M$ merges.

Key formulas:
- **Vocabulary size:** $|V_M| = |V_0| + M$.
- **Corpus length:** each merged occurrence turns 2 tokens into 1, so total tokens drop by $f$ (not $2f$). For $a \neq b$, both standalone counts drop by $f$, and $ab$ gets count $f$.

**Worked example.** Dictionary with `</w>` appended:

| Word | Tokens | Freq |
| :--- | :--- | :---: |
| `walk` | `w a l k </w>` | 4 |
| `walker` | `w a l k e r </w>` | 2 |
| `talk` | `t a l k </w>` | 3 |
| `wall` | `w a l l </w>` | 2 |

1. $V_0 = [\text{'w'}, \text{'a'}, \text{'l'}, \text{'k'}, \text{'</w>'}, \text{'e'}, \text{'r'}, \text{'t'}]$, so $|V_0| = 8$.
2. Corpus length: $4(5)+2(7)+3(5)+2(5) = 59$ tokens.
3. Single counts: `w`:8, `a`:11, `l`:$4+2+3+2(2)=13$, `k`:9, `</w>`:11, `e`:2, `r`:2, `t`:3.
4. Pair counts: `('a','l')`:11, `('l','k')`:9, `('w','a')`:8, `('k','</w>')`:7, `('t','a')`:3; `('k','e')`, `('e','r')`, `('r','</w>')`, `('l','l')`, `('l','</w>')`: 2 each.
5. **Merge 1:** `('a','l')` wins ($f=11$) $\to$ `al`. New $|V_1| = 8+1=9$. New corpus length: $59-11=48$. Counts update: `a` $11\to0$, `l` $13\to2$ (the second `l` in `wall` stays), `al` $=11$. Updated words: `w al k </w>` (4), `w al k e r </w>` (2), `t al k </w>` (3), `w al l </w>` (2).

{{pyq:6406531040927}}

### Tokenizing a new word with BPE

At inference time, BPE applies the learned merges **in the exact order they were created**, not by longest match. If the base vocabulary only has lowercase letters and the prompt says input text is normalized, lowercase the input before splitting.

**Worked example.** Suppose the base vocabulary has `a` to `z` and the learned merges, in order, are `['er', 'st', 'as', 'ast']`. Tokenize `"Faster"` (normalized):
1. Lowercase and split: `['f', 'a', 's', 't', 'e', 'r']` (6 tokens).
2. Merge `er`: `['f', 'a', 's', 't', 'er']` (5 tokens).
3. Merge `st`: `['f', 'a', 'st', 'er']` (4 tokens).
4. Merge `as`: no match, because `s` is already inside `st`.
5. Merge `ast`: no match. Final output has 4 tokens: `['f', 'a', 'st', 'er']`.

{{pyq:640653820879}}

## WordPiece divides by both single-token counts

Raw frequency favors pairs made of common letters even when they meet only by accident. **WordPiece** keeps BPE's bottom-up merge loop, but scores each adjacent pair $(a, b)$ by dividing its pair frequency by the product of the two individual token frequencies:

$$\text{score}(a, b) = \frac{\text{freq}(a, b)}{\text{freq}(a) \times \text{freq}(b)}$$

- $\text{freq}(a, b)$: weighted count of **strictly adjacent** occurrences of $a$ followed immediately by $b$ in the corpus.
- $\text{freq}(a)$ and $\text{freq}(b)$: weighted counts of tokens $a$ and $b$ across the corpus.

Because the denominator multiplies $\text{freq}(a)$ and $\text{freq}(b)$, WordPiece prefers pairs whose pieces appear together often relative to how often they appear alone. If the problem omits the full corpus frequencies of $a$ or $b$, or if two candidates tie, you cannot pick a winner from pair counts alone.

**Worked example (missing denominator counts).** Given `undo` (80) and `unpack` (4), compare `un + do` and `un + pack`. Using only those two words, `un`:84, `do`:80, `pack`:4:
- $\text{score}(\text{un}, \text{do}) = 80 / (84 \times 80) = 1/84$.
- $\text{score}(\text{un}, \text{pack}) = 4 / (84 \times 4) = 1/84$.
They tie. If `do` appears 400 more times elsewhere (480 total) and `pack` 6 more times (10 total), `un + pack` scores $4/(84\times10)\approx0.00476$ and beats `un + do` at $80/(84\times480)\approx0.00198$. Full counts are required.

**Worked example (`walk/walker/talk/wall`).** Using the BPE-section counts (`w`:8, `a`:11, `l`:13, `k`:9, `</w>`:11, `e`:2, `r`:2, `t`:3):

| Pair | Count | Denominator | Score |
| :--- | :---: | :---: | :---: |
| `('e','r')` | 2 | $2\times2=4$ | **0.5000** |
| `('k','e')` | 2 | $9\times2=18$ | 0.1111 |
| `('w','a')` | 8 | $8\times11=88$ | 0.0909 |
| `('t','a')` | 3 | $3\times11=33$ | 0.0909 |
| `('r','</w>')` | 2 | $2\times11=22$ | 0.0909 |
| `('a','l')` | 11 | $11\times13=143$ | 0.0769 |
| `('l','k')` | 9 | $13\times9=117$ | 0.0769 |
| `('k','</w>')` | 7 | $9\times11=99$ | 0.0707 |
| `('l','</w>')` | 2 | $13\times11=143$ | 0.0140 |
| `('l','l')` | 2 | $13\times13=169$ | 0.0118 |

BPE merged `('a','l')` (count 11). WordPiece merges `('e','r')` ($0.5000$), because `e` and `r` never appear apart here. Pair `('l','l')` scores lowest ($0.0118$).

:::trap Raw count vs WordPiece score
When comparing two merges, never pick the bigger numerator alone. Always divide by $\text{freq}(a) \times \text{freq}(b)$, and check whether the question actually gives you those individual counts across the full corpus.
:::

{{pyq:6406531859500}}

{{pyq:6406531040929}}

### WordPiece notation and inference

Instead of `</w>`, standard WordPiece (used by BERT) marks any **non-initial** subword piece with the prefix `##`. At inference time, WordPiece scans **left to right with greedy longest-match-first**: at each position it picks the longest vocabulary token that matches the remaining prefix.

**Worked example.** With vocabulary `['work', '##er', 'worker', '##s']`, tokenize `workers`. At the start of `workers`, both `work` (length 4) and `worker` (length 6) match. WordPiece takes the longest match, `worker`. The remaining suffix `s` continues the word, so it matches `##s`. Result: `['worker', '##s']`, not `['work', '##er', '##s']`.

{{widget:pairs}}

## Unigram LM and SentencePiece score whole splits with logs

BPE and WordPiece build **bottom-up** by merging pairs. The **Unigram language model** (the default algorithm inside **SentencePiece**) works **top-down**: it starts with a large seed vocabulary, estimates each token's probability $P(x)$ using Expectation-Maximization (EM), prunes tokens whose removal hurts corpus likelihood the least, and repeats until hitting the target size.

SentencePiece treats raw text as a character stream and encodes whitespace as a regular token (such as `_` or `▁`). That removes the need for a language-specific pre-tokenizer, so it works cleanly on languages without spaces between words. Note that SentencePiece as a library also supports BPE, but exam questions contrasting SentencePiece with BPE mean its Unigram LM algorithm.

### Quick prerequisite: probabilities and natural logs

A probability satisfies $0 < P(x) \le 1$. The **natural logarithm** $\log P(x)$ (base $e$) turns multiplication into addition:

$$\log\bigl(P(x_1) \times P(x_2)\bigr) = \log P(x_1) + \log P(x_2)$$

For example, $0.5 \times 0.2 = 0.1$. Taking natural logs gives $\log(0.5) \approx -0.6931$ and $\log(0.2) \approx -1.6094$; their sum is $-2.3026$, which equals $\log(0.1)$.

Because every probability is at most $1$, every log-probability is **zero or negative**. Larger probability means a **less negative** log-probability (closer to $0$): $-1.1 > -2.5$, since $e^{-1.1} \approx 0.333$ while $e^{-2.5} \approx 0.082$. For more log rules, see [the maths page](learn-foundations.html).

### Scoring a split and running Viterbi

Under the Unigram LM, tokens in a segmentation $(s_1, \dots, s_m)$ are treated as independent. Its probability is the product $\prod_{k=1}^m P(s_k)$, so its log-probability is the sum:

$$\log P(s_1, \dots, s_m) = \sum_{k=1}^m \log P(s_k)$$

The **Viterbi algorithm** uses dynamic programming to find the highest-scoring split of a word $w$ of length $n$. Define $\text{best}[t]$ as the maximum log-probability of splitting the prefix $w[0:t]$, starting with $\text{best}[0] = 0$:

$$\text{best}[t] = \max_{0 \le s < t,\; w[s:t] \in V} \bigl(\text{best}[s] + \log P(w[s:t])\bigr)$$

Store the winning split point $s$ at each index $t$. When you reach $t = n$, backtrack from $n$ back to $0$ to read off the tokens.

**Worked example.** Segment `carpet` using this vocabulary:

| Token | `c` | `a` | `ca` | `car` | `r` | `p` | `pet` | `e` | `t` | `et` | `carp` | `carpet` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\log P$ | $-0.4$ | $-0.5$ | $-1.2$ | $-1.1$ | $-0.6$ | $-0.7$ | $-1.0$ | $-0.5$ | $-0.5$ | $-1.4$ | $-2.4$ | $-3.1$ |

Walk forward from $\text{best}[0] = 0.0$:
- $t=1$ (`c`): `c` gives $0.0-0.4=-0.4$. $\text{best}[1]=-0.4$ ($s=0$).
- $t=2$ (`ca`): `ca` ($-1.2$) vs $\text{best}[1]+\text{a}$ ($-0.9$). $\text{best}[2]=-0.9$ ($s=1$).
- $t=3$ (`car`): `car` ($-1.1$) vs $\text{best}[2]+\text{r}$ ($-1.5$). $\text{best}[3]=-1.1$ ($s=0$).
- $t=4$ (`carp`): `carp` ($-2.4$) vs $\text{best}[3]+\text{p}$ ($-1.8$). $\text{best}[4]=-1.8$ ($s=3$).
- $t=5$ (`carpe`): $\text{best}[4]+\text{e}$ ($-2.3$). $\text{best}[5]=-2.3$ ($s=4$).
- $t=6$ (`carpet`): `carpet` ($-3.1$), $\text{best}[3]+\text{pet}$ ($-2.1$), $\text{best}[4]+\text{et}$ ($-3.2$), $\text{best}[5]+\text{t}$ ($-2.8$).

The maximum is $-2.1$ from $s=3$. Backtrack $6\to3$ (`pet`), $3\to0$ (`car`): winning split `car,pet` ($e^{-2.1}\approx0.1225$), beating whole-word `carpet` ($-3.1$, $0.0450$).

<figure><svg viewBox="0 0 700 296" role="img" aria-label="Viterbi prefix graph for carpet showing best split car and pet">
<defs>
  <marker id="arrB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#86c5ff"/></marker>
  <marker id="arrG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#8b99a9"/></marker>
</defs>
<path d="M 72 138 Q 255 -6 435 138" fill="none" stroke="#8b99a9" stroke-width="1.4" stroke-dasharray="5,4" marker-end="url(#arrG)"/>
<text x="255" y="48" text-anchor="middle" fill="#b4c0cd" font-size="15">carp (-2.4)</text>
<path d="M 74 140 Q 208 66 336 140" fill="none" stroke="#86c5ff" stroke-width="2.6" marker-end="url(#arrB)"/>
<text x="208" y="96" text-anchor="middle" fill="#86c5ff" font-size="15" font-weight="600">car (-1.1)</text>
<path d="M 356 140 Q 490 26 617 140" fill="none" stroke="#86c5ff" stroke-width="2.6" marker-end="url(#arrB)"/>
<text x="490" y="68" text-anchor="middle" fill="#86c5ff" font-size="15" font-weight="600">pet (-1.0)</text>
<path d="M 454 142 Q 536 102 614 142" fill="none" stroke="#8b99a9" stroke-width="1.4" stroke-dasharray="4,4" marker-end="url(#arrG)"/>
<text x="536" y="114" text-anchor="middle" fill="#b4c0cd" font-size="15">et (-1.4)</text>
<path d="M 70 202 Q 349 266 626 202" fill="none" stroke="#8b99a9" stroke-width="1.4" stroke-dasharray="5,4" marker-end="url(#arrG)"/>
<text x="349" y="252" text-anchor="middle" fill="#f2c57c" font-size="15">carpet (-3.1)</text>
<text x="115" y="162" text-anchor="middle" fill="#b4c0cd" font-size="15">c</text>
<text x="208" y="162" text-anchor="middle" fill="#b4c0cd" font-size="15">a</text>
<text x="302" y="162" text-anchor="middle" fill="#b4c0cd" font-size="15">r</text>
<text x="396" y="162" text-anchor="middle" fill="#b4c0cd" font-size="15">p</text>
<text x="490" y="162" text-anchor="middle" fill="#b4c0cd" font-size="15">e</text>
<text x="584" y="162" text-anchor="middle" fill="#b4c0cd" font-size="15">t</text>
<circle cx="68" cy="154" r="16" fill="#1e2732" stroke="#86c5ff" stroke-width="2"/>
<text x="68" y="159" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">0</text>
<text x="68" y="192" text-anchor="middle" fill="#e9eef4" font-size="15">0.0</text>
<circle cx="162" cy="154" r="16" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="162" y="159" text-anchor="middle" fill="#e9eef4" font-size="15">1</text>
<text x="162" y="192" text-anchor="middle" fill="#b4c0cd" font-size="15">-0.4</text>
<circle cx="255" cy="154" r="16" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="255" y="159" text-anchor="middle" fill="#e9eef4" font-size="15">2</text>
<text x="255" y="192" text-anchor="middle" fill="#b4c0cd" font-size="15">-0.9</text>
<circle cx="349" cy="154" r="16" fill="#1e2732" stroke="#86c5ff" stroke-width="2"/>
<text x="349" y="159" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">3</text>
<text x="349" y="192" text-anchor="middle" fill="#86c5ff" font-size="15" font-weight="600">-1.1</text>
<circle cx="443" cy="154" r="16" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="443" y="159" text-anchor="middle" fill="#e9eef4" font-size="15">4</text>
<text x="443" y="192" text-anchor="middle" fill="#b4c0cd" font-size="15">-1.8</text>
<circle cx="536" cy="154" r="16" fill="#1e2732" stroke="#425164" stroke-width="1.5"/>
<text x="536" y="159" text-anchor="middle" fill="#e9eef4" font-size="15">5</text>
<text x="536" y="192" text-anchor="middle" fill="#b4c0cd" font-size="15">-2.3</text>
<circle cx="630" cy="154" r="16" fill="#1e2732" stroke="#86c5ff" stroke-width="2"/>
<text x="630" y="159" text-anchor="middle" fill="#e9eef4" font-size="15" font-weight="600">6</text>
<text x="630" y="192" text-anchor="middle" fill="#86c5ff" font-size="15" font-weight="600">-2.1</text>
<text x="350" y="280" text-anchor="middle" fill="#b4c0cd" font-size="15">Numbers below each node show best[t]. Backtrack from 6 to 3 to 0 for [car, pet].</text>
</svg><figcaption>Selected edges for the Viterbi prefix graph on "carpet". Solid blue arcs form the winning path with total log-probability $-2.1$.</figcaption></figure>

### When a question gives raw counts instead of logs

Some quiz questions give a tiny corpus and ask for the most probable split directly. First verify every piece is in $V$ (otherwise probability is $0$) and concatenates to the target string. Then multiply $\prod \frac{\text{count}(t_k)}{N}$, where $N$ is the total token count in the corpus. Extra pieces add another $1/N$ factor, so never compare numerators alone.

For example, from `"he is at home"` ($4$ whole words plus $10$ characters, $N = 14$), `['h', 'e', 'a', 't']` scores $\frac{2 \times 2 \times 1 \times 1}{14^4} = \frac{4}{38{,}416} \approx 1.04 \times 10^{-4}$, whereas `['he', 'at']` scores $\frac{1 \times 1}{14^2} = \frac{1}{196} \approx 5.10 \times 10^{-3}$, nearly $49\times$ higher.

{{pyq:6406531425134}}

## Comparing BPE, WordPiece, and SentencePiece

| Property | BPE | WordPiece | Unigram LM (SentencePiece) |
| :--- | :--- | :--- | :--- |
| Build direction | Bottom-up (merge) | Bottom-up (merge) | Top-down (prune) |
| Selection criterion | Highest raw pair count | Highest $\frac{\text{freq}(a,b)}{\text{freq}(a)\text{freq}(b)}$ | Smallest likelihood drop (EM) |
| Boundary marker | `</w>` (end of word) | `##` (continuation piece) | `_` or `▁` (space symbol) |
| Inference rule | Apply merges in creation order | Greedy longest-match-first | Viterbi max log-probability |
| Pre-tokenization needed | Usually yes | Usually yes | No (raw stream) |
| Common models | GPT family, RoBERTa | BERT, DistilBERT | T5, ALBERT, XLM-R, mT5 |

## Do not lose marks here

- **Using BPE's rule for WordPiece.** Wrong: picking `un + play` because $100>3$. Right: divide by $\text{freq}(a)\times\text{freq}(b)$; pick "insufficient information" if full counts are missing or tied.
- **Choosing the most negative log-prob.** Wrong: $-3.1$ beats $-2.1$. Right: $-2.1>-3.1$.
- **Splitting `</w>` into four tokens.** Wrong: counting `<`, `/`, `w`, `>`. Right: `</w>` is $1$ atomic token.
- **Subtracting** $2f$ **per BPE merge.** Wrong: $59-22=37$. Right: $59-11=48$.
- **Deleting merged constituents from** $V$. Wrong: shrinking $V$ after merging. Right: $|V_M|=|V_0|+M$.
- **Skipping normalization in BPE inference.** Wrong: turning `S` and `T` into `<unk>` when text is normalized. Right: lowercase first.
- **Confusing** $|V|$ **with** $T$ **or** $d$. Wrong: thinking bigger $|V|$ raises $T$ or widens embeddings. Right: $T$ and $d$ are fixed; bigger $|V|$ cuts tokens per sentence and grows the $|V|\times d$ table and softmax.
- **Ignoring word frequencies.** Wrong: counting each word once. Right: weight by corpus frequency.

## Two-minute recap

- Subword tokenizers keep common words whole and split rare words, balancing $|V|$ and $T$.
- Growing $|V|$ cuts tokens per sentence, grows the $|V| \times d$ table and softmax, and leaves $T$ fixed.
- BPE starts from unique characters plus `</w>` (one token), merges the highest raw-count pair, keeps old tokens ($|V_M|=|V_0|+M$), and cuts corpus length by $f$.
- At inference, BPE normalizes input and applies merges in creation order.
- WordPiece maximizes $\frac{\text{freq}(a,b)}{\text{freq}(a)\text{freq}(b)}$, marks continuations with `##`, and decodes by greedy longest match.
- Unigram LM (SentencePiece) prunes top-down with EM, treats whitespace as a token, and runs Viterbi DP to maximize $\sum \log P(s_k)$.
- In Viterbi, least negative wins.

## Key terms

- **Token**: A discrete piece of text (character, subword, or word) mapped to an integer ID in the vocabulary.
- **Vocabulary**: The fixed set $V$ of all tokens a tokenizer can emit, with size $|V|$.
- **Out-of-vocabulary (OOV)**: A word or character missing from the tokenizer's vocabulary and replaced by a fallback token.
- **Normalization**: The cleanup step before splitting, such as lowercasing text to match a lowercase base vocabulary.
- **Pre-tokenization**: Splitting raw text into initial chunks (often on whitespace) before running a subword algorithm.
- **Subword tokenization**: Splitting text between character and word granularity so frequent words stay intact and rare words decompose.
- **Byte Pair Encoding (BPE)**: A bottom-up tokenizer that iteratively merges the highest raw-frequency adjacent token pair.
- **End-of-word marker**: A single atomic symbol such as `</w>` appended to each word so word boundaries stay visible.
- **WordPiece**: A bottom-up tokenizer that merges the adjacent pair maximizing $\frac{\text{freq}(a, b)}{\text{freq}(a) \times \text{freq}(b)}$.
- **Continuation prefix**: The `##` marker used by WordPiece to indicate a token that continues the previous word without a space.
- **Longest-match-first**: The greedy left-to-right inference rule used by WordPiece to pick the longest matching vocabulary token.
- **Unigram language model**: A top-down probabilistic tokenizer that prunes a large seed vocabulary and scores each split by the product of token probabilities.
- **SentencePiece**: A language-independent tokenization library that treats whitespace as a normal token and defaults to the Unigram LM algorithm.
- **Viterbi algorithm**: The dynamic programming algorithm that finds the split with the highest total log-probability across all prefixes.
