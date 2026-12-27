Large language models learn from web corpora, so the size, cleanliness, and uniqueness of training data govern how well a model generalizes. End-term papers test three skills here: counting total tokens seen, predicting the effect of repetition or unbalanced scaling, and knowing how a web-cleaning pipeline such as C4 filters raw text.

:::pre You need
- Powers, decimal billions ($10^9$), and negative exponents: see [the maths page](learn-foundations.html).
- Tokens and context windows: see [tokenizers](learn-tokenizers.html).
- Epoch: one full pass through the unique training dataset.
- Gradient step: updates weights using one batch of sequences to lower prediction loss.
:::

## What gets asked

Counts cover the **7 end-term papers from May 2025 to May 2026**.

| Pattern | Papers (of 7) | Total marks | Marks per part |
| :--- | :--- | :--- | :--- |
| Token counts and epochs | 1 | 2 | 2 |
| Scaling and repetition | 1 | 2 | 2 |

One older end-term question (`September 2024`, 2 marks) and several 2025 to 2026 Quiz 2 questions also test C4 rules, pipeline order, filter retention math, and compute-optimal scaling, so all three families appear below.

## Counting training tokens and epochs

At each training step, the model reads one batch of sequences, and every sequence holds a fixed number of tokens. Total tokens seen is the product:

$$D = S \times B \times T$$

Here $D$ is total tokens seen, $S$ is training steps, $B$ is batch size in sequences, and $T$ is sequence length (context window) in tokens. Given a corpus of $D_{\text{corpus}}$ unique tokens, the number of epochs is:

$$\text{Epochs} = \frac{D}{D_{\text{corpus}}}$$

When a question asks for $D$ in **billions (B)**, divide by the decimal billion $10^9$, not the binary factor $2^{30}$.

### Worked example

Take $S = 50{,}000$ steps, $B = 512$ sequences, $T = 1024$ tokens, and a $10\text{ B}$-token corpus.

1. Tokens per step: $512 \times 1024 = 524{,}288$.
2. Total tokens: $50{,}000 \times 524{,}288 = 26{,}214{,}400{,}000$.
3. Decimal billions: $26{,}214{,}400{,}000 / 10^9 = 26.2144\text{ B}$.
4. Epochs: $26.2144 / 10 = 2.62144$.

Dividing by $2^{30}$ wrongly gives $24.414\text{ B}$. For comparison, T5's baseline ran $2^{19}$ steps at $B = 128, T = 512$ ($2^{35} \approx 34.36\text{ B}$ tokens), and T5-11B ran $2^{20}$ steps at $B = 2048, T = 512$ ($2^{40} \approx 1.10\text{ T}$ tokens).

{{pyq:6406532124843}}

## Repetition, memorization, and overfitting

Reading the same practice page twenty times lets you memorize its wording without learning the subject. A language model does the same when a small corpus is repeated for many epochs or contains duplicate passages.

If a paragraph appears $k$ times, gradient descent applies $k$ times as many updates pushing weights toward that exact string. Training loss keeps falling, while unseen validation and downstream accuracy get **worse** because the model overfits and memorizes.

In the T5 dataset-size study, shrinking C4 by $2^k$ and training for $2^k$ times as many epochs kept total tokens constant. As repetition rose, training loss dropped sharply and downstream performance degraded instead of plateauing.

Deduplication removes exact and near-exact copies inside the corpus and across train and test splits. It stops repeated text from dominating gradient updates, reduces verbatim repetition during generation, saves wasted training steps, and prevents **data leakage** (test examples sitting inside the training set and inflating scores).

:::note Deduplication has limits
Deduplication does not guarantee higher accuracy on every task and does not replace regularization such as dropout or weight decay. Even on unique text, a large model can still overfit.
:::

{{pyq:6406532136804}}

## Compute-optimal scaling laws

Scaling laws link held-out **test loss** to parameter count $N$, training tokens $D$, and compute $C$ in FLOPs. The function $L(N, D)$ measures **in-distribution test loss** on unseen text from the training distribution. It is not training loss (memorization bends that below the curve) and not out-of-distribution test loss (which adds a mismatch offset).

For a dense Transformer, training compute is approximated by:

$$C \approx 6 N D$$

Here $N$ is non-embedding parameters, $D$ is training tokens, and $C$ is FLOPs. With $C$ fixed, a larger model forces fewer tokens: $D \approx C / (6N)$.

Under **Chinchilla compute-optimal scaling**, parameters and tokens scale equally with compute:

$$N \propto C^{0.5}, \qquad D \propto C^{0.5}$$

That ratio is roughly $20$ tokens per parameter. Imbalanced scaling wastes compute:

- **Huge** $N$, **small** $D$: the model is **under-trained** and loses to a smaller model trained on more tokens with the same $C$.
- **Small** $N$, **huge** $D$: the model is **over-trained** and limited by capacity.

### Power-law loss ratios

For $\alpha > 0$, doubling $x$ multiplies $x^{-\alpha}$ by $2^{-\alpha} < 1$ (for instance, $2^{-0.08} \approx 0.9461$ and $2^{-0.10} \approx 0.9330$). Kaplan-style laws write test loss as:

$$L(N, D) = \left(\frac{N}{N_c}\right)^{-\alpha_N} + \left(\frac{D}{D_c}\right)^{-\alpha_D}$$

Here $N_c, D_c$ are scale constants and $\alpha_N, \alpha_D$ are positive exponents.

### Worked example

Given $C = 1.2 \times 10^{22}$ FLOPs and $N = 10^{10}$ ($10\text{ B}$), you get $D = C / (6N) = 2 \times 10^{11}$ tokens ($20$ per parameter). Choosing $N = 5 \times 10^{10}$ on the same $C$ leaves only $D = 4 \times 10^{10}$ ($0.8$ per parameter), severely under-trained. Scaling compute by $9\times$ multiplies both $N$ and $D$ by $\sqrt{9} = 3$: $N' = 3 \times 10^{10}$, $D' = 6 \times 10^{11}$ ($6N'D' = 1.08 \times 10^{23} = 9C$).

With $\alpha_N = 0.08$, $\alpha_D = 0.10$, and baseline terms $1.2$ and $1.0$ ($L_{\text{old}} = 2.2$), doubling both $N$ and $D$ gives $L_{\text{new}} = 1.2(2^{-0.08}) + 1.0(2^{-0.10}) \approx 1.2(0.9461) + 0.9330 = 2.0683$, so $L_{\text{new}} / L_{\text{old}} \approx 0.9401$.

{{pyq:6406532197561}}

## Cleaning raw web text and the C4 pipeline

Good pre-training data balances **scale**, **diversity**, and **quality**. Quality beats raw size: in T5, filtered **C4** (Colossal Clean Crawled Corpus) was $\approx 750\text{ GB}$ ($156\text{ B}$ tokens), whereas **Unfiltered-C4** was $\approx 6.1\text{ TB}$ (over $8\times$ larger) yet scored worse on every downstream task.

C4 applies rule-based filters to Common Crawl pages:

- Drops non-English text via language identification.
- Drops lines without terminal punctuation (`.`, `!`, `?`, or `"`), removing code and menus.
- Drops pages with placeholder text (`lorem ipsum`) or JavaScript notices.
- Drops duplicate sentences and spans.
- Keeps misspelled English words because C4 has **no spell checker**.

### Efficient pipeline order

Run the cheapest filters that cut the most pages first. Save ML classifiers and in-place text edits for the smaller surviving set.

<figure><svg viewBox="0 0 700 232" role="img" aria-label="Six-stage web data cleaning pipeline ordered from cheapest filters first to heaviest steps and in-place edits last"><text x="350" y="18" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">Cheaper, faster filters first</text><rect x="20" y="32" width="196" height="62" rx="8" fill="#1e2732" stroke="#86c5ff" stroke-width="2"/><text x="118" y="59" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">1. URL filter</text><text x="118" y="81" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">drop blocked domains</text><line x1="216" y1="63" x2="246" y2="63" stroke="#8b99a9" stroke-width="2"/><polygon points="246,58 254,63 246,68" fill="#8b99a9"/><rect x="254" y="32" width="194" height="62" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="351" y="59" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">2. Exact dedup</text><text x="351" y="81" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">hash identical pages</text><line x1="448" y1="63" x2="478" y2="63" stroke="#8b99a9" stroke-width="2"/><polygon points="478,58 486,63 478,68" fill="#8b99a9"/><rect x="486" y="32" width="194" height="62" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="583" y="59" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">3. Fuzzy dedup</text><text x="583" y="81" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">MinHash near-copies</text><line x1="583" y1="94" x2="583" y2="122" stroke="#8b99a9" stroke-width="2"/><polygon points="578,122 583,130 588,122" fill="#8b99a9"/><rect x="486" y="130" width="194" height="62" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="583" y="157" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">4. Quality rules</text><text x="583" y="179" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">heuristics and spam</text><line x1="486" y1="161" x2="456" y2="161" stroke="#8b99a9" stroke-width="2"/><polygon points="456,156 448,161 456,166" fill="#8b99a9"/><rect x="254" y="130" width="194" height="62" rx="8" fill="#1e2732" stroke="#425164" stroke-width="2"/><text x="351" y="157" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">5. ML toxicity</text><text x="351" y="179" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">classifier filtering</text><line x1="254" y1="161" x2="224" y2="161" stroke="#8b99a9" stroke-width="2"/><polygon points="224,156 216,161 224,166" fill="#8b99a9"/><rect x="20" y="130" width="196" height="62" rx="8" fill="#1e2732" stroke="#f2c57c" stroke-width="2"/><text x="118" y="157" text-anchor="middle" fill="#e9eef4" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">6. Regex PII</text><text x="118" y="179" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">redact IDs and phones</text><text x="350" y="220" text-anchor="middle" fill="#b4c0cd" font-family="system-ui, -apple-system, sans-serif" font-size="15">Heavier models and in-place edits last</text></svg><figcaption>Six-stage cleaning order: URL filtering skips bad pages before reading bodies, exact hashing trims copies before MinHash, and regex PII scrubbing runs last so edits never affect earlier deduplication.</figcaption></figure>

BPE tokenization and RLHF are not text-cleaning steps: BPE converts clean text to IDs, and RLHF runs after pre-training.

{{pyq:6406531040934}}

### Sequential filter retention

Each chained filter removes a fraction $d_i$ of what **survived the previous stage**. Multiply kept fractions:

$$R_{\text{final}} = (1 - d_1)(1 - d_2)\cdots(1 - d_k)$$

If stages drop $40\%$, $25\%$, and $10\%$ sequentially, then $R_{\text{final}} = 0.60 \times 0.75 \times 0.90 = 0.405 = 40.5\%$. Adding drops ($40\% + 25\% + 10\% = 75\%$) to get $25\%$ is wrong.

{{pyq:6406531815708}}

## Do not lose marks here

- **Decimal vs binary billions:** divide by $10^9$ ($26.2144\text{ B}$), not $2^{30}$ ($24.414\text{ B}$). Do not round $2048 \times 512 = 1{,}048{,}576$ down to $10^6$.
- **Under-trained vs over-trained:** huge $N$ on small $D$ is **under-trained**, not over-trained.
- **Repetition does not plateau:** many epochs on a small corpus causes memorization and drops downstream accuracy.
- **Scaling-law loss:** $L(N, D)$ models **in-distribution test loss**, not training or out-of-distribution loss.
- **C4 and typos:** C4 drops non-English text, code, `lorem ipsum`, JavaScript notices, and duplicate spans, but **keeps typos**.
- **Sequential drops:** multiply $(1 - d_i)$; never add removal percentages.
- **Absolute dedup claims:** deduplication reduces overfitting and leakage, but never guarantees higher accuracy on every task or replaces dropout and weight decay.

## Two-minute recap

- Total tokens: $D = S \times B \times T$. Divide by $10^9$ for decimal billions and by $D_{\text{corpus}}$ for epochs.
- Repeating a small dataset lowers training loss but hurts generalization via memorization.
- Deduplication cuts repeated updates, verbatim generation, and train-test data leakage.
- Compute is $C \approx 6ND$. Chinchilla scales both $N$ and $D$ as $C^{0.5}$ ($\approx 20$ tokens per parameter), so $k\times$ compute multiplies both by $\sqrt{k}$.
- Scaling laws predict held-out in-distribution test loss.
- Filtered C4 beat Unfiltered-C4 despite being over $8\times$ smaller.
- Order filters cheapest-first: URL filter, exact dedup, MinHash fuzzy dedup, quality rules, ML toxicity, regex PII. Multiply $(1 - d_i)$ for final retention.

## Key terms

- **Token budget**: Total tokens seen during training, equal to steps times batch size times sequence length.
- **Epoch**: One complete pass over every unique example in the training dataset.
- **Overfitting**: Memorizing repeated training text so training loss drops while unseen test performance degrades.
- **Deduplication**: Removing exact or near-duplicate passages within a corpus or across train and test splits.
- **Data leakage**: Evaluation examples appearing in training data and artificially inflating benchmark scores.
- **MinHash**: A hashing technique used for fuzzy deduplication of near-duplicate web documents.
- **Scaling law**: An empirical power-law formula linking in-distribution test loss to parameters, tokens, and compute.
- **Compute-optimal scaling**: Growing both parameter count and training tokens as $C^{0.5}$, roughly $20$ tokens per parameter.
- **Under-trained model**: A model too large for its compute budget, leaving it with too few training tokens.
- **C4**: The Colossal Clean Crawled Corpus built for T5 using rule-based filters on Common Crawl.
- **PII removal**: Redacting Personally Identifiable Information such as addresses, phone numbers, or tax IDs from text.
- **Sequential retention**: The surviving fraction after chained filters, found by multiplying $(1 - d_i)$ across stages.
