# Large Language Models end-term prep

A dark, client-side study site for the IITM BS Large Language Models end term. It is for someone who has not studied and has little time.

**Open it:** https://manyakaistha.github.io/llm-endterm/

- **Lessons**, ordered by marks in recent end terms, with the newest papers counting most. Each one teaches the prerequisites first, then works through real questions. Topics are labelled Must know, Should know or If time allows.
- **Practice**, using only real past-paper questions. Take a 50-mark mock mixed like recent papers, drill one topic, sit a whole paper, or redo what you got wrong.
- **Past papers**, to search and filter by topic, paper and type.
- **Ask AI**, which opens your question and its solution as a prompt in the AI chat you use.

Progress stays in your browser. There is no account or server.

## Where the questions come from

`data/bank.json` holds 340 questions from 21 papers: every usable question from 11 end terms, and the quiz questions that help with end-term topics. Answers are the official answer keys. The worked solutions are AI-written. Each was first solved without the key, then compared with it.

Some official keys look wrong or depend on something the question leaves out. `data/flags.json` lists each one. The site explains the problem next to the question. Where another answer can be defended, the site accepts both and keeps the question out of mocks and drills.

Two source files had gaps. The May 2026 morning file was a copy of the January 2026 paper, so that paper is missing. The September 2024 afternoon file stops early, so it has 48 marks.

The May 2026 afternoon paper is kept out of lessons, mocks and drills until you attempt it, so you can use it as a final test.

## Work on it

```sh
npm ci
npm run build            # writes _site/
npm test                 # marking and mock-paper rules
npm run check            # links, anchors, images and maths in the built site
npm run e2e              # drives installed Google Chrome through the whole site
```

| Path | What it is |
| :-- | :-- |
| `content/` | Home page, formula sheet and lessons, in Markdown |
| `data/` | Question bank, topic labels, routing and answer-key notes |
| `site-assets/` | Browser code, styles and question figures |
| `scripts/` | Build and checks. The `.py` scripts made the bank from the original PDFs, which are not in this repository |

Pushing to `main` publishes the site.
