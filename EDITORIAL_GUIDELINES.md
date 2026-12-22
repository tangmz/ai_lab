# AI Engineering Lab editorial guidelines

**Version 1.1 · Updated 22 December 2026 · Ming Ze Tang**

[Curriculum](CURRICULUM.md) · [Website](https://www.mingzetang.dev/lab) · [Python repository](https://github.com/tangmz/ai_lab)

These two documents belong at the root of both repositories. Copy them verbatim. When a policy or curriculum decision changes, update the version and date in both copies. Keep experimental results in the lesson directories.

## Who we write for

Write for a developer who can read Python and wants to understand why a system behaved as it did. Give a beginner a concrete example to follow and an experienced engineer enough detail to challenge the design. Every lesson should help readers explain a mechanism, reproduce it and decide when to use it.

## GitHub first, article second

| Stage | Owner | Output |
|---|---|---|
| 1. Choose the question | Website session and Ming Ze | Lesson ID, audience, question and learning objectives |
| 2. Design the experiment | Website session | Hypothesis, data, baselines, metrics, controls and limitations |
| 3. Implement | ai_lab session | Python, notebook, data loader and tests |
| 4. Validate | ai_lab session | Clean execution, reference checks, measured outcomes and failures |
| 5. Publish materials | ai_lab session | Reviewed commit, source and notebook URLs, scores and reproduction instructions |
| 6. Verify independently | Website session | Check the public commit, rerun key calculations and reconcile differences |
| 7. Write | Website session | Standalone article grounded in the observed results |
| 8. Make it interactive | Website session | A working experiment using the same examples and numerical conventions |
| 9. Review | Website session | Technical, editorial, accessibility and responsive checks |
| 10. Release | Website session | Live article, working links, module navigation and sitemap |

Follow the publication permissions given for each repository. Never assume a push has deployed successfully. Report the commit and the live checks separately. Aim for two substantial lessons a month and allow more time for experiments that need it.

## What a lesson contains

- Open with one question a reader can test. Show the input and ask for a prediction before revealing the answer.
- Give the intuitive explanation first. Define symbols, units, assumptions and edge cases. Work through at least one numerical example with enough precision to reproduce it.
- Explain how the code implements the maths. Show the essential lines inline and make the complete implementation available. Compare with an established library where useful.
- Explain at least one failure case, a decision the reader could make differently and the evidence that would change that decision.
- Close with a small experiment the reader can run. Link the source, notebook, prior work and primary references where they are relevant.

For example, a query expansion can move a shop from fourth to second. Compare the expanded query with the category word alone before attributing the change to an understanding of the drink. State which observations the experiment supports.

## Evidence and reproducibility

Use public, independently created or authorised data. Label fictional examples and illustrative judgements. Protect confidential employer work and personal information. Check dataset redistribution terms before committing data. Keep credentials, caches, downloaded model weights and private records out of Git.

Use `<module_slug>/<lesson_slug>/` in ai_lab. Include a README, importable Python implementation, executed notebook, tests and dependency instructions. Add a small machine-readable results file or fixture when the website consumes numerical results. Include a Colab link where it runs. Keep downloads self-contained or document every required file.

Record dataset version, split, source, query and document IDs, preprocessing, model revision, parameters, random seeds, dependency versions and execution environment where relevant. Explain tie-breaking, exclusions, missing judgements and metric denominators. Preserve full precision in results and round only for display. Distinguish exploratory examples from held-out evaluation. Never tune against a test split and report it as independent evidence.

Run the notebook from a fresh kernel. Check hand calculations, edge cases and agreement with a trusted independent implementation. Explain tolerances. Record failures, disagreements and uncertainty. Never invent a result or change a reference fixture merely to make a test pass. Claims about significance require a defined comparison and appropriate uncertainty analysis.

For handoff, provide the commit SHA, verified URLs, commands, test counts, environment, evidence files, findings and limits. If execution is blocked, identify exactly which outputs remain unverified. Keep the website article on hold until supporting evidence is available.

## Make the evidence readable

- Begin with a search a reader can reason about. Give the actual input, name the result and explain why moving it matters before introducing a metric. Carry that example through the calculation, interaction and reproducible code.
- Introduce the dataset in everyday language. For SciFact a query is a claim to check, a document is a paper represented by its title and abstract, and a relevance judgement links a paper to a claim. Evidence can support or challenge a claim. Unjudged results receive no credit under this scoring convention. Their usefulness is unknown.
- Lead with claim text and real paper titles in prose, controls, tables and figures. Place catalogue IDs in expandable source details or reproduction instructions. Explain how IDs differ from one-based ranks. Never ask readers to remember an ID to follow an example.
- Join rankings by stable string ID to a verified, versioned catalogue. Verify the archive checksum, split, query text, judged pairs and all referenced IDs. Preserve source wording in the catalogue. Label paraphrases, excerpts and fictional examples. Link attribution and redistribution terms.
- Let readers inspect an abstract on demand, trace the same paper across methods and distinguish a missing rank from an unjudged result. Provide an accessible text alternative for each visual encoding, usable controls on narrow screens and a recovery path for failed data loads.

## Voice and presentation

Use British English and concrete language. Use first person for work the author can substantiate. Avoid invented anecdotes, marketing copy, formulaic openings, inflated claims and conclusions that repeat the introduction. Cite original research, official datasets and model cards near the relevant claims.

Keep the portfolio typography, narrow reading column and restrained colours. Use KaTeX for equations and the shared highlighted Python component with a copy action. Keep unhighlighted names and punctuation legible. Allow long code to scroll inside its block.

Make every figure answer a question. Label axes, units and assumptions. Provide the numbers in text or a table. Explain projections, normalisation and precomputed values. Give readers a way to reset a modified experiment. Provide keyboard and touch controls for any drag action. Never rely on colour alone.

Avoid reading progress bars, completion badges, decorative gradients, dashboard cards, ornamental animation and filler illustrations. Show only published modules and articles in navigation. Add previous and next links when their destinations exist.

## Website release checklist

- [ ] Check the article against the public Python revision and reproduce the main result. Match the notebook, downloads, browser output and displayed precision.
- [ ] Verify headings, maths, code contrast, copy buttons, keyboard controls, narrow screens, desktop layout and browser console.
- [ ] Use `SiteLink` for references, anchors and downloads. External web links open in a new tab with a single subtle ↗ and an accessible notice. Internal routes use Next.js Link in the same tab. Preserve direct downloads and email behaviour.
- [ ] Provide a stable URL under `https://www.mingzetang.dev/lab/`, unique title, description, canonical URL, author, structured article data and suitable sharing preview. Keep the explanation available in server-rendered HTML.
- [ ] Check the Lab index, module page, adjacent lessons, GitHub README, sitemap and robots rules. Avoid dangling links while the two releases are staged.
- [ ] Run lint, the production build and the relevant numerical tests. Inspect the intended diff before publishing. After deployment, check the actual article, external links and downloads. Report indexing only when independently confirmed.
