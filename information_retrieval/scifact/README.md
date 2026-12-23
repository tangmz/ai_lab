# SciFact catalogue · version 1

A claim is the search input. A paper consists of its original title and abstract. A judgement links the two, whether the paper supports or challenges the claim. An unjudged result has unknown usefulness. Catalogue IDs are stable strings. Rank is a one-based position that changes with the method.

[Claims and judged IDs](v1/claims.json) · [Titles](v1/titles.json) · [Paper index](v1/index.json) · [SHA-256 manifest](v1/manifest.json)

From the repository root run `python -m information_retrieval.scifact.catalogue`. This reads the [BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) into the temporary directory or uses a local ZIP specified by SCIFACT. It verifies the archive digest, 5,183 papers, 300 test claims, 339 positive pairs, all 300,000 source ranking positions, explorer text, judged IDs and standard fusion metrics.

The 52 abstract shards are generated locally under v1/papers and excluded from Git. For a website build, run the generator and serve v1 including those files, checking the manifest. Render titles immediately from titles.json. Only when a reader asks for an abstract, fetch index[paperID] relative to v1 and display shard[paperID].abstract. Keep the title visible and offer retry on a failed fetch. Avoid assigning a zero rank to a missing paper.

Example joins for reproduction

- Claim 1280 → paper 4387784, *Structure of the proton-gated urea channel from the gastric pathogen Helicobacter pylori*.
- Claim 1024 → paper 5373138, *3D Chromosome Regulatory Landscape of Human Pluripotent Cells.*

[Wadden et al., SciFact](https://aclanthology.org/2020.emnlp-main.609/) via [Thakur et al., BEIR](https://arxiv.org/abs/2104.08663). [Dataset card](https://huggingface.co/datasets/BeIR/scifact) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This adaptation reorganises the original text by ID and selects the test claims. Preserve attribution, indicate changes and retain share-alike terms. The repository MIT licence applies to code.
