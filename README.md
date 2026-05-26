# Paper Review Agents

From-scratch implementation of a multi-agent academic paper review workflow.

```mermaid
flowchart LR
  subgraph Entry["Entry Points"]
    UI["Web UI<br/>Paste or upload paper"]
    CLI["CLI<br/>paper-review"]
  end

  subgraph Intake["PaperQA Agent"]
    Doc["Document Reader<br/>PDF / TXT / Markdown"]
    Chunk["Chunker<br/>page-aware chunks"]
    Index["Lexical Evidence Index<br/>TF-IDF retrieval"]
  end

  subgraph Review["Reviewer Layer"]
    Heuristic["Heuristic Reviewer<br/>offline default"]
    OpenReviewer["OpenReviewer Adapter<br/>maxidl/Llama-OpenReviewer-8B"]
    DREAM["DREAM Assessment<br/>agentic metrics + domain-retrieved framework"]
  end

  subgraph Verify["Verification Agent"]
    Claims["Tracked Claims"]
    Evidence["Evidence Retrieval<br/>chunk ids + support score"]
    Adjust["Decision Adjustment"]
  end

  Output["Final Output<br/>decision, confidence, strengths,<br/>weaknesses, questions, evidence trace"]

  UI --> Doc
  CLI --> Doc
  Doc --> Chunk --> Index
  Index --> Heuristic
  Index --> OpenReviewer
  Heuristic --> DREAM
  OpenReviewer --> DREAM
  DREAM --> Claims --> Evidence --> Adjust --> Output
  Index --> Evidence
```

This starter is intentionally local and dependency-light. It can review `.txt` and `.md` files immediately. PDF extraction is supported when `pypdf` is installed.

## Runtime Sequence

```mermaid
sequenceDiagram
  participant User
  participant UI as Web UI / CLI
  participant PQA as PaperQA Agent
  participant REV as Reviewer Agent
  participant DREAM as DREAM Metrics
  participant VER as Verification Agent

  User->>UI: Submit paper
  UI->>PQA: Read, parse, chunk
  PQA->>PQA: Build lexical index
  PQA->>REV: Paper text + evidence index
  REV->>DREAM: Score writing, coverage, reasoning, factuality, citations, domain evidence
  DREAM-->>REV: Metric dimensions + findings
  REV->>VER: Draft review + tracked claims
  VER->>PQA: Retrieve supporting chunks
  VER-->>UI: Final decision + evidence trace
  UI-->>User: Render overview, DREAM metrics, markdown
```

## Reviewer Agent DREAM Implementation

The default `ReviewerAgent` is implemented in `src/paper_review_agents/agents.py`.
It is deterministic and offline: DREAM-style metrics are approximated with
section detection, lexical retrieval scores, source/citation signals, and
paper-specific evidence checks.

```mermaid
flowchart TD
  Input["PaperQAResult<br/>document + chunks + index"]
  Sections["Section Detection<br/>abstract, introduction, method,<br/>experiments, related work,<br/>limitations, reproducibility"]
  Retrieval["Lexical Evidence Search<br/>TF-IDF top-k chunk retrieval"]

  subgraph DREAM["DREAM Assessment Builder"]
    Static["Static Metrics"]
    Adaptive["Adaptive Metrics"]
    Local["Domain-Retrieved DREAM Additions"]

    Static --> WQ["Writing Quality<br/>organization + fluency proxy"]
    Static --> FACT["Factuality<br/>supported / partial / unverifiable probes"]
    Static --> CITE["Citation Integrity<br/>citation markers + references"]
    Static --> AUTH["Domain Authoritativeness<br/>DOI, arXiv, conference, dataset,<br/>GitHub, blog/source signals"]

    Adaptive --> KIC["Key-Information Coverage<br/>problem, method, evaluation,<br/>related work, limits, reproducibility"]
    Adaptive --> RQ["Reasoning Quality<br/>method-to-claim chain,<br/>evidence, caveats, comparison"]

    Local --> DRE["Domain-Retrieved Evidence<br/>coarse keyphrase match + fine<br/>title/abstract-style alignment"]
    Local --> RMC["RMC Multi-Agent Coverage<br/>Summary, Readability, Methodology,<br/>Contribution, Final Judgment roles"]
    Local --> RM["Reflective Memory Readiness<br/>limitations, ablation, robustness,<br/>baseline, reproducibility cues"]
    Local --> SDR["Standardized Decision Readiness<br/>Summary, Strengths, Weaknesses,<br/>Questions, scores, decision basis"]
  end

  Scores["Average DREAM Score"]
  Structural["Structural Review Score<br/>section coverage + chunk count<br/>minus weakness penalties"]
  Blend["Blended Score<br/>0.65 structural + 0.35 DREAM"]
  Draft["ReviewDraft<br/>summary, strengths, weaknesses,<br/>questions, preliminary decision,<br/>support claims, DREAM dimensions"]

  Input --> Sections
  Input --> Retrieval
  Sections --> DREAM
  Retrieval --> DREAM
  DREAM --> Scores
  Sections --> Structural
  Scores --> Blend
  Structural --> Blend
  Blend --> Draft
  DREAM --> Draft
```

```mermaid
sequenceDiagram
  participant REV as ReviewerAgent.run
  participant SEC as _section_hits
  participant IDX as LexicalIndex.search
  participant DREAM as _dream_assessment
  participant DRAFT as ReviewDraft

  REV->>SEC: Count academic section signals
  REV->>DREAM: Build 10 DreamDimension objects
  loop Each DREAM dimension
    DREAM->>IDX: Retrieve supporting chunks for targeted queries
    IDX-->>DREAM: chunk ids + similarity scores
    DREAM->>DREAM: Compute score + findings
  end
  DREAM-->>REV: metric list
  REV->>REV: Generate strengths, weaknesses, questions
  REV->>REV: Blend structural score with average DREAM score
  REV->>REV: Map score to Reject / Weak Reject / Borderline / Weak Accept / Accept
  REV->>DRAFT: Return draft + support claims for verification
```

The ten DREAM dimensions currently emitted in the UI are:

- `Writing Quality`
- `Key-Information Coverage`
- `Reasoning Quality`
- `Factuality`
- `Citation Integrity`
- `Domain Authoritativeness`
- `Domain-Retrieved Evidence`
- `RMC Multi-Agent Coverage`
- `Reflective Memory Readiness`
- `Standardized Decision Readiness`

### Reviewer Agent Data Contract

`ReviewerAgent.run(paper, lexical_index)` returns a `ReviewDraft`. The draft is
the handoff object consumed by the `VerificationAgent`.

```mermaid
classDiagram
  class ReviewDraft {
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    questions: list[str]
    preliminary_decision: str
    confidence: float
    support_claims: list[str]
    dream_assessment: list[DreamDimension]
  }

  class DreamDimension {
    name: str
    score: float
    findings: list[str]
    evidence_chunk_ids: list[str]
  }

  ReviewDraft "1" --> "*" DreamDimension
```

The important design choice is that DREAM does not replace the ordinary review.
It becomes structured evidence inside the review draft:

- `summary` explains the paper and reports the blended structural/DREAM score.
- `strengths`, `weaknesses`, and `questions` are generated from section hits and
  DREAM dimension thresholds.
- `preliminary_decision` is produced before verification.
- `support_claims` selects review claims that must be checked by the
  `VerificationAgent`.
- `dream_assessment` carries the metric cards rendered in the UI.

### DREAM Dimension Mapping

| Dimension | Function | Main Signals | Evidence Source |
|---|---|---|---|
| `Writing Quality` | `_writing_quality_dimension` | Expected section order, paragraph count, organization/fluency proxy | Query: `abstract introduction method experiments` |
| `Key-Information Coverage` | `_key_information_coverage_dimension` | Problem, method, evaluation, related work, limitations, reproducibility, freshness | Multiple topic queries over the lexical index |
| `Reasoning Quality` | `_reasoning_quality_dimension` | Method-to-claim chain, empirical validation, caveats, comparison against prior work | Method/results/limitations retrieval probes |
| `Factuality` | `_factuality_dimension` | Supported, partial, or unverifiable core review areas | Best chunk scores for problem/method/evaluation/limitations queries |
| `Citation Integrity` | `_citation_integrity_dimension` | Citation markers, `References`/`Bibliography`, URL/attribution signals | Reference/citation retrieval probes |
| `Domain Authoritativeness` | `_domain_authoritativeness_dimension` | DOI, arXiv, conference, journal, university, dataset, GitHub, blog/social source signals | Source-domain retrieval probes |
| `Domain-Retrieved Evidence` | `_domain_retrieved_evidence_dimension` | Coarse topic/domain hits plus fine title/abstract-style alignment | Two-stage retrieval proxy over topic and abstract/method queries |
| `RMC Multi-Agent Coverage` | `_rmc_multi_agent_dimension` | Summary, Readability, Methodology, Contribution, Final Judgment role coverage | Role-specific retrieval probes |
| `Reflective Memory Readiness` | `_reflective_memory_readiness_dimension` | Limitation, ablation, robustness, failure, bias, baseline, control, reproducibility cues | Memory-cue retrieval probes |
| `Standardized Decision Readiness` | `_standardized_decision_readiness_dimension` | Summary, strengths, weaknesses, questions, numeric score basis, decision basis | Standardized-review-field retrieval probes |

### Scoring And Decision Rules

The reviewer computes two scores:

```text
structural_score = section coverage + chunk-count signal - weakness penalties
dream_score = average(score for each DreamDimension)
blended_score = (0.65 * structural_score) + (0.35 * dream_score)
```

The blended score maps to a preliminary decision:

| Score Range | Decision |
|---|---|
| `>= 0.78` | `Accept` |
| `>= 0.62` | `Weak Accept` |
| `>= 0.48` | `Borderline` |
| `>= 0.34` | `Weak Reject` |
| `< 0.34` | `Reject` |

Confidence is intentionally conservative. It is based on distance from the
borderline region, then verification can lower it when unsupported claims are
found.

### DREAM To Verification Handoff

```mermaid
flowchart LR
  Draft["ReviewDraft"]
  Strengths["strengths[:4]"]
  Weaknesses["weaknesses[:4]"]
  Findings["paper-specific DREAM findings"]
  Claims["support_claims"]
  Search["LexicalIndex.search<br/>top 3 chunks"]
  Support["supported if best score >= 0.08"]
  Downgrade["downgrade decision<br/>when 2+ claims unsupported"]

  Draft --> Strengths --> Claims
  Draft --> Weaknesses --> Claims
  Draft --> Findings --> Claims
  Claims --> Search --> Support --> Downgrade
```

The verifier does not blindly trust the review draft. It retrieves evidence for
each tracked claim, stores supporting chunk ids, marks unsupported claims, and
downgrades the preliminary decision if the draft overstates what the paper
supports.

### Technical Basis and Citations

The implementation is not a verbatim reproduction of any paper. It is an
offline, dependency-light engineering approximation of ideas from the following
sources:

| Implemented Area | Source Basis | How It Is Used Here |
|---|---|---|
| DREAM agentic evaluation framing | Ben Avraham et al., 2026, **DREAM: Deep Research Evaluation with Agentic Metrics**. The paper introduces capability parity, query-agnostic metrics, adaptive metrics, grounded verification, temporally aware coverage, and reasoning probes. | This project approximates those ideas with deterministic local signals: `Writing Quality`, `Key-Information Coverage`, `Reasoning Quality`, `Factuality`, `Citation Integrity`, and `Domain Authoritativeness`. |
| Domain-retrieved evidence and multi-agent review workflow | Local course paper: `D:/hautran/NCU Courses/Agentic AI/875_DREAM_Domain_Retrieved_Evi(1).pdf`, **DREAM: Domain-Retrieved Evidence and Multi-Agent Reasoning for Structured Paper Evaluation**. The paper describes keyphrase extraction, two-stage retrieval, RAG, Summary/Readability/Methodology/Contribution agents, Final Judgment aggregation, reflective memory, and SEA-style standardization. | This project implements proxy dimensions: `Domain-Retrieved Evidence`, `RMC Multi-Agent Coverage`, `Reflective Memory Readiness`, and `Standardized Decision Readiness`. |
| OpenReviewer backend | Idahl and Ahmadi, 2025, **OpenReviewer: A Specialized Large Language Model for Generating Critical Scientific Paper Reviews**, plus the `maxidl/openreviewer` repository and `maxidl/Llama-OpenReviewer-8B` model card. | This project exposes an optional `--reviewer openreviewer` adapter that can call an OpenAI-compatible server or local Transformers backend for `maxidl/Llama-OpenReviewer-8B`. |
| Evidence tracing and verification | Inspired by DREAM's grounded verification principle and the local DREAM paper's emphasis on RAG-supported review traceability. | This project retrieves top chunks from the lexical index for each tracked claim and downgrades decisions when multiple claims are unsupported. |

Formula note: the exact weights in this repository are local implementation
choices, not paper-reported formulas:

```text
blended_score = (0.65 * structural_score) + (0.35 * average_dream_score)
verification_support_threshold = 0.08 lexical similarity
downgrade_rule = downgrade preliminary decision when 2+ tracked claims are unsupported
```

References:

- Elad Ben Avraham et al. 2026. [DREAM: Deep Research Evaluation with Agentic Metrics](https://arxiv.org/abs/2602.18940). arXiv:2602.18940.
- Anonymous ACL submission. `875_DREAM_Domain_Retrieved_Evi(1).pdf`. **DREAM: Domain-Retrieved Evidence and Multi-Agent Reasoning for Structured Paper Evaluation**. Local file supplied for this project.
- Maximilian Idahl and Zahra Ahmadi. 2025. [OpenReviewer: A Specialized Large Language Model for Generating Critical Scientific Paper Reviews](https://aclanthology.org/2025.naacl-demo.44/). NAACL System Demonstrations.
- `maxidl/openreviewer` GitHub repository: [https://github.com/maxidl/openreviewer](https://github.com/maxidl/openreviewer).
- `maxidl/Llama-OpenReviewer-8B` model card: [https://huggingface.co/maxidl/Llama-OpenReviewer-8B](https://huggingface.co/maxidl/Llama-OpenReviewer-8B).

## Quick Start

```powershell
python -m paper_review_agents.cli examples/sample_paper.txt --format markdown
```

If you install the package in editable mode:

```powershell
pip install -e .
paper-review examples/sample_paper.txt --format markdown
```

For PDFs:

```powershell
pip install -e ".[pdf]"
paper-review path\to\paper.pdf
```

## Web UI

```powershell
$env:PYTHONPATH='src'
python -m paper_review_agents.ui_server --port 8765
```

Then open `http://127.0.0.1:8765`.

## OpenReviewer Backend

The default reviewer is deterministic and offline. To use
`maxidl/Llama-OpenReviewer-8B`, serve the model with an OpenAI-compatible server
such as vLLM or SGLang, then pass the endpoint:

```powershell
paper-review examples/sample_paper.txt --reviewer openreviewer --openreviewer-endpoint http://localhost:8000
```

You can also let the adapter try local Transformers loading:

```powershell
pip install -e ".[openreviewer]"
paper-review examples/sample_paper.txt --reviewer openreviewer
```

The local path downloads and loads an 8B model, so it needs substantial disk,
memory, and GPU resources.

To run the real-model integration test against a served endpoint:

```powershell
$env:OPENREVIEWER_ENDPOINT='http://localhost:8000'
$env:PYTHONPATH='src'
python -m unittest tests.test_openreviewer_integration
```

## Project Layout

- `src/paper_review_agents/document.py`: reads text/Markdown/PDF documents.
- `src/paper_review_agents/chunking.py`: splits documents into searchable chunks.
- `src/paper_review_agents/index.py`: builds a simple lexical evidence index.
- `src/paper_review_agents/agents.py`: implements the PaperQA, Reviewer, and Verification agents.
- `src/paper_review_agents/pipeline.py`: wires the full flow together.
- `src/paper_review_agents/prompts.py`: prompt templates for future LLM-backed agents.
- `tests/`: focused tests for the end-to-end behavior.

## Current Behavior

The reviewer uses deterministic heuristics so the system runs offline:

- Detects common academic sections.
- Applies DREAM: Deep Research Evaluation with Agentic Metrics.
- Scores static metrics: Writing Quality, Factuality, Citation Integrity, and
  Domain Authoritativeness.
- Scores adaptive metrics: Key-Information Coverage and Reasoning Quality.
- Uses local retrieval as the offline stand-in for DREAM's tool-calling,
  capability-parity evaluator.
- Adds the local paper's domain-retrieved evidence framework:
  two-stage retrieval signals, Summary/Readability/Methodology/Contribution
  multi-agent coverage, reflective-memory readiness, and standardized
  decision-readiness.
- Scores evidence for problem framing, methodology, experiments, novelty, limitations, and reproducibility.
- Generates strengths, weaknesses, reviewer questions, and a preliminary decision.
- Runs verification against retrieved chunks and downgrades unsupported claims.

The prompts are included so you can swap the heuristic reviewer with an LLM while keeping the same pipeline contract.

## Example Output

```markdown
# Review Decision

Decision: Weak Accept
Confidence: 0.72

## Summary
...

## Strengths
...

## Weaknesses
...

## Evidence Trace
...
```
