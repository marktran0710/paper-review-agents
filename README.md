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
