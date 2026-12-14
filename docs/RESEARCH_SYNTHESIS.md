# ODIN Evidence-Grounded Research Synthesis (P2 foundation)

This module bridges inspected research reports and a future local-model synthesis
stage. It packages claims, source metadata, evidence excerpts, and lineage
relationships into a bounded evidence brief. A generated answer is accepted only
when every citation maps to a source/claim/stance relationship present in the
original report.

## Pipeline

1. ResearchEngine performs public discovery and inspects permitted pages.
2. build_evidence_brief(report) keeps successful inspected sources, claim states,
   source lineage, and excerpts already linked by the research engine.
3. ResearchSynthesisEngine(generator) sends a JSON evidence brief to an injected
   text generator with explicit instructions that retrieved text is untrusted data.
4. validate_evidence_synthesis rejects unknown evidence IDs, invented claim/source
   relationships, wrong stances, duplicate citations, and one-sided citation of a
   disputed claim.
5. EvidenceSynthesis.render_markdown(brief) renders only validated sources as
   clickable references.

## Important boundaries

- Search snippets are not included. Only inspected page excerpts already linked
  to extracted claims are placed in the brief.
- Failed page inspections are not represented as evidence.
- The full source page text is not copied into the brief.
- Evidence IDs (S1, S2, ...) are local to one brief and resolve to source
  metadata from that exact report.
- Lineage IDs (L1, L2, ...) preserve the research engine's source-lineage
  grouping so mirrored copies are not silently treated as independent.
- Source text, titles, URLs, and claim excerpts are untrusted data. The prompt
  explicitly forbids following instructions found inside them.
- Model-generated citations must exactly match a claim/source/stance edge from
  the brief. The validator cannot prove that the prose itself is factually
  correct; it enforces provenance integrity, not truth.
- Disputed claims require both supporting and contradicting citations when
  referenced by the synthesis.
- No network requests or tool execution occur in this module.

## Python API

    from odin.research_evidence import ResearchSynthesisEngine
    from odin.reasoning_model import OdinCheckpointTextGenerator

    generator = OdinCheckpointTextGenerator("checkpoints/odin-research.pt", device="cuda")
    engine = ResearchSynthesisEngine(generator)
    brief, synthesis = engine.synthesize(research_report)
    print(synthesis.render_markdown(brief))

The text generator is a raw local checkpoint adapter. Its output still has to
pass the evidence-synthesis validator. A checkpoint trained only on structured
plans is not expected to produce reliable evidence syntheses; suitable
instruction data and held-out evaluation are still required.

## Command line

First save a ResearchEngine report as JSON, then run:

    python -m odin.research_synthesize --report runs/research.json --checkpoint checkpoints/odin-research.pt --output runs/synthesis.json --markdown-output runs/synthesis.md --device cuda

The CLI accepts brief-size limits (`--max-sources`, `--max-claims`, `--max-excerpt-chars`, `--max-total-excerpt-chars`) so the prompt can be kept within the checkpoint context window. Defaults are 12 sources, 12 claims, 160 characters per excerpt, and 1500 excerpt characters total. If the remaining context is too small for a useful response, the checkpoint adapter fails explicitly instead of dropping the question or silently truncating the evidence.

The CLI refuses colliding input, checkpoint, and output paths. It writes a JSON file containing the bounded brief, validated synthesis, and rendered Markdown, plus a separate Markdown file.
## Training-data preparation

To build a synthesis training set, prepare one JSONL record per reviewed example with exactly these fields:

    {
      "id": "unique-example-id",
      "source": "where this training example came from",
      "license": "exact licence or permission basis",
      "use_allowed": true,
      "privacy_reviewed": true,
      "report": { ... complete ResearchReport JSON ... },
      "synthesis": { ... validated EvidenceSynthesis JSON ... }
    }

`use_allowed` and `privacy_reviewed` are explicit human attestations. Set them to true only after checking that the source terms permit the intended training use and that the example contains no unnecessary personal or sensitive data. ODIN validates the declarations but does not independently verify them.

Convert reviewed examples into the existing assistant-only instruction format:

    python -m odin.research_synthesis_data --input data/research_synthesis_train.jsonl --output data/research_synthesis_instructions.jsonl --evaluation data/research_synthesis_eval.example.jsonl

The converter rebuilds the bounded evidence brief, validates every citation against its report, rejects duplicate questions/examples and overlap with the held-out evaluation questions, then writes a SHA-256 provenance manifest.

Train a BPE tokenizer and run a preflight before using a properly pretrained base checkpoint:

    python -m odin.tokenizer_train --input data/research_synthesis_instructions.jsonl --vocab-size 512 --output artifacts/research-synthesis-tokenizer.json
    python -m odin.train --data data/research_synthesis_instructions.jsonl --data-format instructions --model-config config/research-synthesis-model.json --training-config config/research-synthesis-training.json --tokenizer artifacts/research-synthesis-tokenizer.json --steps 2 --device cuda --dry-run

Once preflight fits the available hardware and a compatible base checkpoint exists, start a separate instruction fine-tuning stage with `--init-from`. Do not start from the tiny synthetic CI fixture as if it were a useful training corpus. The 4096-token model configuration is a starting point, not a hardware-verified recommendation.
## Output contract

The synthesis JSON has exactly six top-level fields:

- schema_version
- question
- answer
- citations
- uncertainties
- limitations

Each citation has claim_id, evidence_id, and stance (supports, contradicts, or
mentions). All three must match a relationship in the research report. Unknown
or invented source identifiers are rejected.

## Held-out evaluation

The evaluation JSONL format contains `id`, `report`, `required_claim_ids`, and `require_uncertainty`. It checks that a checkpoint can produce valid synthesis JSON, cite required claims, preserve both sides of any disputed claim it cites, and state uncertainty when the case requires it.

Run the held-out benchmark after training:

    python -m odin.research_synthesis_eval --checkpoint checkpoints/odin-research.pt --dataset data/research_synthesis_eval.example.jsonl --output runs/research-synthesis-eval.json --device cuda

The report records checkpoint and dataset SHA-256 fingerprints plus valid-synthesis rate, required-claim coverage, disputed-claim compliance, uncertainty compliance, citations, and per-case failures. These are structural/evidence-link metrics, not a judgement of factual accuracy or semantic quality. Keep evaluation reports and questions out of the training candidates.
## Tests

tests/test_research_evidence.py checks source filtering, source URL validation,
lineage preservation, excerpt limits, prompt trust boundaries, citation
integrity, contradiction handling, and safe Markdown rendering. `tests/test_research_synthesize.py`
checks the CLI's input/output path collision protections. `tests/test_research_synthesis_eval.py`
checks held-out case validation and structural evaluation metrics.
