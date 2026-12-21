# aclarai-claimify

Claimify extracts candidate claims from raw text. It selects sentences, resolves
ambiguous references using nearby sentences, then separates atomic claims from
sentences that need more context. A candidate still needs evidence and review.

The [aclarai client](https://github.com/robbiemu/aclarai) imports chats and finds shared topics locally without Claimify. Existing Hindsight facts also bypass extraction. Installing this package starts no service, downloads no model
weights and makes no inference requests.

## Installation

For the 0.4.0 beta candidate, activate a fresh environment and use either command from the extracted client kit. The kit targets standard CPython 3.11–3.14 on supported macOS and Linux platforms. For standalone Python 3.9 or 3.10, use a separate wheelhouse with compatible dependencies.

```sh
# Local chat client with the optional extraction API
python -m pip install --no-index --find-links ./wheels 'aclarai[extraction]==0.4.0'

# Standalone completion pipeline
python -m pip install --no-index --find-links ./wheels 'aclarai-claimify==0.4.0'
```

For local development in this repository, `python -m pip install .` installs
the standalone package. It supports Python 3.9+ and requires Pydantic 2 and
PyYAML. Use Python 3.11+ for the coordinated client and the contracts adapter.

| Capability | Requirement |
| --- | --- |
| Injected completion pipeline | `aclarai-claimify==0.4.0` |
| Typed documents and evidence | `aclarai-claimify[contracts]==0.4.0` |
| Stateless components using a DSPy model | `aclarai-claimify[dspy]==0.4.0` |
| Training data, embeddings and prompt optimization | `aclarai-claimify[optimization]==0.4.0` |
| Running the source tree's LangGraph example | `aclarai-claimify[langgraph_example]==0.4.0` |

Extras can be combined, for example `aclarai-claimify[contracts,dspy]==0.4.0`.
The optimizer and example extras can pull in large, platform-specific packages.
The standard extraction profile uses the completion pipeline with injected
models. It does not include those extras.

## Try the pipeline without a model service

Each stage accepts an object with a `complete(prompt, **kwargs)` method returning
a JSON string. This fixture supplies fixed replies so the example runs offline.

```python
from aclarai_claimify.data_models import SentenceChunk
from aclarai_claimify.pipeline import ClaimifyPipeline


class LocalFixture:
    def __init__(self):
        self.replies = iter([
            '{"selected":true,"confidence":0.9}',
            '{"disambiguated_text":"Sensor A failed.","confidence":0.9}',
            '{"claim_candidates":[{"text":"Sensor A failed.","is_atomic":true,'
            '"is_self_contained":true,"is_verifiable":true,"confidence":0.9}]}',
        ])

    def complete(self, prompt, **kwargs):
        return next(self.replies)


model = LocalFixture()
options = dict(selection_llm=model, disambiguation_llm=model, decomposition_llm=model)
chunk = SentenceChunk(text="Sensor A failed.", source_id="trial", chunk_id="s1", sentence_index=0)
result, = ClaimifyPipeline(**options).process_sentences([chunk])
assert result.final_claims[0].text == "Sensor A failed."
```

For real extraction, supply your own authorized models. They can send text to third parties and incur charges. The three models may
differ. `ClaimifyConfig` controls preceding and following window sizes, confidence
thresholds, generation parameters and logging. The pipeline retains rejected
sentences, per-stage results and timing. Its service-compatible error fallbacks
can reject a sentence, reuse its original wording or produce zero candidates.

## Using aclarai contracts

The adapter targets API version 1 from `aclarai-contracts==0.4.0`. With the
contracts extra installed, continue the example using a fresh fixture.

```python
from aclarai_contracts import Document, Passage, Ref, Scope, Status
from aclarai_claimify.adapter import extract

scope = Scope("neo4j", "synthetic")
ref = Ref(scope, "trial", "raw", "r1")
doc = Document(ref, "paper", (Passage("trial", "r1", chunk.text, 0, len(chunk.text)),))
model = LocalFixture()
options = dict(selection_llm=model, disambiguation_llm=model, decomposition_llm=model)
answer = extract(doc, engine="completion", **options)
assert answer.status == Status.COMPLETE
assert answer.items[0].kind == "candidate"
assert answer.items[0].metadata["claimify"]["original"] == chunk.text
```

This example has no database connection. In the client, pass the same options
plus `"engine": "completion"` in the `extraction` dictionary of
`aclarai.raw.import_source` for authorized raw material. The host function requires a Neo4j scope and raises `ValueError` for other sources. Direct use of `extract` with Hindsight evidence returns `UNSUPPORTED` before any stage runs.

The adapter checks all passages before invoking a model. Each nonblank passage
must match the document revision. Its half-open span counts Python characters
and must fit inside the document span when supplied. Gaps are allowed. A path
may identify a section or file. The document reference supplies the source ID.
Callers remain responsible for checking the text against the original source.

When adapting completed states with `candidates(document, states)`, build them
from `chunks(document)` and keep the chunks in memory. Their source reference,
span, speaker and original text pin the input occurrence. Reusing a state from
a different occurrence or decomposing a different input returns `STALE`.
The lower-level `chunks` helper raises `ValueError` on an ineligible document.

Both engines require a valid stage reply for these chunks. Malformed, extra
or contradictory fields return `FAILED`. Decomposition must supply a
`claim_candidates` array (`claims`, `candidates` and `items` are accepted
aliases). Each entry needs text and boolean `is_atomic`, `is_self_contained`
and `is_verifiable` flags. Explicit selection rejection or an empty array
returns the original sentence with `COMPLETE`.

## Upgrading from 0.1

- Install the `dspy` extra for `SelectionComponent`, `DisambiguationComponent`,
  `DecompositionComponent` and the `process_*_with_components` helpers.
  Their top-level imports and the `ClaimifyState` object remain available.
  The adapter defaults to `engine="dspy"` for callers already passing DSPy
  models. A model may also require its provider-specific DSPy extra.
- The legacy `aclarai_shared.claimify` service facade preserves positional
  dataclasses, service YAML discovery, JSON response defaults and the
  graph-manager constructor. Standalone models retain Pydantic validation.
  Standalone `ClaimifyGraphIntegration().persist_claimify_results(results,
  graph_manager=manager)` requires explicit graph access to persist anything.
  Standalone outputs expose read-only `claim_id` and `sentence_id` aliases
  for graph managers. The serialized field remains `id`.
- Both prompt formats and both configuration files ship as package resources.
  `load_claimify_config(override_path="settings/config.yaml")` in
  `aclarai_claimify.config` merges overrides with the packaged settings.
  The standalone package uses no checkout-relative defaults.
- Restore a previously verified environment from its pinned wheels and integrity
  manifest to roll back. Keep generated datasets, custom settings and approved
  prompt artifacts separate from the environment.

## Optimizer

The `optimizer` command and `python -m aclarai_claimify.optimization` are
equivalent. Inspect schemas and command options locally.

```sh
optimizer schema --component selection
optimizer generate-dataset --help
optimizer compile --help
```

Run `optimizer init` in a new working directory to copy the two default YAML
files into `settings/`. It refuses an existing directory unless you explicitly
pass `--overwrite`, which replaces only the two named configuration files.

Install the `optimization` extra before compiling or generating data. These
operations can download model weights, send training material to configured
providers and incur charges. Use authorized inputs and runtime credential
references. Never pass credentials in command-line arguments.

- `generate-dataset` creates JSONL examples from raw text or a curated directory.
  It supports static or semantic context, limited concurrency, optional negative
  samples and coverage quotas. Review generated labels before training.
- `compile` takes a component, training set, student and teacher models, and
  output path. Use `--config` to override optimizer settings. Inspect saved
  artifacts using `aclarai_claimify.optimization.artifacts.load_artifact`.
- The release excludes the repository's historical example datasets and
  precomputed prompt JSON. No example is loaded automatically.

## Testing and attribution

From an unpacked source distribution, run the tests outside the source tree
with the package and pytest installed. Copy the tests to an empty temporary
directory and run `python -I -m pytest tests` there to exclude the source package.

For development with uv, the frozen optional contracts extra reads its exact
wheel from `.vendor/`. Copy `aclarai_contracts-0.4.0-py3-none-any.whl` from the
verified coordinated kit to that directory before `uv sync --frozen --extra contracts`.
The ordinary pip installation uses package requirements alone.
Tests for optional dependencies run when those packages are present. Model
calls use synthetic fixtures. The optimizer tests exercise dataset generation
and compilation without requesting a paid inference or downloading weights.

This independent implementation draws on the Claimify research credited in
[NOTICE](NOTICE). The package includes work from the aclarai service and is
distributed under GNU LGPL version 3. See [LICENSE](LICENSE) and
[COPYING](COPYING).
