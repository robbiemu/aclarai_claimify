# Stateless Claimify components

Install the `dspy` extra for this interface. Each stage accepts a `ClaimifyState`
and returns the next state. The selection decision controls whether later
stages run. The state retains intermediate results and processing errors.

```python
from aclarai_claimify import (
    DecompositionComponent,
    DisambiguationComponent,
    SelectionComponent,
    process_sentence_with_components,
)


def process(context, model):
    return process_sentence_with_components(
        context,
        SelectionComponent(llm=model),
        DisambiguationComponent(llm=model),
        DecompositionComponent(llm=model),
    )
```

Supply a `ClaimifyContext` and an authorized DSPy model. Check `state.errors`
before consuming `state.final_claims` and `state.final_sentences`. See the
[package guide](../../README.md) for the lightweight completion API and the
optional contracts adapter.
