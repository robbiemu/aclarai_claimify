# Warnings in optional development environments

The [completion pipeline](README.md#try-the-pipeline-without-a-model-service) uses Pydantic and PyYAML. The following historical warnings concern optional optimization or example dependencies. Neither dependency is required for the default aclarai chat workflow.

- FAISS CPU 1.12.0 produced deprecation warnings for the generated SWIG types `SwigPyPacked`, `SwigPyObject` and `swigvarlink`. The [pytest configuration](pyproject.toml) filters these three messages during tests. Inspect the warnings independently when changing the bindings or Python version.
- LiteLLM 1.76.1 reported `There is no current event loop` during client cleanup in earlier experiments. If it recurs, check the installed versions, event loop lifetime and cleanup before trusting a run. Review any tracing and network configuration before processing private examples.

Record a minimal synthetic reproduction and the exact optional extras when reporting a new warning. Omit private samples, prompts and provider settings.
