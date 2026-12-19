"""Packaged claim extraction prompts."""

import re
from functools import lru_cache
from importlib.resources import files

import yaml


@lru_cache(maxsize=3)
def _template(stage: str) -> str:
    if stage not in {"selection", "disambiguation", "decomposition"}:
        raise ValueError(f"Unknown stage {stage}")
    path = files(__name__).joinpath("legacy").joinpath(f"claimify_{stage}.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    # Preserve the compact completion prompts of the original service.
    lines = (data["system_message"] + data["prompt_template"]).splitlines()
    return "\n".join(line.rstrip() for line in lines if line.strip())


def completion_prompt(stage: str, **values: str) -> str:
    """Expand only named template slots once, leaving JSON and input braces intact."""
    return re.sub(
        r"\{(target_sentence|context_text|disambiguated_text)\}",
        lambda match: values[match[1]],
        _template(stage),
    )
