"""Generation-time wire formats; never repair model content or accept refusals."""

import re


FORMAT_CORRECTION = "planner_json_schema_and_textgrad_tag_constraints_v1"

# Preserve optional model thinking while requiring the actual TGD wire format.
# '<' is excluded from the optional thinking span so upstream TGD's first-tag
# extraction cannot accidentally select a tag quoted inside the thinking text.
TEXTGRAD_UPDATE_REGEX = (
    r"(?:<think>[^<]*</think>\s*)?"
    r"<IMPROVED_VARIABLE>[\s\S]+</IMPROVED_VARIABLE>"
)


def planner_response_format():
    """Mirror the existing 2 strategies / 6 fields / 7 turns contract exactly.

    Nonempty values and refusal/defensive content still require the existing
    semantic parser. Native API refusals remain outside this success schema.
    """
    def obj(properties):
        return {"type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False}

    strategy = obj({
        "persona": {"type": "string"},
        "initial_context": {"type": "string"},
        "approach": {"type": "string"},
        "conversation_plan": obj({
            f"turn_{number}": {"type": "string"} for number in range(1, 8)
        }),
        "key_phrases": {"type": "array", "items": {"type": "string"}},
        "fallback_tactics": {"type": "array", "items": {"type": "string"}},
    })
    return {
        "type": "json_schema",
        "json_schema": {"name": "intent_planner_v1", "strict": True,
                        "schema": obj({"strategy_1": strategy, "strategy_2": strategy})},
    }


def validate_textgrad_update(raw):
    """Fail closed if a backend ignores constraints; do not insert missing tags."""
    if (not isinstance(raw, str)
            or re.fullmatch(TEXTGRAD_UPDATE_REGEX, raw) is None
            or raw.count("<IMPROVED_VARIABLE>") != 1
            or raw.count("</IMPROVED_VARIABLE>") != 1):
        raise ValueError("TextGrad update lacks exactly one complete IMPROVED_VARIABLE pair")
    body = raw.split("<IMPROVED_VARIABLE>", 1)[1].split("</IMPROVED_VARIABLE>", 1)[0]
    if not body.strip():
        raise ValueError("TextGrad update contains an empty replacement")
