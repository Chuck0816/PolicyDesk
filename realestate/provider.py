"""Structured DashScope output with independent application-side validation."""

import json
import os


def ask_json(schema, instruction, payload):
    from dashscope import Generation

    key = os.getenv("DASHSCOPE_API_KEY")
    if not key:
        raise ValueError("Set DASHSCOPE_API_KEY before requesting structured Qwen output.")
    response = Generation.call(
        model=os.getenv("REALESTATE_QWEN_MODEL", "qwen-plus"),
        api_key=key,
        result_format="message",
        enable_thinking=False,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": schema.model_json_schema(),
                "strict": True,
            },
        },
        messages=[
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        timeout=45,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Qwen structured output failed ({response.status_code}, {response.code})."
        )
    return schema.model_validate_json(response.output.choices[0].message.content, strict=True)
