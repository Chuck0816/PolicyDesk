"""Run policy requests through the funding gate before loading search resources."""

import os
from dataclasses import dataclass, field

from pydantic import TypeAdapter

import storage
from realestate.compliance import PAUSED, ReviewStore, gate
from realestate.models import Evidence, Version
from realestate.policies import MISSING, cited_claims, search_evidence
from realestate.provider import ask_json


@dataclass
class PolicyReply:
    paragraphs: list[str]
    evidence: list[Evidence] = field(default_factory=list)
    case_id: str | None = None
    status: str = "answered"


def review_store():
    from redis import Redis

    version = TypeAdapter(Version).validate_python(
        os.getenv("REALESTATE_POLICY_VERSION", "ca-intake-v1")
    )
    redis = Redis.from_url(
        os.getenv("REALESTATE_REDIS_URL", storage.REDIS_URL),
        decode_responses=True,
        socket_timeout=5,
        socket_connect_timeout=5,
    )
    return ReviewStore(redis, storage.KB_NAME, version)


def ask_policy(question, reviews, search, model=ask_json):
    question = question.strip()
    if not question or len(question) > 2000:
        raise ValueError("Enter a question of 1 to 2,000 characters.")
    outcome = gate(question, reviews, classify=model)
    if outcome:
        decision, case_id, template = outcome
        if not template:
            return PolicyReply([PAUSED], case_id=case_id, status=decision)
        use_chinese = any("\u4e00" <= char <= "\u9fff" for char in question)
        message = template.message_zh if use_chinese else template.message_en
        return PolicyReply(
            [f"{message} [1]"],
            [Evidence(source=template.authority, text=template.rationale, kind="approved_policy")],
            case_id,
            decision,
        )

    evidence = search(question)
    claims = cited_claims(question, evidence, generate=model)
    used_ids = sorted({key for claim in claims for key in claim.evidence_ids})
    numbering = {key: number for number, key in enumerate(used_ids, 1)}
    paragraphs = [
        f"{claim.text} " + " ".join(f"[{numbering[key]}]" for key in claim.evidence_ids)
        for claim in claims
    ]
    return PolicyReply(paragraphs or [MISSING], [evidence[key - 1] for key in used_ids])


def query_policy(question, search):
    store = review_store()
    try:
        return ask_policy(question, store, search)
    finally:
        store.redis.close()


def cli_search(question):
    from base_llm import create_embedding, create_reranker
    from realestate.policies import connect_index

    index = connect_index(create_embedding())
    try:
        return search_evidence(index, create_reranker(), question)
    finally:
        index.client.close()
