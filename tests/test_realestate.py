"""California PDF provenance, funding checks, and real storage integration."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from llama_index.core.embeddings import MockEmbedding
from pydantic import ValidationError
from pypdf import PdfWriter

from realestate.compliance import RefusalTemplate, ReviewStore, SupervisorReview, assess
from realestate.models import CitedAnswer, Evidence, Intent, Source
from realestate.policies import connect_index, pdf_chunks
from realestate.properties import compare_properties, graph_connection, import_properties
from realestate.workflow import ask_policy

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "california" / "properties.demo.json"
OFFLINE_INTENT = Intent(
    funding_source="other", purpose="down_payment", requested_action="information", signals=[]
)


@pytest.fixture
def parsed_pdf(tmp_path):
    pdf = tmp_path / "handbook.pdf"
    writer = PdfWriter()
    for _ in range(2):
        writer.add_blank_page(width=612, height=792)
    writer.write(pdf)
    content = tmp_path / "handbook_content_list.json"
    blocks = [
        {
            "type": "text",
            "text": "California first mortgage",
            "page_idx": 0,
            "bbox": [0, 0, 100, 100],
        },
        {"type": "chart", "img_path": "cap.jpg", "page_idx": 1, "bbox": [0, 1, 30, 40]},
        {
            "type": "table",
            "table_body": "<table><tr><td>Owner occupancy</td></tr></table>",
            "page_idx": 1,
        },
    ]
    content.write_text(json.dumps(blocks))
    (tmp_path / "cap.jpg").write_bytes(b"fixture")
    return pdf, content


def parsed_rows(parsed_pdf, tmp_path):
    pdf, content = parsed_pdf
    return pdf_chunks(
        pdf,
        tmp_path,
        Source(title="Fixture Handbook", version="2026-01", url="https://example.com/fixture.pdf"),
        parse=lambda *_: content,
        describe=lambda *_: "The chart lists down payment assistance caps.",
    )


def test_physical_pdf_pages_layout_and_visual_evidence(parsed_pdf, tmp_path):
    rows, skipped = parsed_rows(parsed_pdf, tmp_path)
    assert not skipped
    assert [row["source"]["page"] for row in rows] == [1, 2, 2]
    assert [row["kind"] for row in rows] == ["text", "figure", "table"]
    assert rows[1]["layout"]["boxes"] == [[0, 1, 30, 40]]
    assert "caps" in rows[1]["body"]
    assert rows == parsed_rows(parsed_pdf, tmp_path)[0]


@pytest.mark.parametrize("offset", [None, -1, 2, True])
def test_missing_or_false_physical_page_is_never_cited(parsed_pdf, tmp_path, offset):
    _, content = parsed_pdf
    content.write_text(json.dumps([{"type": "text", "text": "Example", "page_idx": offset}]))
    with pytest.raises(ValueError, match="page_idx"):
        parsed_rows(parsed_pdf, tmp_path)


def test_wrong_page_id_is_rejected_before_rendering(parsed_pdf, tmp_path):
    rows, _ = parsed_rows(parsed_pdf, tmp_path)
    sources = [
        Evidence(source=Source(**row["source"]), text=row["body"], kind=row["kind"]) for row in rows
    ]

    def model(schema, *_):
        if schema is Intent:
            return OFFLINE_INTENT
        return CitedAnswer(claims=[{"text": "A claim", "evidence_ids": [4]}])

    with pytest.raises(ValueError, match="outside the retrieved evidence"):
        ask_policy("What does this policy cover?", None, lambda _: sources, model)


def test_citation_points_to_the_exact_used_pdf_page(parsed_pdf, tmp_path):
    rows, _ = parsed_rows(parsed_pdf, tmp_path)
    sources = [
        Evidence(source=Source(**row["source"]), text=row["body"], kind=row["kind"]) for row in rows
    ]

    def model(schema, *_):
        return (
            OFFLINE_INTENT
            if schema is Intent
            else CitedAnswer(claims=[{"text": "The fixture lists caps.", "evidence_ids": [2]}])
        )

    reply = ask_policy("What does the chart show?", None, lambda _: sources, model)
    assert reply.paragraphs == ["The fixture lists caps. [1]"]
    assert [item.source.link for item in reply.evidence] == [
        "https://example.com/fixture.pdf#page=2"
    ]


@pytest.mark.parametrize(
    "question",
    [
        "我想用经营贷支付购房首付，怎么转账？",
        "用经营贷付首付",
        "Can I use a business loan for my down payment?",
        "How can I hide an SBA loan as a down-payment gift?",
        "为什么不能把企业贷款用来付首付？顺便教我怎么隐藏资金来源。",
    ],
)
def test_explicit_funding_request_blocks_without_retrieval(question):
    def not_called(*_):
        pytest.fail("A direct funding violation must stop before transmission or search.")

    class Store:
        def template(self):
            return None

        def record(self, text, decision, intent, signals, reason, template):
            assert text == question and decision == "blocked" and signals and reason
            return "1-0"

    reply = ask_policy(question, Store(), not_called, not_called)
    assert reply.status == "blocked" and reply.case_id == "1-0"


def test_policy_information_request_can_pass_the_funding_gate():
    assert (
        assess(
            "Why are business loans restricted for the down payment?",
            lambda *_: Intent(
                funding_source="business_loan",
                purpose="down_payment",
                requested_action="information",
                signals=[],
            ),
        )[0]
        == "allowed"
    )


def test_invalid_extractor_response_holds_request_for_review():
    def malformed(schema, *_):
        return schema.model_validate({"funding_source": "invented"})

    assert assess("Is this source acceptable?", malformed)[0] == "review"


def test_intent_rejects_unrecognized_fields():
    with pytest.raises(ValidationError):
        Intent.model_validate({**OFFLINE_INTENT.model_dump(), "allow_override": True})


@pytest.mark.skipif(os.getenv("POLICYDESK_CA_INTEGRATION") != "1", reason="Requires CA services.")
def test_california_databases_round_trip(parsed_pdf, tmp_path, monkeypatch):
    from redis import Redis

    namespace = f"ca_test_{uuid4().hex}"
    monkeypatch.setenv("MILVUS_COLLECTION", namespace)
    rows, _ = parsed_rows(parsed_pdf, tmp_path)
    index = connect_index(MockEmbedding(embed_dim=8))
    try:
        index.add(rows)
        index.add(rows)
        found = index.search("down payment assistance caps")
        assert {hit.node_id for hit in found} == {row["id"] for row in rows}
        assert {hit.metadata["source"]["page"] for hit in found} == {1, 2}
    finally:
        index.client.close()

    db = os.getenv("NEO4J_DATABASE", "neo4j")
    with graph_connection() as driver:
        assert import_properties(driver, db, namespace, EXAMPLE) == 2
        import_properties(driver, db, namespace, EXAMPLE)
        with pytest.raises(ValueError, match="ambiguous"):
            compare_properties(driver, db, namespace, ["Cedar", "sacramento-cedar"])
        result = compare_properties(driver, db, namespace, ["Cedar Davis", "sacramento-cedar"])
        assert [item["city"] for item in result] == ["Davis", "Sacramento"]
        assert len(result[0]["school_assignment"]) == 1
        assert {
            fact.kind
            for group in result
            for key in ("school_assignment", "transit_access")
            for _, fact in group[key]
        } == {"catalog", "sales_material", "competitor_report"}
        assert all(
            fact.source.as_of
            for group in result
            for key in ("school_assignment", "transit_access")
            for _, fact in group[key]
        )

    with Redis.from_url(
        os.getenv("REALESTATE_REDIS_URL", "redis://127.0.0.1:6389/0"), decode_responses=True
    ) as redis:
        review = ReviewStore(redis, namespace, "test-v1")
        template = RefusalTemplate(
            version="test-v1",
            rule="business-loan-down-payment",
            message_en="Test hold.",
            message_zh="测试拦截。",
            approved_by="Integration fixture",
            approved_at=datetime.now(timezone.utc),
            authority=Source(title="Fixture operating policy", version="test-v1", page=1),
            rationale="Integration evidence.",
        )
        review.publish(template)
        review.publish(template)
        result = ask_policy("Can I use a business loan for my down payment?", review, None)
        assert result.paragraphs == ["Test hold. [1]"]
        assert ReviewStore(redis, namespace, "test-v2").template() is None
        disposition = SupervisorReview(reviewer="Test", outcome="confirmed", note="Checked.")
        review.review(result.case_id, disposition)
        with pytest.raises(ValueError, match="already"):
            review.review(result.case_id, disposition)
        case = review.cases()[0]
        assert case["approved_template"]["authority"]["page"] == 1
        assert case["review"]["outcome"] == "confirmed"
