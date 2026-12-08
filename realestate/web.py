"""Local California evidence views. Audit records are handled by the operator CLI."""

import logging
import os

import streamlit as st

import storage
from base_llm import create_embedding, create_reranker
from realestate.policies import connect_index, search_evidence
from realestate.properties import TOPICS, compare_properties, graph_connection
from realestate.workflow import query_policy

LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def search_resources():
    return connect_index(create_embedding()), create_reranker()


def policy_search(question):
    index, reranker = search_resources()
    return search_evidence(index, reranker, question)


def show_evidence(item, label):
    with st.expander(label):
        st.caption(item.source.location)
        if item.kind == "figure":
            st.caption("Qwen-VL transcription. Check the figure on the cited page.")
        st.text(item.text)
        if item.source.link:
            st.link_button("Open source", item.source.link)


def render():
    st.title("California Real Estate")
    policies, comparison = st.tabs(["Down payment policies", "Compare properties"])
    with policies:
        with st.form("ca-policy"):
            question = st.text_area("Ask about a California down payment policy", max_chars=2000)
            submit = st.form_submit_button("Ask PolicyDesk", type="primary")
        if submit:
            st.session_state.pop("ca-policy-result", None)
            try:
                with st.spinner("Checking funding intent and policy evidence…"):
                    st.session_state["ca-policy-result"] = query_policy(question, policy_search)
            except ValueError as error:
                st.error(str(error))
            except Exception:
                LOGGER.exception("California policy request failed.")
                st.error("PolicyDesk could not complete this request. Check the service logs.")
        result = st.session_state.get("ca-policy-result")
        if result:
            for paragraph in result.paragraphs:
                st.text(paragraph)
            if result.case_id:
                st.info(f"Pending supervisor review · Case {result.case_id}")
            for number, item in enumerate(result.evidence, 1):
                show_evidence(item, f"[{number}] {item.source.location}")
    with comparison:
        with st.form("ca-comparison"):
            names = st.text_area("Property name, alias, or ID, one per line", max_chars=1000)
            submit = st.form_submit_button("Compare")
        if submit:
            st.session_state.pop("ca-comparison-result", None)
            try:
                with graph_connection() as driver:
                    st.session_state["ca-comparison-result"] = compare_properties(
                        driver,
                        os.getenv("NEO4J_DATABASE", "neo4j"),
                        storage.KB_NAME,
                        [name.strip() for name in names.splitlines() if name.strip()],
                    )
            except ValueError as error:
                st.error(str(error))
            except Exception:
                LOGGER.exception("Property comparison failed.")
                st.error("Property comparison is unavailable. Check the graph service logs.")
        properties = st.session_state.get("ca-comparison-result")
        if properties:
            st.caption(
                "Compare dated source claims. Confirm current school assignments with the "
                "district for the exact address and transit service with the operator."
            )
            rows, sources = [], []
            for property_data in properties:
                row = {"Property": property_data["name"], "City": property_data["city"]}
                for topic, label in TOPICS.items():
                    values = []
                    for value, item in property_data[topic]:
                        sources.append(item)
                        values.append(f"{value} [{len(sources)}]")
                    row[label] = " / ".join(values) or "No evidence"
                rows.append(row)
            st.dataframe(rows, hide_index=True, width="stretch")
            for number, item in enumerate(sources, 1):
                show_evidence(item, f"[{number}] {item.source.location}")
