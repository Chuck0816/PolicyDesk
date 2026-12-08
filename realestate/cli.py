"""CLI for the California policy, property comparison, and supervisor workflows."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import storage
from realestate.compliance import RefusalTemplate, SupervisorReview
from realestate.models import Source
from realestate.workflow import cli_search, query_policy, review_store


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("add-policy", help="Index a California policy PDF in Milvus.")
    ingest.add_argument("pdf", type=Path)
    ingest.add_argument("--title", required=True)
    ingest.add_argument("--version", required=True)
    ingest.add_argument("--source-url", default="")
    ingest.add_argument("--as-of")
    ingest.add_argument("--content-list", type=Path)
    ask = commands.add_parser("ask", help="Answer a down payment policy question.")
    ask.add_argument("question")
    imp = commands.add_parser("import-properties", help="Import verified property evidence.")
    imp.add_argument("manifest", type=Path)
    compare = commands.add_parser("compare", help="Compare school and transit evidence.")
    compare.add_argument("names", nargs="+")
    publish = commands.add_parser("publish-template", help="Cache a versioned approved refusal.")
    publish.add_argument("template", type=Path)
    cases = commands.add_parser("cases", help="Read recent review cases.")
    cases.add_argument("--limit", type=int, default=20, choices=range(1, 101), metavar="1..100")
    review = commands.add_parser("review", help="Record a supervisor disposition.")
    review.add_argument("case_id")
    review.add_argument("--reviewer", required=True)
    review.add_argument(
        "--outcome", required=True, choices=["confirmed", "false_positive", "needs_follow_up"]
    )
    review.add_argument("--note", required=True)
    args = parser.parse_args(argv)
    if storage.KB_DOMAIN != "realestate":
        parser.error("Set KB_DOMAIN=realestate to use these commands.")
    if args.command == "add-policy":
        from base_llm import create_embedding
        from realestate.policies import connect_index, pdf_chunks

        source = Source(
            title=args.title, version=args.version, url=args.source_url, as_of=args.as_of
        )
        with tempfile.TemporaryDirectory() as work_dir:
            parser_options = {"parse": lambda *_: args.content_list} if args.content_list else {}
            rows, skipped = pdf_chunks(args.pdf, work_dir, source, **parser_options)
        index = connect_index(create_embedding())
        try:
            index.add(rows)
        finally:
            index.client.close()
        print(f"Indexed {len(rows)} page-bound passages. Skipped figures: {len(skipped)}.")
        for item in skipped:
            print(f"Figure unavailable on PDF page {item['page']}: {item['reason']}")
    elif args.command == "ask":
        result = query_policy(args.question, cli_search)
        print("\n".join(result.paragraphs))
        if result.case_id:
            print(f"{result.status} · Review case {result.case_id}")
        for number, item in enumerate(result.evidence, 1):
            print(f"[{number}] {item.source.location} {item.source.link}")
            print(item.text)
    elif args.command in ("import-properties", "compare"):
        from realestate.properties import compare_properties, graph_connection, import_properties

        database = os.getenv("NEO4J_DATABASE", "neo4j")
        with graph_connection() as driver:
            if args.command == "import-properties":
                count = import_properties(driver, database, storage.KB_NAME, args.manifest)
                print(f"Imported {count} properties.")
            else:
                for item in compare_properties(driver, database, storage.KB_NAME, args.names):
                    print(f"\n{item['name']} · {item['city']}")
                    for key in ("school_assignment", "transit_access"):
                        print(key.replace("_", " ").title())
                        values = item[key]
                        if not values:
                            print("  No evidence in the property graph.")
                        for value, evidence in values:
                            print(f"  {value} [{evidence.source.location}] {evidence.source.link}")
                            print(f"  {evidence.text}")
    else:
        store = review_store()
        try:
            if args.command == "publish-template":
                store.publish(RefusalTemplate.model_validate_json(args.template.read_bytes()))
                print(f"Published the approved refusal for {store.version}.")
            elif args.command == "cases":
                print(json.dumps(store.cases(args.limit), ensure_ascii=False, indent=2))
            else:
                store.review(
                    args.case_id,
                    SupervisorReview(reviewer=args.reviewer, outcome=args.outcome, note=args.note),
                )
                print(f"Recorded review for {args.case_id}.")
        finally:
            store.redis.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from error
