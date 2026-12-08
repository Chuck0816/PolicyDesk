"""Import source-backed property facts and compare them with parameterized Cypher."""

import hashlib
import json
import os
import re
import unicodedata
from typing import Literal

from pydantic import Field, model_validator

from realestate.models import Evidence, Excerpt, Label, Source, StrictRecord, Version

CONSTRAINT = (
    "CREATE CONSTRAINT pd_ca_property IF NOT EXISTS "
    "FOR (p:PDCAProperty) REQUIRE (p.namespace, p.id) IS UNIQUE"
)
WRITE = """
MERGE (p:PDCAProperty {namespace: $namespace, id: $id})
SET p.name = $name, p.city = $city, p.aliases = $aliases
WITH p
UNWIND $facts AS item
MERGE (p)-[:HAS_CA_EVIDENCE]->(f:PDCAEvidence {id: item.id})
SET f.topic = item.topic, f.value = item.value, f.excerpt = item.excerpt,
    f.source = item.source, f.source_type = item.source_type
RETURN count(f) AS written
"""
RESOLVE = """
MATCH (p:PDCAProperty {namespace: $namespace})
WHERE $alias IN p.aliases
RETURN p.id AS id, p.name AS name, p.city AS city ORDER BY p.id
"""
COMPARE = """
UNWIND $ids AS id
MATCH (p:PDCAProperty {namespace: $namespace, id: id})
OPTIONAL MATCH (p)-[:HAS_CA_EVIDENCE]->(f:PDCAEvidence)
RETURN p.id AS id, p.name AS name, p.city AS city, f.topic AS topic,
       f.value AS value, f.excerpt AS excerpt, f.source AS source,
       f.source_type AS source_type
ORDER BY p.id, f.topic, f.id
"""
TOPICS = {"school_assignment": "School assignment", "transit_access": "Transit access"}


def normalize(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", value))


class PropertyFact(StrictRecord):
    topic: Literal["school_assignment", "transit_access"]
    value: Label
    excerpt: Excerpt
    source_type: Literal["catalog", "competitor_report", "sales_material"]
    source: Source

    @model_validator(mode="after")
    def check_source(self):
        if self.source.page is None and not self.source.section:
            raise ValueError("Property evidence requires a page or a source section.")
        if self.source.as_of is None:
            raise ValueError("Property evidence requires an as_of date.")
        return self


class PropertyRecord(StrictRecord):
    id: Version
    name: Label
    city: Label
    aliases: list[Label] = Field(max_length=30)
    facts: list[PropertyFact] = Field(min_length=1, max_length=100)


def import_properties(driver, database, namespace, path):
    records = PropertyManifest.model_validate_json(path.read_bytes()).properties
    driver.execute_query(CONSTRAINT, database_=database)
    # One transaction keeps aliases and their evidence consistent for the full import.
    with driver.session(database=database) as session:

        def write(tx):
            for record in records:
                names = {record.id, record.name, *record.aliases}
                aliases = {normalize(name) for name in names}
                aliases |= {normalize(f"{name} {record.city}") for name in names}
                facts = []
                for fact in record.facts:
                    payload = fact.model_dump_json()
                    identity = f"{namespace}:{record.id}:{payload}"
                    facts.append(
                        {
                            "id": hashlib.sha256(identity.encode()).hexdigest(),
                            "topic": fact.topic,
                            "value": fact.value,
                            "excerpt": fact.excerpt,
                            "source_type": fact.source_type,
                            "source": fact.source.model_dump_json(),
                        }
                    )
                tx.run(
                    WRITE,
                    namespace=namespace,
                    id=record.id,
                    name=record.name,
                    city=record.city,
                    aliases=sorted(aliases - {""}),
                    facts=facts,
                ).consume()

        session.execute_write(write)
    return len(records)


class PropertyManifest(StrictRecord):
    jurisdiction: Literal["CA"]
    properties: list[PropertyRecord] = Field(min_length=1, max_length=250)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({item.id for item in self.properties}) != len(self.properties):
            raise ValueError("Property IDs must be unique in an import.")
        return self


def compare_properties(driver, database, namespace, names):
    if not 2 <= len(names) <= 6:
        raise ValueError("Enter two to six property names or IDs.")
    ids = []
    for name in names:
        rows = driver.execute_query(
            RESOLVE,
            namespace=namespace,
            alias=normalize(name),
            database_=database,
            routing_="r",
        ).records
        if not rows:
            raise ValueError(f"No property matches {name!r}. Enter a name or canonical ID.")
        if len(rows) > 1:
            options = ", ".join(f"{r['name']} ({r['city']}, {r['id']})" for r in rows)
            raise ValueError(f"{name!r} is ambiguous. Use a canonical ID: {options}")
        ids.append(rows[0]["id"])
    if len(set(ids)) != len(ids):
        raise ValueError("Each comparison entry must refer to a different property.")
    rows = driver.execute_query(
        COMPARE, namespace=namespace, ids=ids, database_=database, routing_="r"
    ).records
    result = {}
    for row in rows:
        identity = row["id"]
        property_data = result.setdefault(
            identity,
            {
                "name": row["name"],
                "city": row["city"],
                "school_assignment": [],
                "transit_access": [],
            },
        )
        if row["topic"] in TOPICS:
            evidence = Evidence(
                source=Source.model_validate(json.loads(row["source"])),
                text=row["excerpt"],
                kind=row["source_type"],
            )
            property_data[row["topic"]].append((row["value"], evidence))
    return [result[identity] for identity in ids if identity in result]


def graph_connection():
    from neo4j import GraphDatabase

    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise ValueError("Set NEO4J_PASSWORD before using property comparisons.")
    return GraphDatabase.driver(
        os.getenv("NEO4J_URL", "bolt://127.0.0.1:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), password),
        connection_timeout=10,
        connection_acquisition_timeout=15,
    )
