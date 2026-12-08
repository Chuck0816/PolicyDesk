"""PDF ingestion: MinerU blocks + Qwen-VL figure text, appended to the saved index."""

import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path

from llama_index.core import Document, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import NodeRelationship, ObjectType, RelatedNodeInfo

import services
import storage

LOGGER = logging.getLogger(__name__)
MINERU_COMMAND = os.getenv("MINERU_COMMAND", "mineru")
# Optional: the Python of MinerU's environment; by default the one beside MINERU_COMMAND.
MINERU_PYTHON = os.getenv("MINERU_PYTHON", "")
# MinerU 4.x has no content-list command, so this script writes one in MinerU's environment.
MINERU_ADAPTER = Path(__file__).resolve().with_name("mineru_content_list.py")
MISSING_MINERU = (
    "MinerU was not found ({command!r}). Install MinerU in its own environment, "
    "set MINERU_COMMAND in .env to the full path of its `mineru` executable, "
    "then restart PolicyDesk."
)
VL_MODEL = os.getenv("VL_MODEL", "qwen3-vl-plus")
UPLOAD_DOC_TYPE = "uploaded_document"
# Redis keeps the whole index structure as one value, so writes must not overlap.
WRITE_LOCK = threading.Lock()

SKIPPED = {"header", "footer", "page_number"}
FIGURE_PROMPT = (
    "Describe this image from a company policy PDF so employees can search it. "
    "For flowcharts, list every step, role, and condition in order. "
    "Copy every number exactly and do not add facts. Caption: {caption}"
)


def run_mineru(pdf, output_dir):
    """Run the content-list adapter in MinerU's isolated Python environment."""
    command = [mineru_python(), str(MINERU_ADAPTER), "-p", str(pdf), "-o", str(output_dir)]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as error:
        raise ValueError(MISSING_MINERU.format(command=command[0])) from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"MinerU stopped with exit code {error.returncode} while parsing {pdf.name}. "
            "See the terminal output for its error."
        ) from error
    matches = list(Path(output_dir).rglob(f"{pdf.stem}_content_list.json"))

    if len(matches) != 1:
        raise ValueError(f"Expected one MinerU content list, found {len(matches)}.")
    return matches[0]


def mineru_python():
    """Return MINERU_PYTHON, or the `python` in the same folder as the MINERU_COMMAND executable."""
    if MINERU_PYTHON:
        return MINERU_PYTHON
    name = shlex.split(MINERU_COMMAND)[0]
    executable = shutil.which(name)
    if executable is None:
        raise ValueError(MISSING_MINERU.format(command=name))
    return str(Path(executable).parent / "python")


def describe_image(image_path, caption):
    return _describe_with_prompt(image_path, caption, FIGURE_PROMPT)


def describe_policy_image(image_path, caption):
    return _describe_with_prompt(
        image_path,
        caption,
        "Transcribe the California housing policy figure for evidence retrieval. "
        "Preserve visible labels, values, units, conditions and footnotes. "
        "Identify genuinely unreadable text, and never infer missing figures. Caption: {caption}",
    )


def _describe_with_prompt(image_path, caption, prompt):
    """Describe one local figure using DashScope's vision model."""
    from dashscope import MultiModalConversation

    response = MultiModalConversation.call(
        model=VL_MODEL,
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        messages=[
            {
                "role": "user",
                "content": [
                    {"image": Path(image_path).resolve().as_uri()},
                    {"text": prompt.format(caption=caption or "-")},
                ],
            }
        ],
    )
    if response.status_code != 200:
        raise RuntimeError(f"{VL_MODEL} failed: {response.code} {response.message}")
    parts = response.output.choices[0].message.content
    return "".join(part.get("text", "") for part in parts).strip()


def content_to_blocks(
    content_list_path, describe=describe_image, skipped=None, *, page_count=None, layout=None
):
    """Group adjacent text without crossing page boundaries or merging figures and tables."""
    path = Path(content_list_path)
    asset_root = path.resolve().parent
    blocks, buffer, buffer_boxes, buffer_page = [], [], [], None
    buffer_start = 0

    def append(kind, text, page, boxes, block_offset):
        blocks.append((kind, text, page))
        if layout is not None:
            layout.append({"boxes": boxes, "block_offset": block_offset})

    def flush():
        if buffer:
            append("text", "\n\n".join(buffer), buffer_page, buffer_boxes.copy(), buffer_start)
            buffer.clear()
            buffer_boxes.clear()

    for block_offset, item in enumerate(json.loads(path.read_text(encoding="utf-8"))):
        kind = item.get("type")
        if kind in SKIPPED:
            continue
        offset = item.get("page_idx", 0 if page_count is None else None)
        if (
            type(offset) is not int
            or offset < 0
            or (page_count is not None and offset >= page_count)
        ):
            raise ValueError(f"Missing or invalid MinerU page_idx: {offset!r}.")
        page = offset + 1
        bbox = item.get("bbox")
        boxes = [bbox] if isinstance(bbox, list) and len(bbox) == 4 else []
        if page != buffer_page:
            flush()
            buffer_page = page
        if kind == "table" and item.get("table_body"):
            flush()
            caption = " ".join(item.get("table_caption") or [])
            append("table", f"Table: {caption}\n{item['table_body']}", page, boxes, block_offset)
        elif kind in ("image", "table", "chart") and item.get("img_path"):
            flush()
            caption = " ".join(item.get(f"{kind}_caption") or item.get("img_caption") or [])
            image = (asset_root / item["img_path"]).resolve()
            if not image.is_relative_to(asset_root):
                raise ValueError("A MinerU image path leaves the content-list folder.")
            # Keep other evidence searchable when a single figure cannot be described.
            try:
                text = describe(image, caption)
                reason = "" if text else "the model returned no description"
            except Exception as error:
                text, reason = "", f"{type(error).__name__}: {error}"
            if reason:
                LOGGER.warning("Skipped figure on page %s: %s", page, reason)
                if skipped is not None:
                    skipped.append({"page": page, "caption": caption, "reason": reason})
                continue
            append("figure", f"Figure: {caption}\n{text}", page, boxes, block_offset)
        elif text := item_text(item):
            if not buffer:
                buffer_start = block_offset
            buffer.append(text)
            buffer_boxes.extend(boxes)
    flush()
    return blocks


def item_text(item):
    """Plain text of a non-visual block: paragraphs, titles, lists, code, and equations."""
    parts = [item.get("text"), "\n".join(item.get("list_items") or []), item.get("code_body")]
    return "\n".join(part.strip() for part in parts if part and part.strip())


def ingest_pdf(
    pdf_path,
    context,
    collection,
    *,
    work_dir,
    parse=run_mineru,
    describe=describe_image,
    progress=None,
):
    """Append one PDF to the existing Chroma index.

    Returns (doc_id, node count, skipped figures). Each skipped figure is a dict with
    page, caption, and reason. Nothing is written when an exception is raised before
    the index update. `progress`, if given, is called with "parse", "describe", and
    "index" as each step starts; it only reports and never changes the result.
    """

    def report(step):
        if progress is not None:
            progress(step)

    pdf = Path(pdf_path).resolve()
    if pdf.suffix.lower() != ".pdf":
        raise ValueError(f"Only PDF files are supported: {pdf.name}")
    doc_id = "pdf-" + hashlib.sha256(pdf.read_bytes()).hexdigest()[:16]
    if context.docstore.ref_doc_exists(doc_id):
        raise ValueError(f"{pdf.name} is already in the knowledge base ({doc_id}).")

    skipped = []
    report("parse")
    content_list = parse(pdf, Path(work_dir))
    report("describe")
    blocks = content_to_blocks(content_list, describe, skipped)
    if not blocks:
        raise ValueError(
            f"No text, tables, or figures could be extracted from {pdf.name} "
            f"({len(skipped)} figure(s) failed). Nothing was added."
        )
    report("index")
    uploaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    documents = [
        Document(
            text=text,
            metadata={
                "file_name": pdf.name,
                "policy_id": doc_id,
                "version": "1.0",
                "category": "uploaded",
                "doc_type": UPLOAD_DOC_TYPE,
                "content_type": kind,
                "page": page,
                "uploaded_at": uploaded_at,
                "skipped_figures": len(skipped),
            },
            excluded_embed_metadata_keys=["page", "uploaded_at", "skipped_figures"],
            excluded_llm_metadata_keys=["uploaded_at", "skipped_figures"],
        )
        for kind, text, page in blocks
    ]
    nodes = services.split_documents(documents)
    source = RelatedNodeInfo(node_id=doc_id, node_type=ObjectType.DOCUMENT)
    for node in nodes:
        node.relationships[NodeRelationship.SOURCE] = source  # one doc_id per PDF

    with WRITE_LOCK:
        # Another upload of the same file may have finished while this one was parsing.
        if context.docstore.ref_doc_exists(doc_id):
            raise ValueError(f"{pdf.name} is already in the knowledge base ({doc_id}).")
        if context.index_store.get_index_struct(storage.INDEX_ID):
            # Required: otherwise nodes only reach Chroma and BM25 never sees them.
            index = load_index_from_storage(
                context, index_id=storage.INDEX_ID, store_nodes_override=True
            )
            index.insert_nodes(nodes)
        else:
            if collection.count():
                raise ValueError("Chroma has data but no index structure; use a new KB_NAME.")
            index = VectorStoreIndex(nodes, storage_context=context, store_nodes_override=True)
            index.set_index_id(storage.INDEX_ID)
    return doc_id, len(nodes), skipped


def list_pdfs(docstore):
    """Return one row per uploaded PDF, newest first, from the docstore's ref-doc records."""
    rows = []
    for doc_id, info in (docstore.get_all_ref_doc_info() or {}).items():
        metadata = info.metadata or {}
        if metadata.get("doc_type") != UPLOAD_DOC_TYPE:
            continue
        rows.append(
            {
                "doc_id": doc_id,
                "file_name": metadata.get("file_name", doc_id),
                "uploaded_at": metadata.get("uploaded_at", ""),
                "skipped_figures": metadata.get("skipped_figures", 0),
                "chunks": len(info.node_ids),
            }
        )
    return sorted(rows, key=lambda row: row["uploaded_at"], reverse=True)


def delete_pdf(context, doc_id):
    """Remove one uploaded PDF from Chroma, Redis, and MongoDB together.

    Settings.embed_model must be configured, because loading the index resolves it.
    """
    with WRITE_LOCK:
        if not context.docstore.ref_doc_exists(doc_id):
            raise ValueError(f"{doc_id} is not in the knowledge base.")
        # Same reason as ingestion: without the override, Redis and MongoDB keep the nodes.
        index = load_index_from_storage(
            context, index_id=storage.INDEX_ID, store_nodes_override=True
        )
        index.delete_ref_doc(doc_id, delete_from_docstore=True)
