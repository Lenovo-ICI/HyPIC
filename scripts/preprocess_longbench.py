"""Preprocess raw LongBench JSONL datasets into chunked JSON files for HyPIC evaluation."""

import argparse
import json
import os
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import TokenTextSplitter
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent

QA_TASKS = {"hotpotqa", "musique", "narrativeqa", "2wikimqa"}
FEWSHOT_TASKS = {"samsum", "lcc"}


def process_qa_dataset(input_jsonl_path: str, output_json_path: str, embedding_model: str) -> None:
    text_splitter = TokenTextSplitter(
        encoding_name="cl100k_base",
        chunk_size=768,
        chunk_overlap=50,
    )
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    processed_data = []

    with open(input_jsonl_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    for line in tqdm(lines, desc=f"QA {os.path.basename(input_jsonl_path)}"):
        item = json.loads(line)
        query = item.get("input", "")
        context = item.get("context", "")
        answers = item.get("answers", [])

        ctxs = []
        if context.strip():
            chunks = text_splitter.split_text(context)
            if chunks:
                docs = [Document(page_content=chunk) for chunk in chunks]
                top_k = min(10, len(docs))
                vectorstore = FAISS.from_documents(docs, embeddings)
                retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
                for doc in retriever.invoke(query):
                    ctxs.append({"title": "", "text": doc.page_content})

        processed_data.append({"question": query, "ctxs": ctxs, "answers": answers})

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=4)
    print(f"Saved {len(processed_data)} items to {output_json_path}")


def process_few_shot_dataset(input_jsonl_path: str, output_json_path: str) -> None:
    text_splitter = TokenTextSplitter(
        encoding_name="cl100k_base",
        chunk_size=512,
        chunk_overlap=0,
    )

    def split_context_into_five_parts(context: str):
        if not context.strip():
            return [""] * 5
        tokens = text_splitter._tokenizer.encode(context)
        max_tokens = 5 * 512
        if len(tokens) >= max_tokens:
            tokens = tokens[:max_tokens]
            return [
                text_splitter._tokenizer.decode(tokens[i * 512 : (i + 1) * 512])
                for i in range(5)
            ]
        total_tokens = len(tokens)
        base_size, remainder = divmod(total_tokens, 5)
        parts, start = [], 0
        for i in range(5):
            part_size = base_size + (1 if i < remainder else 0)
            parts.append(text_splitter._tokenizer.decode(tokens[start : start + part_size]))
            start += part_size
        return parts

    processed_data = []
    with open(input_jsonl_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    for line in tqdm(lines, desc=f"FewShot {os.path.basename(input_jsonl_path)}"):
        item = json.loads(line)
        query = item.get("input", item.get("question", ""))
        context = item.get("context", "")
        answers = item.get("answers", [])
        ctxs = [{"title": "", "text": chunk} for chunk in split_context_into_five_parts(context)]
        processed_data.append({"question": query, "ctxs": ctxs, "answers": answers})

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=4)
    print(f"Saved {len(processed_data)} items to {output_json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess LongBench datasets for HyPIC")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing raw LongBench .jsonl files")
    parser.add_argument("--output_dir", type=str, default=str(REPO_ROOT / "datas"), help="Output directory")
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=["hotpotqa", "musique", "narrativeqa", "samsum", "lcc"],
        help="Task names (without .jsonl) to preprocess",
    )
    parser.add_argument(
        "--embedding_model",
        type=str,
        default="BAAI/bge-base-en-v1.5",
        help="Embedding model path or HF repo ID for QA chunk retrieval",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    for task in args.tasks:
        in_path = os.path.join(args.input_dir, f"{task}.jsonl")
        if not os.path.exists(in_path):
            print(f"[Skip] {in_path} does not exist.")
            continue
        out_name = "lcc_5.json" if task == "lcc" else f"{task}_f.json"
        out_path = os.path.join(args.output_dir, out_name)
        if task in QA_TASKS:
            process_qa_dataset(in_path, out_path, args.embedding_model)
        elif task in FEWSHOT_TASKS:
            process_few_shot_dataset(in_path, out_path)
        else:
            raise ValueError(f"Unknown task category for '{task}'")


if __name__ == "__main__":
    main()
