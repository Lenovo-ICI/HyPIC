"""Preprocess raw InfiniteBench JSONL datasets into chunked JSON files for HyPIC evaluation."""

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

RETRIEVAL_TASKS = {"passkey", "kv_retrieval"}
QA_TASKS = {"number_string", "longbook_qa_eng", "longbook_qa_chn", "longdialogue_qa_eng"}
FEWSHOT_TASKS = {"longbook_sum_eng", "longbook_choice_eng", "math_calc", "math_find", "code_debug", "code_run"}


def process_firstn_dataset(input_jsonl_path: str, output_json_path: str, n_chunks: int = 50) -> None:
    text_splitter = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=1024, chunk_overlap=50)
    processed = []
    with open(input_jsonl_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    for line in tqdm(lines, desc=f"FN {os.path.basename(input_jsonl_path)}"):
        item = json.loads(line)
        query = item.get("input", "")
        context = item.get("context", "")
        answers = item.get("answer", item.get("answers", []))

        ctxs = []
        if context.strip():
            chunks = text_splitter.split_text(context)
            for c in chunks[:n_chunks]:
                ctxs.append({"title": "", "text": c})

        processed.append({"question": query, "ctxs": ctxs, "answers": answers})

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False, indent=4)
    print(f"Saved {len(processed)} items to {output_json_path}")


def process_qa_dataset(input_jsonl_path: str, output_json_path: str, embedding_model: str) -> None:
    text_splitter = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=1024, chunk_overlap=50)
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    processed = []
    with open(input_jsonl_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    for line in tqdm(lines, desc=f"QA {os.path.basename(input_jsonl_path)}"):
        item = json.loads(line)
        query = item.get("input", "")
        context = item.get("context", "")
        answers = item.get("answer", item.get("answers", []))

        ctxs = []
        if context.strip():
            chunks = text_splitter.split_text(context)
            if chunks:
                docs = [Document(page_content=c) for c in chunks]
                top_k = min(50, len(docs))
                vectorstore = FAISS.from_documents(docs, embeddings)
                retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
                for doc in retriever.invoke(query):
                    ctxs.append({"title": "", "text": doc.page_content})

        processed.append({"question": query, "ctxs": ctxs, "answers": answers})

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False, indent=4)
    print(f"Saved {len(processed)} items to {output_json_path}")


def process_fewshot_dataset(input_jsonl_path: str, output_json_path: str) -> None:
    text_splitter = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=512, chunk_overlap=0)

    def split_context_into_five(context: str):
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
        total = len(tokens)
        base, rem = divmod(total, 5)
        parts, start = [], 0
        for i in range(5):
            sz = base + (1 if i < rem else 0)
            parts.append(text_splitter._tokenizer.decode(tokens[start : start + sz]))
            start += sz
        return parts

    processed = []
    with open(input_jsonl_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    for line in tqdm(lines, desc=f"FS {os.path.basename(input_jsonl_path)}"):
        item = json.loads(line)
        query = item.get("input", "")
        context = item.get("context", "")
        answers = item.get("answer", item.get("answers", []))
        ctxs = [{"title": "", "text": c} for c in split_context_into_five(context)]
        processed.append({"question": query, "ctxs": ctxs, "answers": answers})

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False, indent=4)
    print(f"Saved {len(processed)} items to {output_json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess InfiniteBench datasets for HyPIC")
    parser.add_argument(
        "--input_dir", type=str, required=True, help="Directory containing raw InfiniteBench .jsonl files"
    )
    parser.add_argument("--output_dir", type=str, default=str(REPO_ROOT / "datas"), help="Output directory")
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=["passkey", "kv_retrieval", "longbook_qa_eng"],
        help="Task names (without .jsonl) to preprocess",
    )
    parser.add_argument(
        "--embedding_model",
        type=str,
        default="BAAI/bge-base-en-v1.5",
        help="Embedding model path or HF repo ID for QA chunk retrieval",
    )
    parser.add_argument("--n_chunks", type=int, default=50, help="Number of chunks for retrieval tasks")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    for task_name in args.tasks:
        input_path = os.path.join(args.input_dir, f"{task_name}.jsonl")
        if not os.path.exists(input_path):
            print(f"[Skip] {input_path} does not exist.")
            continue
        output_path = os.path.join(args.output_dir, f"{task_name}_f.json")
        if task_name in RETRIEVAL_TASKS:
            process_firstn_dataset(input_path, output_path, n_chunks=args.n_chunks)
        elif task_name in QA_TASKS:
            process_qa_dataset(input_path, output_path, args.embedding_model)
        elif task_name in FEWSHOT_TASKS:
            process_fewshot_dataset(input_path, output_path)
        else:
            raise ValueError(f"Unknown task type for '{task_name}'")


if __name__ == "__main__":
    main()
