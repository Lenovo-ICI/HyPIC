import json
from pathlib import Path

from .metrics import (
    code_sim_score,
    compute_exam,
    compute_f1,
    compute_rl,
    compute_substring_match,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class DataLoader:
    def __init__(self, dataset: str, config: dict, k: int, data_dir: str | Path | None = None):
        self.dataset = dataset
        self.config = config
        self.max_tokens = self.config["max_tokens"]
        self.system_prompt_template = self.config["system_prompt"]
        self.user_prompt_template = self.config["user_prompt"]
        self.k = k

        metric_map = {
            "f1": compute_f1,
            "rl": compute_rl,
            "edit_sim": code_sim_score,
            "exam": compute_exam,
            "substring": compute_substring_match,
        }
        if self.config["metric"] not in metric_map:
            raise ValueError(f"Unknown metric: {self.config['metric']}")
        self.metric = metric_map[self.config["metric"]]

        data_path = self._resolve_data_path(self.config["path"], data_dir)
        print(f"Initialized DataLoader for {dataset} ({data_path}) with metric {self.config['metric']}")
        with open(data_path, "r", encoding="utf-8") as f:
            eval_dataset = json.load(f)

        self.data = []
        for ex in eval_dataset:
            answers = ex["answers"]
            if answers and not isinstance(answers[0], str):
                answers = [answer[0] for answer in answers]

            if dataset in ["wikimqa", "musique", "narrativeqa", "hotpotqa", "longbook_qa_eng"]:
                doc_prompts, q_prompt = self.build_qa_prompt(ex)
            elif dataset in ["samsum"]:
                doc_prompts, q_prompt = self.build_fewshot_prompt(ex)
            elif dataset in ["multinews"]:
                doc_prompts, q_prompt = self.build_summary_prompt(ex)
            elif dataset in ["lcc"]:
                doc_prompts, q_prompt = self.build_code_prompt(ex)
            elif dataset in ["gsm100"]:
                doc_prompts, q_prompt = self.build_math_prompt(ex)
            elif dataset in ["kv_retrieval", "passkey"]:
                doc_prompts, q_prompt = self.build_retrieval_prompt(ex)
            else:
                raise ValueError(f"Unsupported dataset prompt builder for: {dataset}")
            self.data.append((doc_prompts, q_prompt, answers))

    @staticmethod
    def _resolve_data_path(raw_path: str, data_dir: str | Path | None = None) -> Path:
        p = Path(raw_path)
        if data_dir is not None:
            candidate = Path(data_dir) / p.name
            if candidate.is_file():
                return candidate
        if p.is_file():
            return p
        repo_candidate = REPO_ROOT / p
        if repo_candidate.is_file():
            return repo_candidate
        # Fallback if legacy ../../datas/... path was passed in custom config
        legacy_candidate = REPO_ROOT / "datas" / p.name
        if legacy_candidate.is_file():
            return legacy_candidate
        return repo_candidate

    @staticmethod
    def normalize_question(question: str) -> str:
        if not question.endswith("?"):
            question = question + "?"
        return question[0].lower() + question[1:]

    def build_qa_prompt(self, example):
        q = self.normalize_question(example["question"])
        doc_prompts = [f"{ctx['title']}\n\n{ctx['text']}\n\n" for ctx in example["ctxs"][: self.k]]
        q_prompt = f"{self.user_prompt_template}{q}\nAnswer:"
        return doc_prompts, q_prompt

    def build_fewshot_prompt(self, example):
        q = "\n\n" + example["question"]
        doc_prompts = [f"{ctx['text']}" for ctx in example["ctxs"]][: self.k]
        return doc_prompts, f"{q}"

    def build_summary_prompt(self, example):
        doc_prompts = [f"{ctx['text']}" for ctx in example["ctxs"]][: self.k]
        return doc_prompts, f"{self.user_prompt_template}"

    def build_code_prompt(self, example):
        doc_prompts = [f"{ctx['text']}" for ctx in example["ctxs"]]
        return doc_prompts, f"{self.user_prompt_template}"

    def build_math_prompt(self, example):
        doc_prompts = [f"{ctx['text']}" for ctx in example["ctxs"]]
        return doc_prompts, example["question"]

    def build_retrieval_prompt(self, example):
        q = self.normalize_question(example["question"])
        doc_prompts = [f"{ctx['text']}" for ctx in example["ctxs"]]
        q_prompt = f"{self.user_prompt_template}{q}\nAnswer:"
        return doc_prompts, q_prompt

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
