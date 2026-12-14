import collections
import re
import string

from fuzzywuzzy import fuzz
from rouge_score import rouge_scorer


def parse_generation(s):
    s = s.lstrip("\n").split("\n")[0]
    if s.startswith("Yes") or s.startswith("yes"):
        s = "Yes"
    elif (s.split()[0]).startswith("No") or (s.split()[0]).startswith("no"):
        s = "No"
    return s


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_f1(a_pred, a_gold, tokenizer):
    a_pred = parse_generation(a_pred)
    gold_toks = tokenizer.encode(normalize_answer(a_gold))[1:]
    pred_toks = tokenizer.encode(normalize_answer(a_pred))[1:]
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def compute_rl(pred, gold, tokenizer=None):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rougeL = scorer.score(gold, pred)["rougeL"].fmeasure
    return rougeL


def code_sim_score(prediction, ground_truth, *args, **kwargs):
    all_lines = prediction.lstrip("\n").split("\n")
    prediction = ""
    for line in all_lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line):
            prediction = line
            break
    return fuzz.ratio(prediction, ground_truth) / 100


def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores_for_ground_truths.append(score)
    return max(scores_for_ground_truths)


def exact_match_score(prediction, ground_truth):
    flag = False
    choices = ["A", "B", "C", "D"]
    for char in normalize_answer(ground_truth):
        if char not in choices:
            flag = True
            break
    res = 0
    if not flag:
        if normalize_answer(prediction) == normalize_answer(ground_truth):
            res = 1
        elif set(normalize_answer(prediction)).issubset(set(normalize_answer(ground_truth))):
            res = 0.25
    else:
        try:
            pre = float(prediction)
            gt = float(ground_truth)
            res = int(pre == gt)
        except ValueError:
            if ground_truth.lower().replace(" ", "") in prediction.lower().replace(" ", ""):
                res = 1

    print(prediction, ground_truth, f"| score={res}")
    print("=" * 20)
    return res


def process_math(response):
    match = re.search(r"The answer is (\S+)", response)
    if not match:
        response = response.split("\n\n")[0]
        response = response.split(" ")[::-1]
        flag = False
        ret = ""
        for i in range(len(response)):
            s = response[i]
            for j in range(len(s)):
                if s[j].isdigit():
                    flag = True
                    ret = s
                    break
            if flag:
                break
    else:
        ret = match.group(1)
    ret1 = ""
    for i in range(len(ret)):
        if ret[i].isdigit():
            ret1 += ret[i]
        if ret[i] == ".":
            break
    return ret1


def compute_exam(prediction, gt, *args, **kwargs):
    prediction = process_math(prediction)
    return metric_max_over_ground_truths(exact_match_score, prediction, [gt])


def compute_substring_match(prediction, ground_truth, *args, **kwargs):
    """Check if normalized ground_truth appears as a substring in prediction."""
    pred_norm = normalize_answer(prediction).replace(" ", "")
    gt_norm = normalize_answer(ground_truth).replace(" ", "")
    if gt_norm and gt_norm in pred_norm:
        return 1.0
    return 0.0
