import string

from transformers import BertTokenizerFast, PreTrainedTokenizerBase
from datasets import load_dataset

import re
from pathlib import Path
from argparse import ArgumentParser

parser = ArgumentParser(description="Preprocess ReCord dataset for bert tokenizer.")
parser.add_argument("-p", "--path", help="(str) Where to save?", default=None)
parser.add_argument("--disable_tqdm", help="(bool) If `True`, a progress bar will be disabled.",
                    default=False)
parser.add_argument("--n_worker", help="(int) how many processor for preprocessing?", default=1)
parser.add_argument("--max_length", help="(int) Max_length of the tokenizer.", default=512)
args = parser.parse_args()


def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace.
    From official ReCoRD eval script
    """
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


def feature_flatten(example):
    batch = {}
    passage_idx = []
    query_idx = []
    answers = []
    label = []
    passage = []
    query = []
    ents = []
    for i in range(len(example["passage"])):
        normed_answers = list(map(lambda x: normalize_answer(x), example["answers"][i]))
        for j in range(len(example["entities"][i])):
            passage.append(example["passage"][i])
            passage_idx.append(example["idx"][i]["passage"])
            query_idx.append(example["idx"][i]["query"])
            answers.append(normed_answers)
            ent = example["entities"][i][j]
            query.append(example["query"][i].replace("@placeholder", ent))
            ents.append(normalize_answer(ent))
            if normalize_answer(ent) in normed_answers:
                label.append(1)
            else:
                label.append(0)
    batch["passage_idx"] = passage_idx
    batch["query_idx"] = query_idx
    batch["answers"] = answers
    batch["label"] = label
    batch["passage"] = passage
    batch["query"] = query
    batch["entities"] = ents
    return batch


def tokenize_example(tokenizer, example):
    batched = list(map(lambda x, y: (x, y), example["passage"], example["query"]))
    tokenized_example = tokenizer(batched, max_length=int(args.max_length),
                                  padding="max_length", truncation="longest_first")
    return tokenized_example


def preproc_record(tokenizer):
    if args.path is None:
        raise ValueError("Please give an appropriate path!")
    token_save_path = Path(args.path)
    if token_save_path.exists() is False:
        token_save_path.mkdir()

    token_save_path = token_save_path / str("record")
    if token_save_path.exists() is False:
        token_save_path.mkdir()

    print("Preproc train set...")
    dataset = load_dataset("super_glue", "record", split="train")
    #dataset = load_dataset("super_glue", "record", split=f"train[0%:1%]")
    dataset = dataset.map(feature_flatten,
                          batched=True, batch_size=100, num_proc=int(args.n_worker),
                          remove_columns=["idx"])
    dataset = dataset.map(lambda example: tokenize_example(tokenizer, example),
                          batched=True, batch_size=1000, num_proc=int(args.n_worker))

    print("Saving the processed train set to disk...")
    task_save_path = token_save_path / str("train")
    if task_save_path.exists() is False:
        task_save_path.mkdir()
    dataset.save_to_disk(str(task_save_path))
    print("Done!")

    print("Preproc dev set...")
    dataset = load_dataset("super_glue", "record", split="validation")
    dataset = dataset.map(feature_flatten,
                          batched=True, batch_size=100, num_proc=int(args.n_worker),
                          remove_columns=["idx"])
    dataset = dataset.map(lambda example: tokenize_example(tokenizer, example),
                          batched=True, batch_size=1000, num_proc=int(args.n_worker))

    print("Saving the processed dev set to disk...")
    task_save_path = token_save_path / str("dev")
    if task_save_path.exists() is False:
        task_save_path.mkdir()
    dataset.save_to_disk(str(task_save_path))
    print("Done!")


if __name__ == "__main__":
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    preproc_record(tokenizer)
