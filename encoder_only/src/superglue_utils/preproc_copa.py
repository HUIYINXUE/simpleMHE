from transformers import BertTokenizerFast, PreTrainedTokenizerBase
from datasets import load_dataset


_QUESTION_DICT = {
    "cause": "What was the cause of this?",
    "effect": "What happened as a result?"
}


def feature_flatten(example):
    batch = {}
    prompt = []
    choice = []
    label = []
    idx = []
    choice_idx = []
    for i in range(len(example['idx'])):
        prompt.append(example['premise'][i] + " " + _QUESTION_DICT[example['question'][i]])
        prompt.append(prompt[-1])
        idx.append(example['idx'][i])
        idx.append(idx[-1])
        choice.append(example['choice1'][i])
        choice.append(example['choice2'][i])
        choice_idx.append(0)
        choice_idx.append(1)
        if example['label'][i] == 0:
            label.append(1)
            label.append(0)
        else:
            label.append(0)
            label.append(1)
    batch['prompt'] = prompt
    batch['idx'] = idx
    batch['choice'] = choice
    batch['choice_idx'] = choice
    batch['label'] = label
    return batch

def tokenize_example_copa(example, tokenizer: PreTrainedTokenizerBase, max_len):
    prompt = example['premise'] + " " + _QUESTION_DICT[example['question']]
    paired_text = ([(prompt, example['choice1']), (prompt, example['choice2'])])
    tokenized_example = tokenizer(paired_text, max_length=max_len, padding="max_length", truncation="longest_first")
    example.update(tokenized_example)
    return example

def preproc_superglue_copa(tokenizer, max_len):
    train_dataset = load_dataset("super_glue", "copa")['train']
    train_dataset = train_dataset.map(lambda example: tokenize_example_copa(example, tokenizer, max_len),
                                      batched=False, num_proc=6, load_from_cache_file=True)

    test_dataset = load_dataset("super_glue", "copa")['validation']
    test_dataset = test_dataset.map(lambda example: tokenize_example_copa(example, tokenizer, max_len),
                                    batched=False, num_proc=6, load_from_cache_file=True)
    return train_dataset, test_dataset