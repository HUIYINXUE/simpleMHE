from datasets import concatenate_datasets, load_dataset


def tokenize_example(task_name, tokenizer, example):
    if task_name in ['cola', 'sst2']:
        tokenized_example = tokenizer(example['sentence'], max_length=128,
                                      padding="max_length", truncation="longest_first")
    elif task_name == 'mnli':
        batched = list(map(lambda x, y: (x, y), example['premise'], example['hypothesis']))
        tokenized_example = tokenizer(batched, max_length=128,
                                      padding="max_length", truncation="longest_first")
    elif task_name == 'qnli':
        batched = list(map(lambda x, y: (x, y), example['question'], example['sentence']))
        tokenized_example = tokenizer(batched, max_length=128,
                                      padding="max_length", truncation="longest_first")
    elif task_name == 'qqp':
        batched = list(map(lambda x, y: (x, y), example['question1'], example['question2']))
        tokenized_example = tokenizer(batched, max_length=128,
                                      padding="max_length", truncation="longest_first")
    else:
        batched = list(map(lambda x, y: (x, y), example['sentence1'], example['sentence2']))
        tokenized_example = tokenizer(batched, max_length=128,
                                      padding="max_length", truncation="longest_first")
    return tokenized_example


def preproc_glue(task, tokenizer):  #
    #tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    if task == 'mnli':
        print("Preproc train set...")
        dataset = load_dataset("glue", "mnli")['train']
        train_dataset = dataset.map(lambda example: tokenize_example(task, tokenizer, example),
                                    batched=True, batch_size=5000, num_proc=int(6),
                                    load_from_cache_file=False)
        test_dataset = load_dataset("glue", "mnli")['validation_matched']
        test_dataset = test_dataset.map(lambda example: tokenize_example(task, tokenizer, example),
                                        batched=True, batch_size=5000, num_proc=int(6),
                                        load_from_cache_file=False)
        print("Preproc dev set...")
        dev_dataset = load_dataset("glue", "mnli")['validation_mismatched']
        dev_dataset = dev_dataset.map(lambda example: tokenize_example(task, tokenizer, example),
                                      batched=True, batch_size=5000, num_proc=int(6),
                                      load_from_cache_file=False)
        test_dataset = concatenate_datasets([dev_dataset, test_dataset])
        #dev_dataset = test_dataset
    else:
        print("Preproc train set...")
        dataset = load_dataset("glue", task)['train']
        train_dataset = dataset.map(lambda example: tokenize_example(task, tokenizer, example),
                                    batched=True, batch_size=5000, num_proc=int(6),
                                    load_from_cache_file=False)
        print("Preproc dev set...")
        dataset = load_dataset("glue", task)['validation']
        test_dataset = dataset.map(lambda example: tokenize_example(task, tokenizer, example),
                                   batched=True, batch_size=5000, num_proc=int(6),
                                   load_from_cache_file=False)
        if task == "rte":
            test_dataset = concatenate_datasets([test_dataset, test_dataset])
    return train_dataset, test_dataset
