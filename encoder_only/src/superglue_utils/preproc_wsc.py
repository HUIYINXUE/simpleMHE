from datasets import load_dataset
from transformers import BertTokenizerFast, PreTrainedTokenizerBase

from .retokenize import TokenAligner, process_wordpiece_tokens, bow_tag_tokens


def normalize_tokenizations(space_tokenization, target_tokenization):
    modified_space_tokenization = bow_tag_tokens(space_tokenization)
    modified_target_tokenization = ["##" + target_tokenization[0]] + target_tokenization[1:]
    modified_target_tokenization = process_wordpiece_tokens(modified_target_tokenization)
    return modified_space_tokenization, modified_target_tokenization


def aligner(text, span1_text, span2_text, span1_index, span2_index, tokenizer: PreTrainedTokenizerBase):
    """Normalizer and aligner for WordPiece tokenizer."""
    # cast to lower case
    space_tokenization = text.lower().split()
    target_tokenization = tokenizer.tokenize(text)
    normed_space_tokenization, normed_target_tokenization = normalize_tokenizations(
        space_tokenization, target_tokenization
    )
    assert len(normed_space_tokenization) == len(space_tokenization), "Sequence length changed after space tokenization being normed!!"
    assert len(normed_target_tokenization) == len(target_tokenization), "Sequence length changed after WordPiece tokenization being normed!!"
    aligner = TokenAligner(normed_space_tokenization, normed_target_tokenization)
    span1_token_count = len(span1_text.split())
    span2_token_count = len(span2_text.split())
    tmp_span_idx1 = aligner.project_token_span(span1_index, span1_index + span1_token_count)
    tmp_span_idx2 = aligner.project_token_span(span2_index, span2_index + span2_token_count)
    span_idxs = [[tmp_span_idx1[0] + 1, tmp_span_idx1[1]], [tmp_span_idx2[0] + 1, tmp_span_idx2[1]]]
    return span_idxs


def generate_span_idxs(tokenizer, example):
    spans = list(map(lambda x, y, z, m, n: aligner(x, y, z, m, n, tokenizer),
                     example['text'], example['span1_text'], example['span2_text'],
                     example['span1_index'], example['span2_index']
                     ))
    return {'spans': spans}


def tokenize_example(tokenizer, example, max_len):
    tokenized_example = tokenizer(example['text'], max_length=max_len, padding="max_length", truncation="longest_first")
    return tokenized_example


def preproc_superglue_wsc(tokenizer, max_len):
    train_dataset = load_dataset("super_glue", "wsc.fixed")['train']
    train_dataset = train_dataset.map(lambda example: tokenize_example(tokenizer, example, max_len),
                                      batched=True, batch_size=100, num_proc=6, load_from_cache_file=True)
    train_dataset = train_dataset.map(lambda example: generate_span_idxs(tokenizer, example),
                                      batched=True, batch_size=100, num_proc=6, load_from_cache_file=True)
    test_dataset = load_dataset("super_glue", "wsc.fixed")['validation']
    test_dataset = test_dataset.map(lambda example: tokenize_example(tokenizer, example, max_len),
                                    batched=True, batch_size=100, num_proc=6, load_from_cache_file=True)
    test_dataset = test_dataset.map(lambda example: generate_span_idxs(tokenizer, example),
                                    batched=True, batch_size=100, num_proc=6, load_from_cache_file=True)
    return train_dataset, test_dataset



