from transformers import BatchEncoding
import torch

# for debugging
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO
)


class DataCollatorForGPT2CasualLM:
    """
    Data collator used for GPT2 casual language modeling.
    - collates batches of tensors, honoring their tokenizer's pad token
    - preprocesses batches for masked language modeling

    Reference:
        https://github.com/huggingface/transformers/blob/f744b81572e533af5a8469c2fba661c5972f2b66/src/transformers/data/data_collator.py#L118
    """
    def __init__(self):
        self.pad_token_id = 50256

    def __call__(self, examples):
        if not isinstance(examples[0], (dict, BatchEncoding)):
            examples = [vars(f) for f in examples]
        first = examples[0]
        batch = {}
        for k, v in first.items():
            if v is not None and not isinstance(v, str):
                if isinstance(v, torch.Tensor):
                    batch[k] = torch.stack([f[k] for f in examples])
                else:
                    batch[k] = torch.tensor([f[k] for f in examples])
        labels = batch['input_ids'].clone().detach()
        labels[labels == self.pad_token_id] = -100
        batch.update({'labels': labels})
        return batch
