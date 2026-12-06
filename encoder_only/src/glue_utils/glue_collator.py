import torch
from transformers import BatchEncoding

# for debugging
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO
)


class GlueClassificationCollator:
    def __init__(self):
        pass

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
        return batch


class ExpandedGlueClassificationCollator:
    def __init__(self, nhead):
        self.nhead = nhead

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
        inputs = batch["input_ids"]
        n_sample = inputs.size()[0]
        inputs_insert = torch.arange(1, self.nhead + 1).expand(n_sample, self.nhead)
        inputs = torch.cat((inputs[:, :1], inputs_insert, inputs[:, 1:]), dim=1)
        if 'attention_mask' in batch:
            attention_mask = batch["attention_mask"]
            attention_insert = torch.ones((n_sample, self.nhead), dtype=torch.long)
            attention_mask = torch.cat((attention_mask[:, :1], attention_insert, attention_mask[:, 1:]), dim=1)
            batch["attention_mask"] = attention_mask
        batch["input_ids"] = inputs
        return batch


