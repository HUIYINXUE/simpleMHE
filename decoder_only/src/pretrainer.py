from transformers import TrainingArguments, GPT2Config
from transformers import HfArgumentParser
from transformers import GPT2TokenizerFast
from transformers import set_seed
import transformers

from trainer import Trainer

from collator import DataCollatorForGPT2CasualLM

transformers.logging.set_verbosity_debug()

import datasets
from datasets import load_from_disk, concatenate_datasets

datasets.logging.set_verbosity(datasets.logging.ERROR)
from pathlib import Path
import time

from trainer import LoggingCallback
import logging
import os
import  sys
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class AdditionalArguments:
    """Define additional arguments that are not included in `TrainingArguments`."""

    data_dir: str = field(
        metadata={"help": "Path to a processed dataset for pre-training"}
    )

    model_path: Optional[str] = field(
        default=None,
        metadata={"help": "Local path to the model if the model to train has been instantiated from a local path."
                          + "If present, training will resume from the optimizer/scheduler states loaded here."}
    )

    hidden_size: int = field(
        default=768,
        metadata={"help": "Dimensionality of the encoder layers and the pooler layer."}
    )

    num_hidden_layers: int = field(
        default=12,
        metadata={"help": "Number of hidden layers in the Transformer encoder."}
    )

    num_hidden_heads: int = field(
        default=12,
        metadata={"help": "Number of attention heads for each attention layer in the Transformer encoder."}
    )

    intermediate_size: int = field(
        default=3072,
        metadata={"help": "Dimensionality of the intermediate (feed-forward) layer in the Transformer encoder."}
    )

    attention_probs_dropout_prob: float = field(
        default=0.1,
        metadata={"help": "The dropout ratio for the attention probabilities."}
    )

    hidden_dropout_prob: float = field(
        default=0.1,
        metadata={"help": "The dropout probability for all fully connected layers in the embeddings, encoder, and pooler."}
    )

    model_type: Optional[str] = field(
        default="gpt_mha",
        metadata={"help": "The type of a model. Choose one from"
                        + "`gpt_mha`, "
                        + "`gpt_sha`, "
                        + "`gpt_mhq`, "
                        + "`gpt_21`, "
                        + "`gpt_el`, "
                        + "`model1`, "
                        + "`model2`. "
                  }
    )


    save_interval: Optional[float] = field(
        default=14400.0,
        metadata={"help": "An interval to save weights in seconds."}
    )


# See all possible arguments in src/transformers/training_args.py
# or by passing the --help flag to this script.
parser = HfArgumentParser((AdditionalArguments, TrainingArguments))
args, training_args = parser.parse_args_into_dataclasses()

# Setup logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
)
logger.warning(
    "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
    training_args.local_rank,
    training_args.device,
    training_args.n_gpu,
    bool(training_args.local_rank != -1),
    training_args.fp16
)


def gpt_lm():
    """Pre-train a Bert model with masked language modeling.

    Notes:
        * To see possible args, please run `python pretrainer.py --help`
        * To monitor training, run `tensorboard --logdir=/path/to/logging_dir/`
    References:
        https://huggingface.co/transformers/main_classes/trainer.html#transformers.TrainingArguments
    """

    set_seed(training_args.seed)
    # build a base model
    logger.info("Building a model...")

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    config = GPT2Config(
        vocab_size=50257,
        n_positions=512,
        n_ctx=512,
        n_embd=768,
        n_layer=12,
        n_head=12,
        n_inner=3072,
        activation_function="gelu",
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
        summary_type="cls_index",
        summary_activation="tanh",
        summary_use_proj = True,
        summary_proj_to_labels=True,
        summary_first_dropout=0.1,
        gradient_checkpointing=False
    )

    if args.model_type == 'gpt_mha':
        from transformers import GPT2LMHeadModel
        if args.model_path is None:
            model = GPT2LMHeadModel(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = GPT2Config.from_pretrained(args.model_path)
            model = GPT2LMHeadModel.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'gpt_sha':
        from gpt_sha import GPT2LMHeadModel
        if args.model_path is None:
            model = GPT2LMHeadModel(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = GPT2Config.from_pretrained(args.model_path)
            model = GPT2LMHeadModel.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'gpt_mhq':
        from gpt_mhq import GPT2LMHeadModel
        if args.model_path is None:
            model = GPT2LMHeadModel(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = GPT2Config.from_pretrained(args.model_path)
            model = GPT2LMHeadModel.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'gpt_21':
        from gpt_21 import GPT2LMHeadModel
        if args.model_path is None:
            model = GPT2LMHeadModel(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = GPT2Config.from_pretrained(args.model_path)
            model = GPT2LMHeadModel.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'gpt_el':
        from gpt_el import GPT2LMHeadModel
        if args.model_path is None:
            model = GPT2LMHeadModel(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = GPT2Config.from_pretrained(args.model_path)
            model = GPT2LMHeadModel.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'model1':
        from model1 import GPT2LMHeadModel
        if args.model_path is None:
            model = GPT2LMHeadModel(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = GPT2Config.from_pretrained(args.model_path)
            model = GPT2LMHeadModel.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'model2':
        from model2 import GPT2LMHeadModel
        if args.model_path is None:
            model = GPT2LMHeadModel(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = GPT2Config.from_pretrained(args.model_path)
            model = GPT2LMHeadModel.from_pretrained(args.model_path, config=config)
    else:
        raise NotImplementedError

    logger.info(f"Save a checkpoint every {training_args.save_steps} steps.")
    logger.info(f"Logging every {training_args.logging_steps} steps.")

    # load datasets
    logger.info("Load the processed dataset...")
    if Path(args.data_dir).exists() is False:
        raise FileNotFoundError("The specified dataset path does not exist!")
    file_list = sorted([i for i in Path(args.data_dir).iterdir()])
    full_dataset = concatenate_datasets(list(map(lambda x: load_from_disk(x), file_list)))
    full_dataset.set_format(columns=['input_ids', 'attention_mask'])
    full_dataset = full_dataset.shuffle(seed=training_args.seed)

    # set up a trainer
    data_collator = DataCollatorForGPT2CasualLM()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=full_dataset,
        data_collator=data_collator
    )

    # Add a callback
    trainer.add_callback(
        LoggingCallback(save_interval=args.save_interval)
    )

    # training
    # if `model_path` is not None, training will resume from the given checkpoint.
    logger.info("Training a model...")
    start_time = time.time()
    trainer.train(model_path=args.model_path)
    train_time = time.time() - start_time
    logger.info(f"Training time: {train_time}")

    # save final weights
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    gpt_lm()