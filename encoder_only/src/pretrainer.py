from transformers import TrainingArguments, BertConfig
from transformers import HfArgumentParser
from transformers import BertTokenizerFast
from transformers import set_seed
import transformers

from trainer import Trainer

from collator import DataCollatorForMaskedLanguageModeling

transformers.logging.set_verbosity_debug()

import datasets
from datasets import load_from_disk, concatenate_datasets

datasets.logging.set_verbosity(datasets.logging.ERROR)
from pathlib import Path
import time

from trainer import LoggingCallback
import logging
import os
import sys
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
        default="bert_mha",
        metadata={"help": "The type of a model. Choose one from"
                        + "`bert_mha`, "
                        + "`bert_sha`, "
                        + "`bert_mhq`, "
                        + "`bert_21`, "
                        + "`bert_el`, "
                        + "`model1`, "
                        + "`model2`, "
                        + "`model1_2p`, "
                        + "`model2_2p`, "
                        + "`linear`, "
                        + "`fnet`. "
                  }
    )

    mlm_prob: Optional[float] = field(
        default=0.15,
        metadata={"help": "[MLM] The ratio of masked tokens for MaskedLM."}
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


def bert_maskedlm():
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

    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    config = BertConfig(
        attention_probs_dropout_prob=0.1,
        gradient_checkpointing=False,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        hidden_size=768,
        initializer_range=0.02,
        intermediate_size=3072,
        layer_norm_eps=1e-5,
        max_position_embeddings=512,
        model_type="bert",
        num_attention_heads=12,
        num_hidden_layers=12,
        pad_token_id=0,
        type_vocab_size=1,
        vocab_size=30522
    )

    if args.model_type == 'bert_mha':
        from transformers import BertForMaskedLM
        if args.model_path is None:
            model = BertForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = BertConfig.from_pretrained(args.model_path)
            model = BertForMaskedLM.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'bert_sha':
        from bert_sha import BertForMaskedLM
        if args.model_path is None:
            model = BertForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = BertConfig.from_pretrained(args.model_path)
            model = BertForMaskedLM.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'bert_mhq':
        from bert_mhq import BertForMaskedLM
        if args.model_path is None:
            model = BertForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = BertConfig.from_pretrained(args.model_path)
            model = BertForMaskedLM.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'bert_21':
        from bert_21 import BertForMaskedLM
        if args.model_path is None:
            model = BertForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = BertConfig.from_pretrained(args.model_path)
            model = BertForMaskedLM.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'bert_el':
        from bert_el import BertForMaskedLM
        if args.model_path is None:
            model = BertForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = BertConfig.from_pretrained(args.model_path)
            model = BertForMaskedLM.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'model1':
        from model1 import BertForMaskedLM
        if args.model_path is None:
            model = BertForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = BertConfig.from_pretrained(args.model_path)
            model = BertForMaskedLM.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'model2':
        from model2 import BertForMaskedLM
        if args.model_path is None:
            model = BertForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = BertConfig.from_pretrained(args.model_path)
            model = BertForMaskedLM.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'model1_2p':
        from model1_2p import BertForMaskedLM
        if args.model_path is None:
            model = BertForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = BertConfig.from_pretrained(args.model_path)
            model = BertForMaskedLM.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'model2_2p':
        from model2_2p import BertForMaskedLM
        if args.model_path is None:
            model = BertForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = BertConfig.from_pretrained(args.model_path)
            model = BertForMaskedLM.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'linear':
        from linear_model import LinearForMaskedLM, LinearConfig
        config = LinearConfig(
            actual_seq_length=512,
            bos_token_id=101,
            eos_token_id=102,
            hidden_act="gelu",
            hidden_dropout_prob=0.1,
            hidden_size=768,
            initializer_range=0.02,
            intermediate_size=3072,
            layer_norm_eps=1e-5,
            max_position_embeddings=512,
            model_type="fnet",
            num_hidden_layers=12,
            pad_token_id=0,
            torch_dtype="float32",
            tpu_short_seq_length=512,
            type_vocab_size=1,
            use_latest=False,
            use_fft=True,
            use_tpu_fourier_optimizations=False,
            vocab_size=30522
        )
        if args.model_path is None:
            model = LinearForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = LinearConfig.from_pretrained(args.model_path)
            model = LinearForMaskedLM.from_pretrained(args.model_path, config=config)
    elif args.model_type == 'fnet':
        from fnet_model import FNetForMaskedLM, FNetConfig
        config = FNetConfig(
            actual_seq_length=512,
            bos_token_id=101,
            eos_token_id=102,
            hidden_act="gelu",
            hidden_dropout_prob=0.1,
            hidden_size=768,
            initializer_range=0.02,
            intermediate_size=3072,
            layer_norm_eps=1e-5,
            max_position_embeddings=512,
            model_type="fnet",
            num_hidden_layers=12,
            pad_token_id=0,
            torch_dtype="float32",
            tpu_short_seq_length=512,
            type_vocab_size=1,
            use_latest=False,
            use_fft=True,
            use_tpu_fourier_optimizations=False,
            vocab_size=30522
        )
        if args.model_path is None:
            model = FNetForMaskedLM(config=config)
            model.resize_token_embeddings(len(tokenizer))
            logger.info(config)
        else:
            config = FNetConfig.from_pretrained(args.model_path)
            model = FNetForMaskedLM.from_pretrained(args.model_path, config=config)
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
    data_collator = DataCollatorForMaskedLanguageModeling(
        tokenizer=tokenizer,
        mlm_prob=args.mlm_prob
    )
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
    bert_maskedlm()