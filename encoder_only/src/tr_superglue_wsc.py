import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np
import torch
from torch import nn
from pathlib import Path

from transformers import BertConfig, EvalPrediction
from transformers import BertTokenizerFast

from trainer import Trainer

from transformers import GlueDataTrainingArguments as DataTrainingArguments
from transformers import (
    HfArgumentParser,
    TrainingArguments,
    glue_output_modes,
    set_seed
)

import transformers
transformers.logging.set_verbosity_debug()

from torch.utils.tensorboard import SummaryWriter
from trainer import EarlyStoppingCallback
from glue_utils import GlueClassificationCollator
from superglue_utils import preproc_superglue_wsc
from ext import SelfAttentiveSpanExtractor
from transformers.modeling_outputs import SequenceClassifierOutput


import datetime
run_start_time = datetime.datetime.today().strftime('%Y-%m-%d_%H-%M-%S')
logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune from.
    """
    model_path: str = field(
        default=None, metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    patience: int = field(
        default=5, metadata={"help": "Patience value for early stopping."}
    )
    checkpoint_model_name_or_path: Optional[str] = field(
        default=None, metadata={"help": "Path to checkpoint."}
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None, metadata={"help": "Where do you want to store the pretrained models downloaded from s3"}
    )
    freeze_pretrained_weights: Optional[bool] = field(
        default=False, metadata={"help": "If `True`, pre-trained weights will not be fine-tuned."}
    )
    model_type: Optional[str] = field(
        default="bert_mha",
        metadata={"help": "Model type: `bert_mha` or `bert_sha`, `bert_mhq`, `bert_21`, `bert_el`, " \
                          + "`model1`, `model2`, `model1_2p`, `model2_2p`, `linear`, `fnet`"}
    )


class SpanComparisonHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_spans = 2
        self.num_labels = config.num_labels
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.span_attention_extractor = SelfAttentiveSpanExtractor(config.hidden_size)
        self.classifier = nn.Linear(config.hidden_size * self.num_spans, self.num_labels)

    def forward(self, unpooled, spans):
        span_embeddings = self.span_attention_extractor(unpooled, spans)
        span_embeddings = span_embeddings.view(-1, self.num_spans * self.hidden_size)
        span_embeddings = self.dropout(span_embeddings)
        logits = self.classifier(span_embeddings)
        return logits




class SuperGlueWscTrainer(Trainer):
    def create_optimizer_and_scheduler(self, num_training_steps: int):
        """
        Setup the optimizer and the learning rate scheduler.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through :obj:`optimizers`, or subclass and override this method in a subclass.
        """
        if self.optimizer is None:
            no_decay = ["bias", "LayerNorm.weight"]
            optimizer_grouped_parameters = [
                {
                    "params": [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
                    "weight_decay": 0.0,
                },
            ]

            self.optimizer = transformers.AdamW(
                optimizer_grouped_parameters,
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
            )
        if self.lr_scheduler is None:
            self.lr_scheduler = transformers.get_cosine_with_hard_restarts_schedule_with_warmup(
                self.optimizer, num_warmup_steps=int(num_training_steps * 0.06), num_training_steps=num_training_steps,
                num_cycles=5
            )


def each_tr(seed):
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    training_args.output_dir = training_args.output_dir + "--" + str(seed)
    training_args.logging_dir = training_args.logging_dir + "--" + str(seed)

    if (
            os.path.exists(training_args.output_dir)
            and os.listdir(training_args.output_dir)
            and training_args.do_train
            and not training_args.overwrite_output_dir
    ):
        raise ValueError(
            f"Output directory ({training_args.output_dir}) already exists and is not empty. Use --overwrite_output_dir to overcome."
        )

    # Setup logging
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
        training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)

    # Set seed
    set_seed(seed)

    num_labels = 2
    output_mode = "classification"
    report_metrics = "eval_acc"
    eval_interval_steps = 11

    set_seed(seed)

    if model_args.model_type == 'bert_mha':
        from transformers import BertModel, BertPreTrainedModel
        config = BertConfig.from_pretrained(model_args.model_path,
                                            num_labels=num_labels,
                                            finetuning_task=data_args.task_name)
    elif model_args.model_type == 'bert_sha':
        from bert_sha import BertModel, BertPreTrainedModel
        config = BertConfig.from_pretrained(model_args.model_path,
                                            num_labels=num_labels,
                                            finetuning_task=data_args.task_name)
    elif model_args.model_type == 'bert_mhq':
        from bert_mhq import BertModel, BertPreTrainedModel
        config = BertConfig.from_pretrained(model_args.model_path,
                                            num_labels=num_labels,
                                            finetuning_task=data_args.task_name)
    elif model_args.model_type == 'bert_21':
        from bert_21 import BertModel, BertPreTrainedModel
        config = BertConfig.from_pretrained(model_args.model_path,
                                            num_labels=num_labels,
                                            finetuning_task=data_args.task_name)
    elif model_args.model_type == 'bert_el':
        from bert_el import BertModel, BertPreTrainedModel
        config = BertConfig.from_pretrained(model_args.model_path,
                                            num_labels=num_labels,
                                            finetuning_task=data_args.task_name)
    elif model_args.model_type == 'model1':
        from model1 import BertModel, BertPreTrainedModel
        config = BertConfig.from_pretrained(model_args.model_path,
                                            num_labels=num_labels,
                                            finetuning_task=data_args.task_name)
    elif model_args.model_type == 'model2':
        from model2 import BertModel, BertPreTrainedModel
        config = BertConfig.from_pretrained(model_args.model_path,
                                            num_labels=num_labels,
                                            finetuning_task=data_args.task_name)
    elif model_args.model_type == 'model1_2p':
        from model1_2p import BertModel, BertPreTrainedModel
        config = BertConfig.from_pretrained(model_args.model_path,
                                            num_labels=num_labels,
                                            finetuning_task=data_args.task_name)
    elif model_args.model_type == 'model2_2p':
        from model2_2p import BertModel, BertPreTrainedModel
        config = BertConfig.from_pretrained(model_args.model_path,
                                            num_labels=num_labels,
                                            finetuning_task=data_args.task_name)
    elif model_args.model_type == 'linear':
        from linear_model import LinearModel, LinearPreTrainedModel, LinearConfig
        config = LinearConfig.from_pretrained(model_args.model_path,
                                              num_labels=num_labels,
                                              finetuning_task=data_args.task_name)
    elif model_args.model_type == 'fnet':
        from fnet_model import FNetModel, FNetPreTrainedModel, FNetConfig
        config = FNetConfig.from_pretrained(model_args.model_path,
                                            num_labels=num_labels,
                                            finetuning_task=data_args.task_name)
    else:
        raise NotImplementedError

    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

    if model_args.model_type == 'linear':
        class LinearSpanComparisonModel(LinearPreTrainedModel):
            authorized_unexpected_keys = [r"pooler"]
            authorized_missing_keys = [r"position_ids"]

            def __init__(self, config):
                super().__init__(config)
                self.num_labels = config.num_labels
                self.linear = LinearModel(config, add_pooling_layer=False)
                self.head = SpanComparisonHead(config)
                self.init_weights()

            def forward(self,
                        input_ids=None,
                        token_type_ids=None,
                        position_ids=None,
                        inputs_embeds=None,
                        labels=None,
                        output_hidden_states=None,
                        return_dict=None,
                        spans=None
                        ):
                return_dict = return_dict if return_dict is not None else self.config.use_return_dict
                encoder_output = self.linear(
                    input_ids,
                    token_type_ids=token_type_ids,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict
                )
                logits = self.head(unpooled=encoder_output[0], spans=spans)
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(
                    logits.view(-1, self.num_labels),
                    labels.view(-1)
                )
                if not return_dict:
                    output = (logits,) + encoder_output[2:]
                    return ((loss,) + output) if loss is not None else output

                return SequenceClassifierOutput(
                    loss=loss,
                    logits=logits,
                    hidden_states=encoder_output.hidden_states,
                    attentions=encoder_output.attentions,
                )

        model = LinearSpanComparisonModel.from_pretrained(model_args.model_path, config=config)

    elif model_args.model_type == 'fnet':
        class FNetSpanComparisonModel(FNetPreTrainedModel):
            authorized_unexpected_keys = [r"pooler"]
            authorized_missing_keys = [r"position_ids"]

            def __init__(self, config):
                super().__init__(config)
                self.num_labels = config.num_labels
                self.fnet = FNetModel(config, add_pooling_layer=False)
                self.head = SpanComparisonHead(config)
                self.init_weights()

            def forward(self,
                        input_ids=None,
                        token_type_ids=None,
                        position_ids=None,
                        inputs_embeds=None,
                        labels=None,
                        output_hidden_states=None,
                        return_dict=None,
                        spans=None
                        ):
                return_dict = return_dict if return_dict is not None else self.config.use_return_dict
                encoder_output = self.fnet(
                    input_ids,
                    token_type_ids=token_type_ids,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict
                )
                logits = self.head(unpooled=encoder_output[0], spans=spans)
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(
                    logits.view(-1, self.num_labels),
                    labels.view(-1)
                )
                if not return_dict:
                    output = (logits,) + encoder_output[2:]
                    return ((loss,) + output) if loss is not None else output

                return SequenceClassifierOutput(
                    loss=loss,
                    logits=logits,
                    hidden_states=encoder_output.hidden_states,
                    attentions=encoder_output.attentions,
                )

        model = FNetSpanComparisonModel.from_pretrained(model_args.model_path, config=config)

    else:
        class BertSpanComparisonModel(BertPreTrainedModel):
            authorized_unexpected_keys = [r"pooler"]
            authorized_missing_keys = [r"position_ids"]

            def __init__(self, config):
                super().__init__(config)
                self.num_labels = config.num_labels
                self.bert = BertModel(config, add_pooling_layer=False)
                self.head = SpanComparisonHead(config)
                self.init_weights()

            def forward(self,
                        input_ids=None,
                        attention_mask=None,
                        token_type_ids=None,
                        position_ids=None,
                        head_mask=None,
                        inputs_embeds=None,
                        labels=None,
                        output_attentions=None,
                        output_hidden_states=None,
                        return_dict=None,
                        spans=None
                        ):
                return_dict = return_dict if return_dict is not None else self.config.use_return_dict
                encoder_output = self.bert(
                    input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    position_ids=position_ids,
                    head_mask=head_mask,
                    inputs_embeds=inputs_embeds,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict
                )
                logits = self.head(unpooled=encoder_output[0], spans=spans)
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(
                    logits.view(-1, self.num_labels),
                    labels.view(-1)
                )
                if not return_dict:
                    output = (logits,) + encoder_output[2:]
                    return ((loss,) + output) if loss is not None else output

                return SequenceClassifierOutput(
                    loss=loss,
                    logits=logits,
                    hidden_states=encoder_output.hidden_states,
                    attentions=encoder_output.attentions,
                )

        model = BertSpanComparisonModel.from_pretrained(model_args.model_path, config=config)


    if model_args.model_type in ['linear', 'fnet']:
        train_dataset, test_dataset = preproc_superglue_wsc(tokenizer=tokenizer, max_len=512)
        train_dataset.remove_columns_(['token_type_ids', 'attention_mask'])
        test_dataset.remove_columns_(['token_type_ids', 'attention_mask'])
        train_dataset.rename_column_('label', 'labels')
        test_dataset.rename_column_('label', 'labels')
        eval_dataset = test_dataset
    else:
        train_dataset, test_dataset = preproc_superglue_wsc(tokenizer=tokenizer, max_len=256)
        train_dataset.remove_columns_(['token_type_ids', 'attention_mask'])
        test_dataset.remove_columns_(['token_type_ids', 'attention_mask'])
        train_dataset.rename_column_('label', 'labels')
        test_dataset.rename_column_('label', 'labels')
        eval_dataset = test_dataset

    data_collator = GlueClassificationCollator()


    def build_compute_metrics_fn(task_name: str) -> Callable[[EvalPrediction], Dict]:
        def compute_metrics_fn(p: EvalPrediction):
            preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
            preds = np.argmax(preds, axis=1)
            acc = (preds == p.label_ids).mean()
            return {"acc": acc}
        return compute_metrics_fn


    # Initialize our Trainer
    tb_writer = SummaryWriter(training_args.logging_dir)
    trainer = SuperGlueWscTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tb_writer=tb_writer,
        compute_metrics=build_compute_metrics_fn(data_args.task_name),
        data_collator=data_collator
    )
    trainer.add_callback(
        EarlyStoppingCallback(
            patience=8,
            metric_name=report_metrics,
            objective_type="maximize"
        )
    )

    if training_args.do_train:
        trainer.train(model_path=None)
        trainer.save_model()

    if model_args.freeze_pretrained_weights:
        logger.info("Fine-tuned only a linear layer!")
    else:
        logger.info("Fine-tuned all layers!")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total # of trainable params: {total_params}")


    eval_results = {}
    logger.info("*** Evaluate ***")
    trainer.compute_metrics = build_compute_metrics_fn(data_args.task_name)
    eval_result = trainer.evaluate(eval_dataset=eval_dataset)

    output_eval_file = os.path.join(
        training_args.output_dir, f"eval_results_{data_args.task_name}--{seed}.txt"
    )
    if trainer.is_world_master():
        with open(output_eval_file, "w") as writer:
            logger.info("***** Eval results {} *****".format(data_args.task_name))
            for key, value in eval_result.items():
                logger.info(" %s = %s", key, value)
                writer.write("%s = %s\n" % (key, value))
    eval_results.update(eval_result)

    predict_results = {}
    logger.info("*** Predict ***")
    trainer.compute_metrics = build_compute_metrics_fn(data_args.task_name)
    predict_result = trainer.evaluate(eval_dataset=test_dataset)
    output_eval_file = os.path.join(
        training_args.output_dir, f"test_results_{data_args.task_name}--{seed}.txt"
    )
    if trainer.is_world_master():
        with open(output_eval_file, "w") as writer:
            logger.info("***** Test results {} *****".format(data_args.task_name))
            for key, value in predict_result.items():
                logger.info(" %s = %s", key, value)
                writer.write("%s = %s\n" % (key, value))
    predict_results.update(predict_result)

    output_all_file = os.path.join(
        training_args.output_dir.split('--')[0], f"all_results_{data_args.task_name}--{seed}.txt"
    )

    return training_args.output_dir.split('--')[0], output_all_file, \
        eval_results[report_metrics], \
        predict_results[report_metrics]


if __name__ == "__main__":
    results_table = []
    for i in range(500, 2000, 500):
        output_dir, output_all_file, eval_results, predict_results = each_tr(i)
        results_table.append((eval_results, predict_results))
    res = []
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    with open(output_all_file, "w") as writer:
        for j in results_table:
            res.append(j[1])
            writer.write("%s , %s\n" % j)
        writer.write("%.1f\n" % round(np.mean(res)*100, 2))
        writer.write("%.2f\n" % round(np.std(res)*100, 2))