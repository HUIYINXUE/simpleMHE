# simpleMHE
Code repo for **Pit One Against Many: Leveraging Attention-head Embeddings for Parameter-efficient Multi-head Attention** (2023.findings-emnlp.695)

## Core Dependencies
torch == 1.13
transformers == 4.36.0
datasets == 2.19.0

```NOTE: Codes are completed in 2023. If you have problem migrating it to other specific transformers version, please DM.```

## File Directory Overview


### encoder_only
  - corpus_utils (codes related to preprocessing)
  - src (codes for pretraining and finetuning)
    - bert_xx and modelx (models)
    - `pretrainer.py`
    - `tr_glue.py`
    - `tr_superglue_copa.py` (CoPA task)
    - `tr_superglue_wsc.py` (WSC task)
    - `tr_superglue_5.py` (other 5 tasks in SuperGLUE)

pretraining example:
```shell
python -m torch.distributed.launch \
--nproc_per_node=4 \
pretrainer.py \
--data_dir=/tmp/en_pt_${SLURM_JOB_ID} \
--do_train \
--learning_rate=1e-4 \
--weight_decay=0.01 \
--adam_epsilon=1e-8 \
--max_grad_norm=1.0 \
--max_steps=1000000 \
--warmup_steps=10000 \
--save_steps=100000 \
--save_interval=10000000 \
--seed=42 \
--dataloader_num_workers=4 \
--per_device_train_batch_size=32 \
--logging_steps=200 \
--output_dir=weights/ \
--overwrite_output_dir \
--logging_dir=log/ \
--disable_tqdm=True \
--prediction_loss_only \
--fp16 \
--model_type=model1_2p
```

### decoder_only
  - corpus_utils (codes related to preprocessing)
  - src (codes for pretraining and finetuning)
    - bert_xx and modelx (models)
    - `pretrainer.py`
    - `tr_glue.py`

### encoder_decoder
For Vanilla Transformer codes, please refer to `https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Transformers/tree/master`.
To train our models and baselines, please replace `MultiHeadAttention` class in `https://github.com/sgrvinod/a-PyTorch-Tutorial-to-Transformers/blob/master/model.py` with associated attention variants in `simpleMHE/encoder_decoder/attention2replace/xx.py`


## Model Alias in paper and code
| Paper   | encoder-only | decoder-only | encoder-decoder |
|---------| ------------ | ------------ | --------------- |
| SHA     | bert_sha | gpt_sha | trans_sha |
| MHA     | bert_mha | gpt_mha | trans_mha |
| EL-Att  | bert_el | gpt_el | trans_el |
| MQA     | bert_mhq | gpt_mhq | trans_mhq |
| SKV     | bert_21 | gpt_21 | trans_21 |
| FNet | fnet_model | NA | NA |
| Linear | linear_model | NA | NA |
| MHE-Add | model1_2p | model1 | model1 |
| MHE-Mul | model2_2p | model2 | model2 |





# How to cite this work
```
@inproceedings{xue-aletras-2023-pit,
    title = "Pit One Against Many: Leveraging Attention-head Embeddings for Parameter-efficient Multi-head Attention",
    author = "Xue, Huiyin  and
      Aletras, Nikolaos",
    editor = "Bouamor, Houda  and
      Pino, Juan  and
      Bali, Kalika",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2023",
    month = dec,
    year = "2023",
    address = "Singapore",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.findings-emnlp.695/",
    doi = "10.18653/v1/2023.findings-emnlp.695",
    pages = "10355--10373",
    abstract = "Scaling pre-trained language models has resulted in large performance gains in various natural language processing tasks but comes with a large cost in memory requirements. Inspired by the position embeddings in transformers, we aim to simplify and reduce the memory footprint of the multi-head attention (MHA) mechanism. We propose an alternative module that uses only a single shared projection matrix and multiple head embeddings (MHE), i.e. one per head. We empirically demonstrate that our MHE attention is substantially more memory efficient compared to alternative attention mechanisms while achieving high predictive performance retention ratio to vanilla MHA on several downstream tasks. MHE attention only requires a negligible fraction of additional parameters ($3nd$, where $n$ is the number of attention heads and $d$ the size of the head embeddings) compared to a single-head attention, while MHA requires $(3n^2-3n)d^2-3nd$ additional parameters."
}
```
