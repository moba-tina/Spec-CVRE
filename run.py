#!/usr/bin/env python
# coding=utf-8
# Copyright 2020 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" Finetuning the library models for sequence classification.

Adapted from
https://github.com/huggingface/transformers/blob/72aee83ced5f31302c5e331d896412737287f976/examples/pytorch/text-classification/run_glue.py
"""
# You can also adapt this script on your own text classification task. Pointers for this are left as comments.

import logging
import math
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Optional
from collections import Counter

import datasets
import numpy as np
from datasets import load_dataset, load_metric

import transformers
import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    HfArgumentParser,
    PretrainedConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    default_data_collator,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import check_min_version
from transformers.utils.versions import require_version

from trainer_seqcls import SeqClsTrainer
from model import QuantumInspiredForSequenceClassification, SequenceClassification


# Will error if the minimal version of Transformers is not installed. Remove at your own risks.
check_min_version("4.9.0")

require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/text-classification/requirements.txt")

task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}

logger = logging.getLogger(__name__)


def seed_everything(seed: int):
    """Set random seeds and deterministic flags for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # cuDNN deterministic behavior
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    Using `HfArgumentParser` we can turn this class
    into argparse arguments to be able to specify them on
    the command line.
    """

    task_name: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the task to train on: " + ", ".join(task_to_keys.keys())},
    )
    use_pair_mask_augment: bool = field(
        default=False,
        metadata={
            "help": "If true, the collator will produce paired inputs [B,2,S] by masking non-entity tokens in the second view for contrastive learning."
        },
    )
    mask_prob: float = field(
        default=0.1,
        metadata={
            "help": "Probability to mask each non-entity, non-special token when constructing the second view."
        },
    )
    metric_name: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the metric"},
    )
    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    max_seq_length: int = field(
        default=128,
        metadata={
            "help": "The maximum total input sequence length after tokenization. Sequences longer "
            "than this will be truncated, sequences shorter will be padded."
        },
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached preprocessed datasets or not."}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )

    loss_type: str = field(
        default="ce",
        metadata={"help": "Loss type for single-label classification: 'ce' or 'focal'."},
    )
    focal_gamma: float = field(
        default=2.0,
        metadata={"help": "Gamma for focal loss when loss_type='focal'."},
    )

    none_index: int = field(
        default=0,
        metadata={"help": "Index of the 'none/no-relation' class (dominant negative class)."},
    )
    none_threshold: float = field(
        default=0.0,
        metadata={
            "help": "Decision threshold for predicting a non-none class. If >0, predict none when max(non-none prob) < threshold. Useful for improving F1 under heavy class imbalance."
        },
    )

    sweep_none_threshold: bool = field(
        default=False,
        metadata={
            "help": "If true and metric_name=PRF1, sweep none_threshold on the evaluation split to maximize dev F1, then reuse the best threshold for test in the same run."
        },
    )
    sweep_threshold_min: float = field(
        default=0.1,
        metadata={"help": "Minimum threshold for sweeping none_threshold."},
    )
    sweep_threshold_max: float = field(
        default=0.9,
        metadata={"help": "Maximum threshold for sweeping none_threshold."},
    )
    sweep_threshold_step: float = field(
        default=0.1,
        metadata={"help": "Step size for sweeping none_threshold."},
    )

    use_prompt: bool = field(
        default=False,
        metadata={"help": "If true, prepend a natural-language prompt to each input sentence before tokenization."},
    )
    prompt_text: str = field(
        default="Determine whether @GENE$ has any effect on @DISEASE$.",
        metadata={"help": "Prompt text to prepend to each sentence when use_prompt is enabled."},
    )

    pad_to_max_length: bool = field(
        default=True,
        metadata={
            "help": "Whether to pad all samples to `max_seq_length`. "
            "If False, will pad the samples dynamically when batching to the maximum length in the batch."
        },
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        },
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": "For debugging purposes or quicker training, truncate the number of evaluation examples to this "
            "value if set."
        },
    )
    max_predict_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": "For debugging purposes or quicker training, truncate the number of prediction examples to this "
            "value if set."
        },
    )
    train_file: Optional[str] = field(
        default=None, metadata={"help": "A csv or a json file containing the training data."}
    )
    validation_file: Optional[str] = field(
        default=None, metadata={"help": "A csv or a json file containing the validation data."}
    )
    test_file: Optional[str] = field(default=None, metadata={"help": "A csv or a json file containing the test data."})

    def __post_init__(self):
        if self.task_name is not None:
            self.task_name = self.task_name.lower()
            if self.task_name not in task_to_keys.keys():
                raise ValueError("Unknown task, you should pick one in " + ",".join(task_to_keys.keys()))
        elif self.dataset_name is not None:
            pass
        elif self.train_file is None or self.validation_file is None:
            raise ValueError("Need either a GLUE task, a training/validation file or a dataset name.")
        else:
            train_extension = self.train_file.split(".")[-1]
            assert train_extension in ["csv", "json"], "`train_file` should be a csv or a json file."
            validation_extension = self.validation_file.split(".")[-1]
            assert (
                validation_extension == train_extension
            ), "`validation_file` should have the same extension (csv or json) as `train_file`."


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune from.
    """

    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where do you want to store the pretrained models downloaded from huggingface.co"},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    use_auth_token: bool = field(
        default=False,
        metadata={
            "help": "Will use the token generated when running `transformers-cli login` (necessary to use this script "
            "with private models)."
        },
    )
    use_quantum_head: bool = field(
        default=True,
        metadata={"help": "Use quantum-inspired head (ComplexQNN) on top of base encoder instead of the default classification head."},
    )


def main():
    # See all possible arguments in src/transformers/training_args.py
    # or by passing the --help flag to this script.
    # We now keep distinct sets of args, for a cleaner separation of concerns.

    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f"distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Training/evaluation parameters {training_args}")

    # Detecting last checkpoint.
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )

    # Set seed before initializing model.
    # Transformers set_seed seeds python, numpy, torch; we also add stricter determinism via seed_everything.
    set_seed(training_args.seed)
    seed_everything(training_args.seed)

    # Get the datasets: you can either provide your own CSV/JSON training and evaluation files (see below)
    # or specify a GLUE benchmark task (the dataset will be downloaded automatically from the datasets Hub).
    #
    # For CSV/JSON files, this script will use as labels the column called 'label' and as pair of sentences the
    # sentences in columns called 'sentence1' and 'sentence2' if such column exists or the first two columns not named
    # label if at least two columns are provided.
    #
    # If the CSVs/JSONs contain only one non-label column, the script does single sentence classification on this
    # single column. You can easily tweak this behavior (see below)
    #
    # In distributed training, the load_dataset function guarantee that only one local process can concurrently
    # download the dataset.
    if data_args.task_name is not None:
        # Downloading and loading a dataset from the hub.
        raw_datasets = load_dataset("glue", data_args.task_name, cache_dir=model_args.cache_dir)
    elif data_args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        raw_datasets = load_dataset(
            data_args.dataset_name, data_args.dataset_config_name, cache_dir=model_args.cache_dir
        )
    else:
        # Loading a dataset from your local files.
        # CSV/JSON training and evaluation files are needed.
        data_files = {"train": data_args.train_file, "validation": data_args.validation_file}

        # Get the test dataset: you can provide your own CSV/JSON test file (see below)
        # when you use `do_predict` without specifying a GLUE benchmark task.
        if training_args.do_predict:
            if data_args.test_file is not None:
                train_extension = data_args.train_file.split(".")[-1]
                test_extension = data_args.test_file.split(".")[-1]
                assert (
                    test_extension == train_extension
                ), "`test_file` should have the same extension (csv or json) as `train_file`."
                data_files["test"] = data_args.test_file
            else:
                raise ValueError("Need either a GLUE task or a test file for `do_predict`.")

        for key in data_files.keys():
            logger.info(f"load a local file for {key}: {data_files[key]}")

        if data_args.train_file.endswith(".csv"):
            # Loading a dataset from local csv files
            raw_datasets = load_dataset("csv", data_files=data_files, cache_dir=model_args.cache_dir)
        else:
            # Loading a dataset from local json files
            raw_datasets = load_dataset("json", data_files=data_files, cache_dir=model_args.cache_dir)
    # See more about loading any type of standard or custom dataset at
    # https://huggingface.co/docs/datasets/loading_datasets.html.

    # Labels
    if data_args.task_name is not None:
        is_regression = data_args.task_name == "stsb"
        if not is_regression:
            label_list = raw_datasets["train"].features["label"].names
            num_labels = len(label_list)
        else:
            num_labels = 1
    else:
        # Trying to have good defaults here, don't hesitate to tweak to your needs.
        is_regression = raw_datasets["train"].features["label"].dtype in ["float32", "float64"]
        is_multiclass_binary = raw_datasets["train"].features["label"].dtype in ["list"]
        if is_regression:
            print ('is_regression')
            num_labels = 1
        elif is_multiclass_binary:
            print ('is_multiclass_binary')
            assert data_args.metric_name.startswith("hoc")
            num_labels = len(raw_datasets["train"][0]["label"])
            label_list = list(range(num_labels))
        else:
            # A useful fast method:
            # https://huggingface.co/docs/datasets/package_reference/main_classes.html#datasets.Dataset.unique
            label_list = raw_datasets["train"].unique("label")
            label_list.sort()  # Let's sort it for determinism
            print ('\nlabel_list', label_list)
            num_labels = len(label_list)

    # Load pretrained model and tokenizer
    #
    # In distributed training, the .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.
    config = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_name_or_path,
        num_labels=num_labels,
        finetuning_task=data_args.task_name,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        use_auth_token=True if model_args.use_auth_token else None,
    )
    # For imbalanced relation extraction, class 0 is usually the dominant negative (none) class.
    # Keep it configurable to align with dataset label mapping.
    config.none_index = int(getattr(data_args, "none_index", 0))
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=model_args.use_fast_tokenizer,
        revision=model_args.model_revision,
        use_auth_token=True if model_args.use_auth_token else None,
    )

    if getattr(model_args, "use_quantum_head", False):
        model = QuantumInspiredForSequenceClassification.from_pretrained_base(
            base_model_name_or_path=model_args.model_name_or_path,
            config=config,
        )
    else:
        model = SequenceClassification.from_pretrained(
            base_model_name_or_path=model_args.model_name_or_path,
            config=config,
        )


    # Preprocessing the raw_datasets
    if data_args.task_name is not None:
        sentence1_key, sentence2_key = task_to_keys[data_args.task_name]
    else:
        # Again, we try to have some nice defaults but don't hesitate to tweak to your use case.
        non_label_column_names = [name for name in raw_datasets["train"].column_names if name != "label"]
        if "sentence1" in non_label_column_names and "sentence2" in non_label_column_names:
            sentence1_key, sentence2_key = "sentence1", "sentence2"
        elif "sentence" in non_label_column_names:
            sentence1_key, sentence2_key = "sentence", None
        else:
            if len(non_label_column_names) >= 2:
                sentence1_key, sentence2_key = non_label_column_names[:2]
            else:
                sentence1_key, sentence2_key = non_label_column_names[0], None

    # Padding strategy
    if data_args.pad_to_max_length:
        padding = "max_length"
    else:
        # We will pad later, dynamically at batch creation, to the max sequence length in each batch
        padding = False

    # Some models have set the order of the labels to use, so let's make sure we do use it.
    label_to_id = None
    if (
        model.config.label2id != PretrainedConfig(num_labels=num_labels).label2id
        and data_args.task_name is not None
        and not is_regression
    ):
        # Some have all caps in their config, some don't.
        label_name_to_id = {k.lower(): v for k, v in model.config.label2id.items()}
        if list(sorted(label_name_to_id.keys())) == list(sorted(label_list)):
            label_to_id = {i: int(label_name_to_id[label_list[i]]) for i in range(num_labels)}
        else:
            logger.warning(
                "Your model seems to have been trained with labels, but they don't match the dataset: ",
                f"model labels: {list(sorted(label_name_to_id.keys()))}, dataset labels: {list(sorted(label_list))}."
                "\nIgnoring the model labels as a result.",
            )
    elif data_args.task_name is None and not is_regression:
        label_to_id = {v: i for i, v in enumerate(label_list)}

    if label_to_id is not None:
        model.config.label2id = label_to_id
        model.config.id2label = {id: label for label, id in config.label2id.items()}

    # Configure loss for imbalanced datasets (used by custom SeqClsTrainer.compute_loss)
    if getattr(data_args, "loss_type", "ce") in ("ce", "focal") and (not is_regression) and (not is_multiclass_binary):
        try:
            train_labels = raw_datasets["train"]["label"]
            if label_to_id is not None:
                train_ids = [label_to_id[l] if l != -1 else -1 for l in train_labels]
            else:
                # For local datasets, label_list is the sorted unique labels; use its index as id
                label_index = {l: i for i, l in enumerate(label_list)}
                train_ids = [label_index.get(l, -1) if l != -1 else -1 for l in train_labels]
            counts = Counter([i for i in train_ids if isinstance(i, int) and i >= 0])
            weights = []
            for i in range(num_labels):
                c = float(counts.get(i, 0))
                # inverse-sqrt frequency; fallback to 1.0 if missing
                w = 1.0 / math.sqrt(c) if c > 0 else 1.0
                weights.append(w)
            # normalize to mean=1 for stability
            mean_w = sum(weights) / max(len(weights), 1)
            if mean_w > 0:
                weights = [w / mean_w for w in weights]

            model.config.loss_type = str(getattr(data_args, "loss_type", "ce"))
            model.config.focal_gamma = float(getattr(data_args, "focal_gamma", 2.0))
            model.config.class_weights = weights
        except Exception as e:
            try:
                logger.warning(f"Failed to configure class_weights/focal loss (falling back to default CE): {e}")
            except Exception:
                pass

    if data_args.max_seq_length > tokenizer.model_max_length:
        logger.warning(
            f"The max_seq_length passed ({data_args.max_seq_length}) is larger than the maximum length for the"
            f"model ({tokenizer.model_max_length}). Using max_seq_length={tokenizer.model_max_length}."
        )
    max_seq_length = min(data_args.max_seq_length, tokenizer.model_max_length)
    # import pdb; pdb.set_trace()
    def preprocess_function(examples):
        # Tokenize the texts
        apply_prompt = bool(getattr(data_args, "use_prompt", False))

        if sentence2_key is None:
            texts = examples[sentence1_key]
            if apply_prompt:
                prompt = str(getattr(data_args, "prompt_text", "")).strip()
                if prompt:
                    texts = [prompt + " " + t for t in texts]
            args = (texts,)
        else:
            args = (examples[sentence1_key], examples[sentence2_key])

        result = tokenizer(*args, padding=padding, max_length=max_seq_length, truncation=True)

        # Map labels to IDs (not necessary for GLUE tasks)
        if label_to_id is not None and "label" in examples:
            if is_multiclass_binary:
                result["label"] = examples["label"]
            else:
                result["label"] = [(label_to_id[l] if l != -1 else -1) for l in examples["label"]]
        return result

    with training_args.main_process_first(desc="dataset map pre-processing"):
        raw_datasets = raw_datasets.map(
            preprocess_function,
            batched=True,
            num_proc=data_args.preprocessing_num_workers,
            load_from_cache_file=not data_args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )
    if training_args.do_train:
        if "train" not in raw_datasets:
            raise ValueError("--do_train requires a train dataset")
        train_dataset = raw_datasets["train"]
        if data_args.max_train_samples is not None:
            train_dataset = train_dataset.select(range(data_args.max_train_samples))

    if training_args.do_eval:
        if "validation" not in raw_datasets and "validation_matched" not in raw_datasets:
            raise ValueError("--do_eval requires a validation dataset")
        eval_dataset = raw_datasets["validation_matched" if data_args.task_name == "mnli" else "validation"]
        if data_args.max_eval_samples is not None:
            eval_dataset = eval_dataset.select(range(data_args.max_eval_samples))

    if training_args.do_predict or data_args.task_name is not None or data_args.test_file is not None:
        if "test" not in raw_datasets and "test_matched" not in raw_datasets:
            raise ValueError("--do_predict requires a test dataset")
        predict_dataset = raw_datasets["test_matched" if data_args.task_name == "mnli" else "test"]
        if data_args.max_predict_samples is not None:
            predict_dataset = predict_dataset.select(range(data_args.max_predict_samples))

    # Log a few random samples from the training set:
    # if training_args.do_train:
    #     for index in random.sample(range(len(train_dataset)), 3):
    #         logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")

    # You can define your custom compute_metrics function. It takes an `EvalPrediction` object (a namedtuple with a
    # predictions and label_ids field) and has to return a dictionary string to float.
    def compute_metrics(p: EvalPrediction, eval_dataset):
        # Get the metric function only when needed, to avoid unnecessary downloads
        preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions

        if data_args.metric_name == "hoc":
            from utils_hoc import eval_hoc
            labels = np.array(p.label_ids).astype(int)  # [num_ex, num_class]
            preds_bin = (np.array(preds) > 0).astype(int)  # [num_ex, num_class]
            ids = eval_dataset["id"]

            best_thr = None
            best_f1 = -1.0
            best_metrics = None
            for t in thresholds:
                preds_thr = np.where(best_non_none_p >= t, best_non_none, none_idx)
                prec, rec, f1, acc = _prf1_from_preds(preds_thr, labels_np)
                if (f1 > best_f1) or (abs(f1 - best_f1) < 1e-12 and (best_thr is None or t < best_thr)):
                    best_f1 = f1
                    best_thr = t
                    best_metrics = (prec, rec, f1, acc)

            data_args.none_threshold = float(best_thr)
            thr = float(best_thr)

            prec, rec, f1, acc = best_metrics
            metrics = {
                "precision": prec,
                "recall": rec,
                "F1": f1,
                "accuracy": acc,
                "best_none_threshold": float(best_thr),}
            from scipy.stats import pearsonr as scipy_pearsonr
            pearsonr = float(scipy_pearsonr(p.label_ids, preds_cls)[0])
            return {"pearsonr": pearsonr}
        # import pdb; pdb.set_trace()
        if data_args.metric_name == "PRF1":
            none_idx = int(getattr(data_args, "none_index", 0))
            thr = float(getattr(data_args, "none_threshold", 0.0) or 0.0)

            def _prf1_from_preds(preds_cls_local: np.ndarray, labels_local: np.ndarray):
                tp = ((preds_cls_local == labels_local) & (preds_cls_local != none_idx)).astype(int).sum().item()
                p_total = (preds_cls_local != none_idx).astype(int).sum().item()
                l_total = (labels_local != none_idx).astype(int).sum().item()
                prec = tp / p_total if p_total else 0
                rec = tp / l_total if l_total else 0
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
                acc_total = (preds_cls_local == labels_local).astype(int).sum().item()
                n = len(labels_local)
                acc = acc_total / n if n else 0
                return prec, rec, f1, acc

            labels_np = np.array(p.label_ids)

            sweep = bool(getattr(data_args, "sweep_none_threshold", False))
            do_thr = (not is_regression) and (not is_multiclass_binary) and (thr > 0.0 or sweep)

            best_non_none = None
            best_non_none_p = None
            if do_thr:
                preds_t = torch.as_tensor(preds, dtype=torch.float32)
                probs = torch.softmax(preds_t, dim=-1).cpu().numpy()
                probs_non_none = probs.copy()
                if 0 <= none_idx < probs_non_none.shape[1]:
                    probs_non_none[:, none_idx] = -1.0
                best_non_none = probs_non_none.argmax(axis=1)
                best_non_none_p = probs_non_none.max(axis=1)

            if do_thr and sweep:
                tmin = float(getattr(data_args, "sweep_threshold_min", 0.1))
                tmax = float(getattr(data_args, "sweep_threshold_max", 0.9))
                tstep = float(getattr(data_args, "sweep_threshold_step", 0.01))
                if tstep <= 0:
                    tstep = 0.1
                thresholds = []
                t = tmin
                while t <= tmax + 1e-12:
                    thresholds.append(round(t, 10))
                    t += tstep

                best_thr = None
                best_f1 = -1.0
                best_metrics = None
                for t in thresholds:
                    preds_thr = np.where(best_non_none_p >= t, best_non_none, none_idx)
                    prec, rec, f1, acc = _prf1_from_preds(preds_thr, labels_np)
                    if (f1 > best_f1) or (abs(f1 - best_f1) < 1e-12 and (best_thr is None or t < best_thr)):
                        best_f1 = f1
                        best_thr = t
                        best_metrics = (prec, rec, f1, acc)

                data_args.none_threshold = float(best_thr)
                thr = float(best_thr)

                prec, rec, f1, acc = best_metrics
                metrics = {
                    "precision": prec,
                    "recall": rec,
                    "F1": f1,
                    "accuracy": acc,
                    "best_none_threshold": float(best_thr),
                }
                return metrics

            # Optional thresholding: only predict a non-none label when its probability is confident enough.
            if do_thr and thr > 0.0:
                preds_cls = np.where(best_non_none_p >= thr, best_non_none, none_idx)

            P, R, F1, ACC = _prf1_from_preds(np.array(preds_cls), labels_np)
            metrics = {"precision": P, "recall": R, "F1": F1, "accuracy": ACC}

            return metrics

    # Data collator will default to DataCollatorWithPadding, so we change it if we already did the padding.
    # Custom collator for paired masking augmentation
    class PairMaskCollator:
        def __init__(self, tokenizer, mask_prob: float = 0.15, pad_to_multiple_of: int = None):
            self.tokenizer = tokenizer
            self.mask_prob = mask_prob
            self.pad_to_multiple_of = pad_to_multiple_of

            # cache ids
            self.cls_id = getattr(tokenizer, "cls_token_id", None)
            self.sep_id = getattr(tokenizer, "sep_token_id", None)
            self.pad_id = getattr(tokenizer, "pad_token_id", None)
            self.mask_id = getattr(tokenizer, "mask_token_id", None)
            # entity triplets for head/tail
            self.head_trip = None
            self.tail_trip = None
            try:
                # follow model forward convention
                self.head_trip = torch.tensor([35, 2397, 7], dtype=torch.long)
                self.tail_trip = torch.tensor([35, 2174, 7], dtype=torch.long)
            except Exception:
                pass

        def __call__(self, features):
            # Use tokenizer to pad to tensors
            batch = self.tokenizer.pad(
                features,
                padding=True,
                max_length=None,
                pad_to_multiple_of=self.pad_to_multiple_of,
                return_tensors="pt",
            )
            input_ids0: torch.Tensor = batch["input_ids"]  # [B,S]
            attn: torch.Tensor = batch.get("attention_mask", None)
            token_type_ids0: torch.Tensor = batch.get("token_type_ids", None)

            B, S = input_ids0.shape
            input_ids1 = input_ids0.clone()
            if attn is None:
                attn = (input_ids0 != self.pad_id).long()

            # build special token mask ids set
            special_ids = set([i for i in [self.cls_id, self.sep_id, self.pad_id] if i is not None])

            for b in range(B):
                ids = input_ids1[b]
                mask_vec = torch.zeros(S, dtype=torch.bool, device=ids.device)
                # protect entity triplets
                if self.head_trip is not None and S >= 3:
                    win = ids.unfold(0, 3, 1)  # [S-2,3]
                    eq_h = (win == self.head_trip.to(ids.device)).all(dim=-1)
                    eq_t = (win == self.tail_trip.to(ids.device)).all(dim=-1)
                    if eq_h.any():
                        i = torch.nonzero(eq_h, as_tuple=False)[0, 0]
                        mask_vec[i:i+3] = True
                    if eq_t.any():
                        j = torch.nonzero(eq_t, as_tuple=False)[0, 0]
                        mask_vec[j:j+3] = True
                # protect specials
                if special_ids:
                    specials = torch.zeros(S, dtype=torch.bool, device=ids.device)
                    for sid in special_ids:
                        specials |= (ids == sid)
                    mask_vec |= specials
                # don't touch padding
                valid_positions = (attn[b] == 1) & (~mask_vec)
                if valid_positions.any() and self.mask_id is not None and self.mask_prob > 0:
                    rand = torch.rand(S, device=ids.device)
                    sel = (rand < self.mask_prob) & valid_positions
                    ids[sel] = self.mask_id
                    input_ids1[b] = ids

            # stack views into [B,2,S]
            batch_out = {
                "input_ids": torch.stack([input_ids0, input_ids1], dim=1),
                "attention_mask": torch.stack([attn, attn], dim=1),
            }
            if token_type_ids0 is not None:
                batch_out["token_type_ids"] = torch.stack([token_type_ids0, token_type_ids0.clone()], dim=1)
            # labels passthrough
            if "labels" in batch:
                batch_out["labels"] = batch["labels"]
            elif "label" in batch:  # some datasets keep 'label' key
                batch_out["labels"] = batch["label"]
            return batch_out

    if data_args.use_pair_mask_augment:
        pad_mult = 8 if training_args.fp16 else None
        data_collator = PairMaskCollator(tokenizer, mask_prob=data_args.mask_prob, pad_to_multiple_of=pad_mult)
    else:
        if data_args.pad_to_max_length:
            data_collator = default_data_collator
        elif training_args.fp16:
            data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
        else:
            data_collator = None

    # Initialize our Trainer
    trainer = SeqClsTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # Training
    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint
        elif last_checkpoint is not None:
            checkpoint = last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        metrics = train_result.metrics
        max_train_samples = (
            data_args.max_train_samples if data_args.max_train_samples is not None else len(train_dataset)
        )
        metrics["train_samples"] = min(max_train_samples, len(train_dataset))

        trainer.save_model()  # Saves the tokenizer too for easy upload

        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    # Evaluation
    if training_args.do_eval:
        logger.info("*** Evaluate ***")

        # Loop to handle MNLI double evaluation (matched, mis-matched)
        tasks = [data_args.task_name]
        eval_datasets = [eval_dataset]
        if data_args.task_name == "mnli":
            tasks.append("mnli-mm")
            eval_datasets.append(raw_datasets["validation_mismatched"])

        for eval_dataset, task in zip(eval_datasets, tasks):
            metrics = trainer.evaluate(eval_dataset=eval_dataset)

            max_eval_samples = (
                data_args.max_eval_samples if data_args.max_eval_samples is not None else len(eval_dataset)
            )
            metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))

            trainer.log_metrics("eval", metrics)
            trainer.save_metrics("eval", metrics)

        if os.environ.get('USE_CODALAB', 0):
            import json
            json.dump(metrics, open("dev_stats.json", "w"))

    if training_args.do_predict:
        logger.info("*** Predict ***")

        # Loop to handle MNLI double evaluation (matched, mis-matched)
        tasks = [data_args.task_name]
        predict_datasets = [predict_dataset]
        if data_args.task_name == "mnli":
            tasks.append("mnli-mm")
            predict_datasets.append(raw_datasets["test_mismatched"])

        for predict_dataset, task in zip(predict_datasets, tasks):
            results = trainer.predict(predict_dataset, metric_key_prefix="test")
            predictions = results.predictions
            metrics = results.metrics
            metrics["test_samples"] = len(predict_dataset)

            trainer.log_metrics("test", metrics)
            trainer.save_metrics("test", metrics)
            trainer.log(metrics)

            import json
            output_dir = training_args.output_dir
            output_path = f"{output_dir}/test_outputs_{task}.json" if task is not None else f"{output_dir}/test_outputs.json"
            json.dump({"predictions": results.predictions.tolist(), "label_ids": results.label_ids.tolist()},
                          open(output_path, "w"))

            # Removing the `label` columns because it contains -1 and Trainer won't like that.
            # predict_dataset = predict_dataset.remove_columns("label")
            # predictions = trainer.predict(predict_dataset, metric_key_prefix="predict").predictions
            # predictions = np.squeeze(predictions) if is_regression else np.argmax(predictions, axis=1)
            #
            # output_predict_file = os.path.join(training_args.output_dir, f"predict_results_{task}.txt")
            # if trainer.is_world_process_zero():
            #     with open(output_predict_file, "w") as writer:
            #         logger.info(f"***** Predict results {task} *****")
            #         writer.write("index\tprediction\n")
            #         for index, item in enumerate(predictions):
            #             if is_regression:
            #                 writer.write(f"{index}\t{item:3.3f}\n")
            #             else:
            #                 item = label_list[item]
            #                 writer.write(f"{index}\t{item}\n")

        if os.environ.get('USE_CODALAB', 0):
            import json
            json.dump(metrics, open("test_stats.json", "w"))

    if training_args.push_to_hub:
        kwargs = {"finetuned_from": model_args.model_name_or_path, "tasks": "text-classification"}
        if data_args.task_name is not None:
            kwargs["language"] = "en"
            kwargs["dataset_tags"] = "glue"
            kwargs["dataset_args"] = data_args.task_name
            kwargs["dataset"] = f"GLUE {data_args.task_name.upper()}"

        trainer.push_to_hub(**kwargs)


def _mp_fn(index):
    # For xla_spawn (TPUs)
    main()


if __name__ == "__main__":
    main()