# coding=utf-8
# Copyright 2020 The HuggingFace Team All rights reserved.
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
"""
A subclass of `Trainer` specific to Question-Answering tasks
"""

import json
import os
import time

import torch
import torch.nn.functional as F
from transformers import Trainer, is_torch_tpu_available
from transformers.trainer_utils import PredictionOutput


if is_torch_tpu_available():
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met


class SeqClsTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._train_step_ctr = 0

    def _append_metrics(self, filename: str, metrics: dict):
        try:
            output_dir = getattr(self.args, "output_dir", None)
            if not output_dir:
                return
            os.makedirs(output_dir, exist_ok=True)
            record = dict(metrics)
            record["timestamp"] = int(time.time())
            record["global_step"] = int(getattr(self.state, "global_step", 0) or 0)
            epoch = getattr(self.state, "epoch", None)
            if epoch is not None:
                try:
                    record["epoch"] = float(epoch)
                except Exception:
                    record["epoch"] = epoch
            path = os.path.join(output_dir, filename)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def training_step(self, model, inputs):
        """Run a training step and print loss periodically based on logging_steps."""
        loss = super().training_step(model, inputs)
        try:
            self._train_step_ctr += 1
            logging_steps = getattr(self.args, "logging_steps", 50) or 50
            if self.is_world_process_zero() and (self._train_step_ctr % logging_steps == 0):
                # loss may be scaled or on device; convert safely for display
                loss_val = loss.detach()
                try:
                    loss_val = loss_val.float().item()
                except Exception:
                    pass
                print(f"[train] step={self._train_step_ctr} loss={loss_val}")
        except Exception:
            pass
        return loss

    def compute_loss(self, model, inputs, return_outputs=False):
        # Use custom loss only for single-label classification with integer labels
        labels = inputs.get("labels")
        if labels is not None and isinstance(labels, torch.Tensor) and labels.dtype in (torch.int32, torch.int64) and labels.ndim == 1:
            outputs = model(**inputs)
            logits = outputs.get("logits") if isinstance(outputs, dict) else getattr(outputs, "logits", None)
            # import pdb; pdb.set_trace()
            if logits is not None and isinstance(logits, torch.Tensor) and logits.ndim == 2:
                base_model = model.module if hasattr(model, "module") else model
                cfg = getattr(base_model, "config", None)
                loss_type = str(getattr(cfg, "loss_type", "ce")) if cfg is not None else "ce"
                gamma = float(getattr(cfg, "focal_gamma", 2.0)) if cfg is not None else 2.0
                weights = getattr(cfg, "class_weights", None) if cfg is not None else None
                weight_t = None
                if weights is not None:
                    try:
                        weight_t = torch.tensor(weights, device=logits.device, dtype=logits.dtype)
                    except Exception:
                        weight_t = None

                if loss_type == "focal":
                    log_probs = F.log_softmax(logits, dim=-1)  # [B,C]
                    probs = log_probs.exp()
                    idx = labels.unsqueeze(1)
                    log_pt = log_probs.gather(1, idx).squeeze(1)  # [B]
                    pt = probs.gather(1, idx).squeeze(1)          # [B]
                    focal = (1.0 - pt).clamp(min=0.0) ** gamma
                    if weight_t is not None and weight_t.numel() == logits.size(-1):
                        alpha = weight_t.gather(0, labels)
                    else:
                        alpha = 1.0
                    loss = -(alpha * focal * log_pt).mean()
                else:
                    loss = F.cross_entropy(logits, labels, weight=weight_t)

                return (loss, outputs) if return_outputs else loss

            # If we couldn't compute custom loss, fall back
            return super().compute_loss(model, inputs, return_outputs=return_outputs)

        return super().compute_loss(model, inputs, return_outputs=return_outputs)

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        eval_dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        eval_dataloader = self.get_eval_dataloader(eval_dataset)

        # Temporarily disable metric computation, we will do it in the loop here.
        compute_metrics = self.compute_metrics
        self.compute_metrics = None
        eval_loop = self.evaluation_loop
        output = eval_loop(
                eval_dataloader,
                description="Evaluation",
                prediction_loss_only=None,
                ignore_keys=ignore_keys,
        )
        # self.label_names = label_names
        self.compute_metrics = compute_metrics

        # metrics = output.metrics
        metrics = self.compute_metrics(output, eval_dataset)

        # Prefix all keys with metric_key_prefix + '_'
        for key in list(metrics.keys()):
            if not key.startswith(f"{metric_key_prefix}_"):
                metrics[f"{metric_key_prefix}_{key}"] = metrics.pop(key)

        self.log(metrics)

        self._append_metrics(f"{metric_key_prefix}_history.jsonl", metrics)

        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics

    def predict(self, predict_dataset, ignore_keys=None, metric_key_prefix: str = "test"):
        predict_dataloader = self.get_test_dataloader(predict_dataset)

        # Temporarily disable metric computation, we will do it in the loop here.
        compute_metrics = self.compute_metrics
        self.compute_metrics = None
        eval_loop = self.evaluation_loop
        output = eval_loop(
            predict_dataloader,
            description="Prediction",
            prediction_loss_only=None,
            ignore_keys=ignore_keys,
        )

        # self.label_names = label_names
        self.compute_metrics = compute_metrics

        # metrics = output.metrics
        metrics = self.compute_metrics(output, predict_dataset)

        # Prefix all keys with metric_key_prefix + '_'
        for key in list(metrics.keys()):
            if not key.startswith(f"{metric_key_prefix}_"):
                metrics[f"{metric_key_prefix}_{key}"] = metrics.pop(key)

        self.log(metrics) #Added

        self._append_metrics(f"{metric_key_prefix}_history.jsonl", metrics)

        return PredictionOutput(predictions=output.predictions, label_ids=output.label_ids, metrics=metrics)