import os
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from transformers import AutoModel
from transformers.modeling_outputs import SequenceClassifierOutput

# add project root so that `work` package is importable when running from biolink/
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from complexPyTorch.complexLayers import ComplexLinear, ComplexConv2d, ComplexBatchNorm2d, ComplexReLU
from complexPyTorch.complexFunctions import complex_relu, complex_max_pool2d, complex_avg_pool2d
from work.utils import mine_complex_max_pool2d, abs_fn
import math
import numpy as np
import torch
import torch.nn as nn
from complexPyTorch.complexLayers import ComplexConv2d
from complexPyTorch.complexFunctions import complex_avg_pool2d


class ComplexQNNSeq2Vec(nn.Module):
    def __init__(
            self,
            embedding_dim: int,
            output_dim: Optional[int] = 128,
            entity_phase_mode: str = "none",
    ) -> None:
        super().__init__()
        self._embedding_dim = embedding_dim
        self._output_dim = output_dim
        self._activation = ComplexReLU()
        self.gru = nn.GRU(self._output_dim, self._output_dim, 2, batch_first=True)
        projector_real = nn.init.uniform_(torch.nn.Parameter(torch.Tensor(self._output_dim, 1), requires_grad=False))
        projector_imag = nn.init.uniform_(torch.nn.Parameter(torch.Tensor(self._output_dim, 1), requires_grad=False))
        projector = projector_real + 1j * projector_imag
        self.projector = projector
        self.projectors_real = nn.Parameter(torch.empty(self._output_dim, self._output_dim))
        self.projectors_imag = nn.Parameter(torch.empty(self._output_dim, self._output_dim))
        nn.init.uniform_(self.projectors_real, a=-0.02, b=0.02)
        nn.init.uniform_(self.projectors_imag, a=-0.02, b=0.02)
        self.cf1 = ComplexLinear(self._embedding_dim, self._output_dim)
        self.cf2 = ComplexLinear(self._output_dim, self._output_dim)
        # trainable token scorer for attention weights p_i = softmax(score_i)
        self.token_scorer = ComplexLinear(self._output_dim, 1)
        if output_dim:
            self.projection_layer = ComplexLinear(self._embedding_dim, output_dim)
            self._output_dim = output_dim
        else:
            self.projection_layer = None
            self._output_dim = self._embedding_dim
        self.entity_phase_mode = entity_phase_mode
        self.entity_phase_scale = float(math.pi)
        self.entity_phase_eps = 1e-8
        # phase strength gate; init 0 so phase-modulation starts as identity and can be learned stably
        self.entity_phase_strength = nn.Parameter(torch.tensor(0.0))
        if self.entity_phase_mode == "linear":
            self.entity_phase_linear = nn.Linear(2 * self._embedding_dim, 1)
            nn.init.zeros_(self.entity_phase_linear.weight)
            nn.init.zeros_(self.entity_phase_linear.bias)
        else:
            self.entity_phase_linear = None
        self.spec_topk: Optional[int] = 45
        # # eigenbasis phase/amplitude gates: phi = tanh(a_p*λ+b_p), alpha = sigmoid(a_a*λ+b_a)
        self.eig_phase_a = nn.Parameter(torch.tensor(1.0))
        self.eig_phase_b = nn.Parameter(torch.tensor(0.0))
        self.eig_amp_a = nn.Parameter(torch.tensor(1.0))
        self.eig_amp_b = nn.Parameter(torch.tensor(0.0))
        self.eig_amp_eps = 1e-6

    def get_input_dim(self) -> int:
        return self._embedding_dim

    def get_output_dim(self) -> int:
        return self._output_dim
    

    def project_measure(self, V: torch.Tensor, P: torch.Tensor = None):
        # Vectorized, device-safe measurement: diag(PV) with P = p p^H -> p ⊙ (V^T @ p*)
        p = self.projector.to(device=V.device, dtype=V.dtype).reshape(-1)  # [d]
        vt_pconj = torch.matmul(V.transpose(-1, -2), p.conj())  # [B, d]
        out = (p * vt_pconj).abs()  # [B, d]
        return out

    def multi_project_measure(self, V: torch.Tensor) -> torch.Tensor:
        p = self.projectors_real.to(device=V.device) + 1j * self.projectors_imag.to(device=V.device)
        p = p.to(dtype=V.dtype)  # [K, d]
        p = p / (p.abs().pow(2).sum(dim=-1, keepdim=True).sqrt() + 1e-6)

        # p^H V p, where p is complex row vector. Compute Vp = V @ p (no conjugate on p), then left-multiply by p^H.
        Vp = torch.matmul(V, p.transpose(0, 1))  # [B, d, K]
        meas = torch.einsum('bik,ki->bk', Vp, p.conj())  # [B, K]
        return meas.abs()

    def ent_project_measure(self, V: torch.Tensor, P: Optional[torch.Tensor] = None):
        # Vectorized measurement: diag(PV) with P = p p^H -> p ⊙ (V^T @ p*)
        # Supports batched projector p: [B,d] complex, or falls back to module default vector [d]
        B, d, _ = V.shape
        if P is None:
            p = self.projector.to(device=V.device, dtype=V.dtype).reshape(1, -1).expand(B, -1)  # [B,d]
        else:
            p = P.to(device=V.device, dtype=V.dtype)  # [B,d]
        vt = V.transpose(-1, -2)  # [B,d,d]
        vt_pconj = torch.bmm(vt, p.conj().unsqueeze(-1)).squeeze(-1)  # [B,d]
        out = (p * vt_pconj).abs()  # [B,d]
        return out
    
    def eigen_phase_amp(self, V: torch.Tensor, topk: Optional[int] = None) -> torch.Tensor:
        """Apply eigenbasis phase and amplitude control.

        Compute eigendecomposition Vh = U Λ U^H, then build a similarity transform
        S = U diag(alpha * exp(i*phi)) U^H, where
          phi = tanh(a_p * λ + b_p), alpha = sigmoid(a_a * λ + b_a) + eps.
        Finally V' = S Vh S^H. Optionally keep only top-k modes in S (others set to identity factor 1+0i).
        """
        # Hermitize for stability
        Vh = 0.5 * (V + V.conj().transpose(-1, -2))
        # Avoid ill-defined gradients through complex eigenvectors: compute eigensystem without grad
        with torch.no_grad():
            evals, evecs = torch.linalg.eigh(Vh)  # ascending, evals real
            evals = torch.flip(evals, dims=[1])
            evecs = torch.flip(evecs, dims=[2])

        # Build phase/amplitude from detached eigenvalues (constant wrt V)
        phi = torch.tanh(self.eig_phase_a * evals + self.eig_phase_b)           # [B, d]
        alpha = torch.sigmoid(self.eig_amp_a * evals + self.eig_amp_b) + self.eig_amp_eps  # [B, d]

        if topk is not None and 0 < topk < evals.size(1):
            # for modes beyond top-k, set factor to 1 (no change)
            keep_phi = phi[:, :topk]
            keep_alpha = alpha[:, :topk]
            ones_alpha = torch.ones_like(alpha[:, topk:])
            zeros_phi = torch.zeros_like(phi[:, topk:])
            phi = torch.cat([keep_phi, zeros_phi], dim=1)
            alpha = torch.cat([keep_alpha, ones_alpha], dim=1)

        factor = alpha * torch.exp(1j * phi)                                    # [B, d]
        U_fac = evecs * factor.unsqueeze(1)                                      # [B, d, d]
        S = U_fac @ evecs.conj().transpose(-1, -2)                               # [B, d, d]

        V_trans = S @ V @ S.conj().transpose(-1, -2)
        return V_trans

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.BoolTensor,
        projector: Optional[torch.Tensor] = None,
        entity_head: Optional[torch.Tensor] = None,
        entity_tail: Optional[torch.Tensor] = None,
    ):
        if mask is not None:
            tokens = tokens * mask.unsqueeze(-1)
        else:
            # If mask doesn't exist create one of shape (batch_size, num_tokens)
            mask = torch.ones(tokens.shape[0], tokens.shape[1], device=tokens.device).bool()

        if tokens.dtype != torch.complex64:
            imag_tokens = torch.randn_like(tokens)
            tokens = tokens + 1j * imag_tokens  

        tokens = self.cf2(self.cf1(tokens))

        # Method1: Quantum-inspired model (origin)
        # step1：得到密度矩阵：加权的外积和
        # import pdb; pdb.set_trace()

        # 每个 token 的自内积（x^H x）
        s = torch.einsum('bld,bld->bl', tokens.conj(), tokens).real
        if mask is not None:
            s = s * mask.to(dtype=s.dtype)
        denom = s.sum(dim=1, keepdim=True) + 1e-12
        p = s / denom

        #均值平均权重
        # B, L, _ = tokens.shape
        # p = torch.full((B, L), 1.0 / max(L, 1), device=tokens.device, dtype=tokens.real.dtype)
        
        #可训练权重
        # scores = self.token_scorer(tokens).abs().squeeze(-1)  # [B, L]
        # # if mask is not None:
        # #     scores = scores.masked_fill(~mask, float('-inf'))
        # p = torch.softmax(scores, dim=1)  # [B, L]

        tokens = tokens.unsqueeze(-1)
        outer = tokens @ tokens.permute(0, 1, 3, 2)
        V = torch.sum(outer * p.unsqueeze(-1).unsqueeze(-1), dim=1)
        
        
        # tokens = tokens.unsqueeze(-1)
        # outer = tokens @ tokens.permute(0, 1, 3, 2)
        # V = torch.mean(outer, dim=1)
        # before = V.clone()

        # import pdb; pdb.set_trace()
        
        # step2: evolution
        # GRU 分别作用在实部和虚部
        # V_real_evolved, _ = self.gru(V.real)  # [B, d, d]
        # V_imag_evolved, _ = self.gru(V.imag)  # [B, d, d]
        # V = V_real_evolved + 1j * V_imag_evolved
        V = self.eigen_phase_amp(V,  topk=self.spec_topk)
        
        # step3: 测量
        result = self.project_measure(V)
        return {"vec": result, "topic": None, "v": V, "mask": mask, "p": p, "before": before}


class QuantumInspiredForSequenceClassification(nn.Module):
    def __init__(self, config, base_model_name_or_path: Optional[str] = None):
        super().__init__()
        self.config = config
        if base_model_name_or_path is None:
            self.base_model = AutoModel.from_config(config)
        else:
            self.base_model = AutoModel.from_pretrained(  base_model_name_or_path, config=config)
        
        hidden_size = getattr(config, "hidden_size", None) or getattr(config, "d_model", None)
        if hidden_size is None:
            raise ValueError("Cannot infer hidden size from config")
        entity_phase_mode = str(getattr(config, "entity_phase_mode", "none"))
        self.quantum = ComplexQNNSeq2Vec(embedding_dim=hidden_size, output_dim=128, entity_phase_mode=entity_phase_mode)
        q_dim = self.quantum.get_output_dim()
        self.pooler = nn.Linear(hidden_size, q_dim)
        self.classifier1 = nn.Linear(q_dim, config.num_labels)
        self.loss_fct_ce = nn.CrossEntropyLoss()

        # Entity-conditioned projector heads (map entity embeddings -> complex projector of size q_dim)
        # self.proj_h_real = nn.Linear(hidden_size, q_dim)
        # self.proj_t_real = nn.Linear(hidden_size, q_dim)
        # self.proj_h_imag = nn.Linear(hidden_size, q_dim)
        # self.proj_t_imag = nn.Linear(hidden_size, q_dim)


    @classmethod
    def from_pretrained_base(cls, base_model_name_or_path: str, config):
        return cls(config=config, base_model_name_or_path=base_model_name_or_path)


    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        **kwargs,
    ) -> SequenceClassifierOutput:
        
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        last_hidden = outputs.last_hidden_state
        mask_bool = attention_mask.bool() if attention_mask is not None else None

        # # import pdb; pdb.set_trace()
        # # Build entity-conditioned complex projector p in quantum space [B, q_dim]
        # pr = self.proj_h_real(head_emb) + self.proj_t_real(tail_emb)  # [B,q_dim]
        # pi = self.proj_h_imag(head_emb) + self.proj_t_imag(tail_emb)  # [B,q_dim]
        # p_c = pr.to(torch.complex64) + 1j * pi.to(torch.complex64)
        # # normalize projector per sample for stability
        # p_norm = (p_c.abs().pow(2).sum(dim=-1, keepdim=True).sqrt() + 1e-6)
        # p_c = p_c / p_norm
        # import pdb; pdb.set_trace()
        vec_dict = self.quantum(tokens=last_hidden, mask=mask_bool)#, projector=p_c
        vec = vec_dict["vec"]  # [B, q_dim], real
        # pooled = last_hidden[:, 0, :]    # [B, H], take first token (CLS) representation
        # features = torch.cat([head_emb, tail_emb], dim=-1)
        # src = self.pooler(pooled)
        logits = self.classifier1(vec)

        if labels is not None:
            if labels.dtype in (torch.float16, torch.float32, torch.float64) and labels.ndim == 2:
                loss = self.loss_fct_bce(logits, labels)
            elif self.config.num_labels == 1:
                loss = nn.MSELoss()(logits.view(-1), labels.view(-1))
            else:
                loss = self.loss_fct_ce(logits.view(-1, self.config.num_labels), labels.view(-1))
            # add AC loss (classification-space)
            # if labels.dtype in (torch.int32, torch.int64) and labels.ndim == 1 and self.ac_strength > 0:
            #     loss = loss + self.ac_strength * self._compute_ac_loss(logits, labels)
        else:
            loss = None
        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
        )
