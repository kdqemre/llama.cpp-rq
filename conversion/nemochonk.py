from __future__ import annotations

import re
from typing import Callable

import torch
from torch import Tensor

from .base import TextModel, gguf

T = gguf.MODEL_TENSOR


class NemoChonkModel(TextModel):
    model_arch = gguf.MODEL_ARCH.NEMOCHONK
    is_mistral_format = True
    supports_mtp_export = True
    supports_mtp_export = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pattern = self.hparams["hybrid_layer_pattern"]
        if len(pattern) != self.block_count:
            raise ValueError("NemoChonk layer pattern length does not match n_layers")
        if self.hparams["gdp"]["num_householder"] != 3 or self.hparams["squared_relu_tanh_clamp_scale"] != 16:
            raise ValueError("Unsupported NemoChonk update count or activation")
        # each mixer (M or *) can have a dense (-) or expert (E) FFN
        self.blocks = re.findall(r"[M*][-E]?", pattern)
        if "".join(self.blocks) != pattern:
            raise ValueError(f"Invalid NemoChonk layer pattern: {pattern}")
        if self.mtp_only:
            raise ValueError("NemoChonk does not support an MTP-only export")
        if self.mtp_only:
            raise ValueError("NemoChonk does not support an MTP-only export")
        self.n_trunk = len(self.blocks)
        # the MTP head is one more block: attention and an expert FFN on a single residual stream
        self.has_mtp = not self.no_mtp and "mtp" in self.hparams
        if self.has_mtp:
            mtp = self.hparams["mtp"]
            if mtp["n_layers"] != 1 or not mtp["is_moe"]:
                raise ValueError("Unsupported NemoChonk MTP head")
            self.blocks.append("*E")
        self.block_count = len(self.blocks)
        self.hparams["n_kv_heads"] = [0 if "M" in b else self.hparams["n_kv_heads"] for b in self.blocks]
        self.hparams["hidden_dim"] = [self.hparams["hidden_dim"] if "-" in b else 0 for b in self.blocks]

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith("mtp_") and cls.no_mtp:
            return None
        if name.endswith((".read_logit", ".write_logit", ".retention_logit", ".A_log")):
            name += ".weight"
        elif name.endswith((".dt_bias", ".router_biases")):
            name += ".bias"
        return super().filter_tensors((name, gen))

    def set_vocab(self):
        self._set_vocab_mistral()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        w = self.gguf_writer
        hp = self.hparams
        moe, gdp, dsa = hp["moe"], hp["gdp"], hp["dsa"]
        residual = hp["residual"]["wide_residual"]
        w.add_expert_count(moe["num_experts"])
        w.add_expert_used_count(moe["num_experts_per_tok"])
        w.add_expert_shared_count(moe["num_shared_experts"])
        w.add_expert_feed_forward_length([moe["expert_hidden_dim"] if "E" in b else 0 for b in self.blocks])
        w.add_expert_weights_scale(moe["routed_scale"])
        strategy = moe["renorm_strategy"]
        if strategy not in ("SIGMOID", "NORMALIZED_SIGMOID"):
            raise ValueError(f"Unsupported NemoChonk routing strategy: {strategy}")
        w.add_expert_weights_norm(strategy == "NORMALIZED_SIGMOID")
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        w.add_moe_latent_size(moe["expert_latent_dim"])
        w.add_indexer_head_count(dsa["n_heads"])
        w.add_indexer_key_length(dsa["head_dim"])
        w.add_indexer_top_k(dsa["topk"])
        w.add_layer_norm_eps(dsa["norm_eps"])
        w.add_ssm_conv_kernel(gdp["conv_kernel_size"])
        w.add_ssm_group_count(gdp["n_qk_heads"])
        w.add_ssm_state_size(gdp["qk_head_dim"])
        w.add_ssm_time_step_rank(gdp["n_v_heads"])
        w.add_ssm_inner_size(gdp["n_v_heads"] * gdp["v_head_dim"])
        w.add_router_bias_space(moe["router_bias_space"])
        if gdp["decay"]["lower_bound"] is not None:
            w.add_ssm_decay_min(gdp["decay"]["lower_bound"])
        w.add_hyper_connection_count(residual["num_residuals"])
        if self.has_mtp:
            w.add_nextn_predict_layers(1)

    @staticmethod
    def _fp8_round(weight: Tensor, scale: Tensor, block_size: int) -> Tensor:
        # E4M3: 4 significant bits, subnormals below 2^-6, max 448
        scale = scale.float().repeat_interleave(block_size, dim=1)
        x = (weight.float() / scale).clamp(-448.0, 448.0)
        step = torch.exp2(torch.floor(torch.log2(x.abs())).clamp(min=-6.0) - 3.0)
        return torch.round(x / step) * step * scale

    # the longer prefixes first
    _MTP_NAMES = {
        "mtp_layers.0.": "layers.{bid}.",
        "mtp_linear.":   "model.layers.{bid}.eh_proj.",
        "mtp_norm_e.":   "model.layers.{bid}.enorm.",
        "mtp_norm_h.":   "model.layers.{bid}.hnorm.",
        "mtp_norm.":     "model.layers.{bid}.shared_head.norm.",
    }

    def _reorder_updates(self, weight: Tensor) -> Tensor:
        # delta-net processes all heads of one update before the next update
        gdp = self.hparams["gdp"]
        return weight.reshape(gdp["n_qk_heads"], gdp["num_householder"], -1, weight.shape[1]).transpose(0, 1).reshape_as(weight)

    def prepare_tensors(self):
        block_ids = [bid for bid, block in enumerate(self.blocks) for _ in block]
        tensors = {}
        for name, load in self.model_tensors.items():
            if name.startswith("layers."):
                _, idx, rest = name.split(".", 2)
                name = f"layers.{block_ids[int(idx)]}.{rest}"
            else:
                for src, dst in self._MTP_NAMES.items():
                    if name.startswith(src):
                        name = dst.format(bid=self.n_trunk) + name.removeprefix(src)
                        break
            if name in tensors:
                raise ValueError(f"Duplicate NemoChonk tensor: {name}")
            tensors[name] = load
        # the BF16 weights hold the real values, qscale_weight is only their FP8 grid:
        # round them to it as the reference does at load time, without rescaling them
        if q := self.hparams.get("quantization"):
            if q["qformat_weight"] != "fp8_e4m3" or q["block_size_out"] != 1:
                raise ValueError("Unsupported NemoChonk weight quantization")
            for name in [n for n in tensors if n.endswith(".qscale_weight")]:
                scale = tensors.pop(name)
                weight_name = name.removesuffix("qscale_weight") + "weight"
                weight = tensors[weight_name]
                tensors[weight_name] = lambda w=weight, s=scale, bs=q["block_size_in"]: self._fp8_round(w(), s(), bs)
        self.model_tensors = tensors

        for bid, block in enumerate(self.blocks):
            if "M" in block:
                q, k, v = (tensors.pop(f"layers.{bid}.attention.{p}_conv1d.weight")() for p in "qkv")
                kernel = torch.cat((q, self._reorder_updates(k), self._reorder_updates(v)))
                tensors[f"layers.{bid}.attention.conv1d.weight"] = lambda kernel=kernel: kernel
            if "E" not in block:
                continue
            prefix = f"layers.{bid}.experts."
            for proj, kind in (("w1", T.FFN_UP_EXP), ("w2", T.FFN_DOWN_EXP)):
                loaders = []
                for eid in range(self.hparams["moe"]["num_experts"]):
                    name = f"{prefix}{eid}.{proj}.weight"
                    loaders.append((self.model_tensors.pop(name), self.model_tensors.pop(name + "_scale")))
                self.gguf_writer.add_tensor(self.format_tensor_name(kind, bid), self._mxfp4_expert_tensor(loaders),
                                            raw_dtype=gguf.GGMLQuantizationType.MXFP4)
        super().prepare_tensors()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None):
        # the stream weights are constant, so apply sigmoid once during conversion
        if name.endswith(".read_logit.weight"):
            data_torch = torch.sigmoid(data_torch)
        elif name.endswith(".write_logit.weight"):
            data_torch = 2 * torch.sigmoid(data_torch)
        elif name.endswith(".retention_logit.weight"):
            # each stream keeps its own residual, so the mixing matrix is diagonal
            max_forget = self.hparams["residual"]["wide_residual"]["retention"]["max_forget"]
            data_torch = torch.diag(1 - max_forget * torch.sigmoid(-data_torch))
        elif name.endswith(".attention.decay.A_log.weight"):
            data_torch = -torch.exp(data_torch)
        elif bid is not None and "M" in self.blocks[bid] and name.endswith((".attention.wk.weight", ".attention.wv.weight", ".attention.w_beta.weight")):
            data_torch = self._reorder_updates(data_torch)
        yield self.map_tensor_name(name), data_torch

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        if name.endswith(".retention_logit.weight"):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)
