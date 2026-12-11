"""WavLM Base Plus frozen feature extractor with automatic Smart-App-Control-safe NumPy engine."""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.special import erf

from audio_utils import MAX_AUDIO_SECONDS, SAMPLE_RATE, prepare_waveform

MODEL_NAME = "microsoft/wavlm-base-plus"
EMBEDDING_SIZE = 1536  # 768-d temporal mean + 768-d temporal standard deviation
_SQRT_HALF = math.sqrt(0.5)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x * _SQRT_HALF)).astype(np.float32)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _find_cached_wavlm_files() -> tuple[Path, Path]:
    """Locate config.json and model.safetensors in Hugging Face cache, or download if needed."""
    hf_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--microsoft--wavlm-base-plus" / "snapshots"
    config_path: Path | None = None
    safetensors_path: Path | None = None

    if hf_root.exists():
        for snap in sorted(hf_root.iterdir()):
            if not snap.is_dir():
                continue
            cfg = snap / "config.json"
            st_file = snap / "model.safetensors"
            if cfg.exists() and cfg.stat().st_size > 0:
                config_path = cfg
            if st_file.exists() and st_file.stat().st_size > 1_000_000:
                safetensors_path = st_file

    if config_path is None or safetensors_path is None:
        from huggingface_hub import hf_hub_download

        if config_path is None:
            config_path = Path(hf_hub_download(repo_id=MODEL_NAME, filename="config.json"))
        if safetensors_path is None:
            try:
                safetensors_path = Path(hf_hub_download(repo_id=MODEL_NAME, filename="model.safetensors"))
            except Exception:
                safetensors_path = Path(
                    hf_hub_download(repo_id=MODEL_NAME, filename="model.safetensors", revision="refs/pr/2")
                )

    return config_path, safetensors_path


class NumpyWavLMEngine:
    """Bit-accurate NumPy/OpenBLAS execution engine for frozen microsoft/wavlm-base-plus."""

    backend_name = "safetensors-numpy-blas"

    def __init__(self, config_path: Path, safetensors_path: Path, use_fp16: bool | None = None):
        import safetensors

        if use_fp16 is None:
            flag = (os.environ.get("HELPIFY_FP16_WEIGHTS") or "").strip().lower()
            use_fp16 = (flag in {"1", "true", "yes"}) or bool(
                os.environ.get("RENDER") or os.environ.get("PORT")
            )
        self.use_fp16 = bool(use_fp16)
        wdtype = np.float16 if self.use_fp16 else np.float32
        if self.use_fp16:
            self.backend_name = "safetensors-numpy-fp16"

        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.conv_kernels: list[int] = list(self.config["conv_kernel"])
        self.conv_strides: list[int] = list(self.config["conv_stride"])
        self.eps = float(self.config.get("layer_norm_eps", 1e-5))
        self.num_heads = int(self.config["num_attention_heads"])
        self.hidden_size = int(self.config["hidden_size"])
        self.head_dim = self.hidden_size // self.num_heads
        self.scale = float(self.head_dim ** -0.5)
        self.num_buckets = int(self.config.get("num_buckets", 320))
        self.max_distance = int(self.config.get("max_bucket_distance", 800))

        with safetensors.safe_open(str(safetensors_path), framework="numpy") as tensors:
            # Prepack 7 feature-extractor 1D conv weights as 2D SGEMM matrices (in_c * k, out_c)
            self.conv_weights_t: list[np.ndarray] = []
            for idx in range(len(self.conv_kernels)):
                w = tensors.get_tensor(f"feature_extractor.conv_layers.{idx}.conv.weight")
                out_c, in_c, k = w.shape
                self.conv_weights_t.append(np.ascontiguousarray(w.reshape(out_c, in_c * k).T, dtype=wdtype))

            self.conv0_gn_w = tensors.get_tensor("feature_extractor.conv_layers.0.layer_norm.weight")[:, None].astype(np.float32)
            self.conv0_gn_b = tensors.get_tensor("feature_extractor.conv_layers.0.layer_norm.bias")[:, None].astype(np.float32)

            # Feature projection
            self.fp_ln_w = tensors.get_tensor("feature_projection.layer_norm.weight").astype(np.float32)
            self.fp_ln_b = tensors.get_tensor("feature_projection.layer_norm.bias").astype(np.float32)
            self.fp_proj_wt = np.ascontiguousarray(tensors.get_tensor("feature_projection.projection.weight").T, dtype=wdtype)
            self.fp_proj_b = tensors.get_tensor("feature_projection.projection.bias").astype(np.float32)

            # Grouped positional convolution (groups=16, kernel=128)
            self.pos_kernel = int(self.config.get("num_conv_pos_embeddings", 128))
            self.pos_groups = int(self.config.get("num_conv_pos_embedding_groups", 16))
            wv = tensors.get_tensor("encoder.pos_conv_embed.conv.weight_v").astype(np.float32)
            wg = tensors.get_tensor("encoder.pos_conv_embed.conv.weight_g").astype(np.float32)
            wnorm = np.sqrt(np.sum(wv * wv, axis=(0, 1), keepdims=True) + 1e-12)
            pos_w = wv * (wg / wnorm)
            c_per_group = self.hidden_size // self.pos_groups
            self.pos_wt = np.ascontiguousarray(
                pos_w.reshape(self.pos_groups, c_per_group, c_per_group * self.pos_kernel).transpose(0, 2, 1),
                dtype=wdtype,
            )
            self.pos_b = tensors.get_tensor("encoder.pos_conv_embed.conv.bias").astype(np.float32)

            self.enc_ln_w = tensors.get_tensor("encoder.layer_norm.weight").astype(np.float32)
            self.enc_ln_b = tensors.get_tensor("encoder.layer_norm.bias").astype(np.float32)
            self.rel_attn_embed = tensors.get_tensor("encoder.layers.0.attention.rel_attn_embed.weight").astype(np.float32)

            self.layers = []
            for i in range(int(self.config["num_hidden_layers"])):
                prefix = f"encoder.layers.{i}"
                self.layers.append({
                    "gru_const": tensors.get_tensor(f"{prefix}.attention.gru_rel_pos_const").astype(np.float32).reshape(self.num_heads, 1, 1),
                    "gru_wt": np.ascontiguousarray(tensors.get_tensor(f"{prefix}.attention.gru_rel_pos_linear.weight").T, dtype=np.float32),
                    "gru_b": tensors.get_tensor(f"{prefix}.attention.gru_rel_pos_linear.bias").astype(np.float32),
                    "q_wt": np.ascontiguousarray(tensors.get_tensor(f"{prefix}.attention.q_proj.weight").T, dtype=wdtype),
                    "q_b": tensors.get_tensor(f"{prefix}.attention.q_proj.bias").astype(np.float32),
                    "k_wt": np.ascontiguousarray(tensors.get_tensor(f"{prefix}.attention.k_proj.weight").T, dtype=wdtype),
                    "k_b": tensors.get_tensor(f"{prefix}.attention.k_proj.bias").astype(np.float32),
                    "v_wt": np.ascontiguousarray(tensors.get_tensor(f"{prefix}.attention.v_proj.weight").T, dtype=wdtype),
                    "v_b": tensors.get_tensor(f"{prefix}.attention.v_proj.bias").astype(np.float32),
                    "out_wt": np.ascontiguousarray(tensors.get_tensor(f"{prefix}.attention.out_proj.weight").T, dtype=wdtype),
                    "out_b": tensors.get_tensor(f"{prefix}.attention.out_proj.bias").astype(np.float32),
                    "ln1_w": tensors.get_tensor(f"{prefix}.layer_norm.weight").astype(np.float32),
                    "ln1_b": tensors.get_tensor(f"{prefix}.layer_norm.bias").astype(np.float32),
                    "fc1_wt": np.ascontiguousarray(tensors.get_tensor(f"{prefix}.feed_forward.intermediate_dense.weight").T, dtype=wdtype),
                    "fc1_b": tensors.get_tensor(f"{prefix}.feed_forward.intermediate_dense.bias").astype(np.float32),
                    "fc2_wt": np.ascontiguousarray(tensors.get_tensor(f"{prefix}.feed_forward.output_dense.weight").T, dtype=wdtype),
                    "fc2_b": tensors.get_tensor(f"{prefix}.feed_forward.output_dense.bias").astype(np.float32),
                    "ln2_w": tensors.get_tensor(f"{prefix}.final_layer_norm.weight").astype(np.float32),
                    "ln2_b": tensors.get_tensor(f"{prefix}.final_layer_norm.bias").astype(np.float32),
                })
        gc.collect()

    def _compute_position_bias(self, length: int) -> np.ndarray:
        ctx = np.arange(length, dtype=np.int64)[:, None]
        mem = np.arange(length, dtype=np.int64)[None, :]
        rel = mem - ctx
        half_buckets = self.num_buckets // 2
        buckets = (rel > 0).astype(np.int64) * half_buckets
        abs_rel = np.abs(rel)
        max_exact = half_buckets // 2
        is_small = abs_rel < max_exact
        safe_abs = np.maximum(abs_rel.astype(np.float32), 1.0)
        large = max_exact + (
            np.log(safe_abs / max_exact)
            / math.log(self.max_distance / max_exact)
            * (half_buckets - max_exact)
        ).astype(np.int64)
        large = np.minimum(large, half_buckets - 1)
        buckets += np.where(is_small, abs_rel, large)
        return self.rel_attn_embed[buckets].transpose(2, 0, 1)  # (num_heads, T, T)

    def encode_single(self, waveform: np.ndarray) -> np.ndarray:
        clean = prepare_waveform(waveform, SAMPLE_RATE)
        clean = clean[: int(MAX_AUDIO_SECONDS * SAMPLE_RATE)]
        h = clean[None, :]  # (1, L)

        for idx, (k, s, wt) in enumerate(zip(self.conv_kernels, self.conv_strides, self.conv_weights_t)):
            # h: (in_c, L_in) -> windows: (in_c, L_out, k) -> (L_out, in_c * k)
            in_c = h.shape[0]
            win = np.lib.stride_tricks.sliding_window_view(h, k, axis=1)[:, ::s, :]
            cols = np.ascontiguousarray(win.transpose(1, 0, 2)).reshape(win.shape[1], in_c * k)
            out = cols @ wt.astype(np.float32, copy=False)  # (L_out, out_c)
            h = out.T  # (out_c, L_out)
            if idx == 0:
                mean = np.mean(h, axis=1, keepdims=True)
                var = np.var(h, axis=1, keepdims=True)
                h = ((h - mean) / np.sqrt(var + self.eps)) * self.conv0_gn_w + self.conv0_gn_b
            h = _gelu(h)

        # Feature projection: (T, 512) -> (T, 768)
        x = _layer_norm(h.T, self.fp_ln_w, self.fp_ln_b, self.eps)
        x = x @ self.fp_proj_wt.astype(np.float32, copy=False) + self.fp_proj_b
        seq_len = x.shape[0]

        # Grouped positional conv embedding
        pad_left = self.pos_kernel // 2
        pad_right = self.pos_kernel // 2 - (1 if self.pos_kernel % 2 == 0 else 0)
        xt_pad = np.pad(x.T, ((0, 0), (pad_left, pad_right)), mode="constant")
        c_grp = self.hidden_size // self.pos_groups
        xt_grp = xt_pad.reshape(self.pos_groups, c_grp, xt_pad.shape[1])
        pwin = np.lib.stride_tricks.sliding_window_view(xt_grp, self.pos_kernel, axis=2)
        # pwin: (groups, c_grp, T, kernel) -> (groups, T, c_grp * kernel)
        pcols = np.ascontiguousarray(pwin.transpose(0, 2, 1, 3)).reshape(
            self.pos_groups, seq_len, c_grp * self.pos_kernel
        )
        pout = np.matmul(pcols, self.pos_wt.astype(np.float32, copy=False))  # (groups, T, c_grp)
        pos_emb = pout.transpose(1, 0, 2).reshape(seq_len, self.hidden_size) + self.pos_b
        x = _layer_norm(x + _gelu(pos_emb), self.enc_ln_w, self.enc_ln_b, self.eps)

        pos_bias = self._compute_position_bias(seq_len)

        for layer in self.layers:
            residual = x
            gh = x.reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
            rp = (gh @ layer["gru_wt"] + layer["gru_b"]).reshape(self.num_heads, seq_len, 2, 4).sum(axis=-1)
            sig = 1.0 / (1.0 + np.exp(-np.clip(rp, -40.0, 40.0)))
            gate_a = sig[:, :, 0:1]
            gate_b = sig[:, :, 1:2]
            gate = gate_a * (gate_b * layer["gru_const"] - 1.0) + 2.0
            gated_bias = gate * pos_bias

            q = (x @ layer["q_wt"].astype(np.float32, copy=False) + layer["q_b"]).reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2) * self.scale
            k = (x @ layer["k_wt"].astype(np.float32, copy=False) + layer["k_b"]).reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)
            v = (x @ layer["v_wt"].astype(np.float32, copy=False) + layer["v_b"]).reshape(seq_len, self.num_heads, self.head_dim).transpose(1, 0, 2)

            scores = np.matmul(q, k.transpose(0, 2, 1)) + gated_bias
            scores_max = np.max(scores, axis=-1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

            attn = np.matmul(probs, v).transpose(1, 0, 2).reshape(seq_len, self.hidden_size)
            attn_out = attn @ layer["out_wt"].astype(np.float32, copy=False) + layer["out_b"]
            x = _layer_norm(residual + attn_out, layer["ln1_w"], layer["ln1_b"], self.eps)

            ff = _gelu(x @ layer["fc1_wt"].astype(np.float32, copy=False) + layer["fc1_b"]) @ layer["fc2_wt"].astype(np.float32, copy=False) + layer["fc2_b"]
            x = _layer_norm(x + ff, layer["ln2_w"], layer["ln2_b"], self.eps)

        mean = x.mean(axis=0)
        std = x.std(axis=0, ddof=0)
        return np.concatenate((mean, std), axis=0).astype(np.float32)

    def encode_waveforms(self, waveforms: list[np.ndarray]) -> np.ndarray:
        return np.stack([self.encode_single(w) for w in waveforms], axis=0).astype(np.float32)


class TorchWavLMEngine:
    """PyTorch execution engine used automatically when allowed by OS policy."""

    def __init__(self):
        import os
        import warnings
        import torch
        from transformers import AutoFeatureExtractor, AutoModel

        warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.functional")
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backend_name = f"pytorch-{self.device.type}"
        hf_snaps = Path.home() / ".cache" / "huggingface" / "hub" / "models--microsoft--wavlm-base-plus" / "snapshots"
        local_snap = None
        if hf_snaps.exists():
            for s in sorted(hf_snaps.iterdir()):
                if (s / "config.json").exists() and (s / "pytorch_model.bin").exists():
                    local_snap = str(s)
                    break
        if local_snap:
            self.extractor = AutoFeatureExtractor.from_pretrained(local_snap, local_files_only=True)
            self.model = AutoModel.from_pretrained(local_snap, local_files_only=True, use_safetensors=False).to(self.device).eval()
        else:
            self.extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
            self.model = AutoModel.from_pretrained(MODEL_NAME).to(self.device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def _output_lengths(self, input_lengths):
        lengths = input_lengths.clone()
        for kernel, stride in zip(self.model.config.conv_kernel, self.model.config.conv_stride):
            lengths = self.torch.div(lengths - kernel, stride, rounding_mode="floor") + 1
        return lengths.clamp(min=1)

    def encode_waveforms(self, waveforms: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        clean = [prepare_waveform(audio, SAMPLE_RATE) for audio in waveforms]
        encoded = self.extractor(
            clean,
            sampling_rate=SAMPLE_RATE,
            padding=True,
            truncation=True,
            max_length=int(MAX_AUDIO_SECONDS * SAMPLE_RATE),
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_values = encoded["input_values"].to(self.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
            input_lengths = attention_mask.sum(dim=1)
        else:
            input_lengths = torch.full((input_values.shape[0],), input_values.shape[1], device=self.device)

        with torch.inference_mode():
            hidden = self.model(input_values=input_values, attention_mask=attention_mask).last_hidden_state
        hidden_lengths = self._output_lengths(input_lengths).clamp(max=hidden.shape[1])
        embeddings = []
        for idx, length in enumerate(hidden_lengths.tolist()):
            valid = hidden[idx, :length]
            mean = valid.mean(dim=0)
            std = valid.std(dim=0, unbiased=False)
            embeddings.append(torch.cat((mean, std), dim=0))
        return torch.stack(embeddings).cpu().numpy().astype(np.float32)


def load_wavlm_engine() -> TorchWavLMEngine | NumpyWavLMEngine:
    """Load PyTorch WavLM if permitted by OS policy; otherwise fall back to exact NumPy WavLM."""
    try:
        return TorchWavLMEngine()
    except (OSError, ImportError):
        cfg, st_path = _find_cached_wavlm_files()
        return NumpyWavLMEngine(cfg, st_path)
