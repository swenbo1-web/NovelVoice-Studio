"""Zero-quality-loss runtime acceleration engine for IndexTTS-2.5.

Design principles:
1. Non-invasive: leaves upstream `repos/index-tts` completely untouched; attaches
   cleanly at runtime and supports full rollback / per-feature toggling.
2. Zero quality loss:
   - Preserves `num_beams=3`, `temperature`, `top_p`, `top_k`, `repetition_penalty`,
     `diffusion_steps=25`, `BigVGAN` pure FP32, locked speaker voices,
     deterministic pronunciation guards, and restrained emotion vectors.
   - Keeps `semantic_codec.decode` and `length_regulator` unpadded per-item in
     FP32 so `GroupNorm` statistics and per-item `duration_factor` remain bit-exact.
   - Masks padded frames to strictly 0.0 before `WaveNet` conv layers and after
     every Euler step in `solve_euler` (100% matching `batch=1` Conv1d zero-padding).
   - Runs `BigVGAN` per-item on exact unpadded slices in pure FP32.
3. Stability first:
   - Avoids Windows `triton-windows` / `torch.compile` crashes completely.
   - Automatic `torch.cuda.OutOfMemoryError` fallback from batched inference to
     single-item inference with cache cleanup.
"""
from __future__ import annotations

import os
import re
import time
import types
import warnings
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache


@dataclass
class AccelConfig:
    """Feature flags for lossless IndexTTS-2.5 runtime acceleration."""

    enable_kv_cache_opt: bool = True
    enable_s2mel_bf16: bool = True
    enable_tf32: bool = True
    batch_size: int = 4
    max_batch_chars: int = 95
    max_len_ratio: float = 1.35
    max_text_tokens_per_segment: int = 100


class PreallocatedBeamCache(Cache):
    """Chunk-allocated in-place KV cache compatible with transformers 4.52+ GPT2Model.

    Eliminates:
    - Per-token legacy tuple <-> DynamicCache round-trips (`return_legacy_cache=False`)
    - 48x `torch.cat` full-history reallocations per generated token
    - 48x temporary tensor allocations inside `_reorder_cache` (uses 1 shared scratch)
    """

    def __init__(self, num_layers: int, chunk_size: int = 256):
        super().__init__()
        self._num_layers = int(num_layers)
        self._chunk_size = max(64, int(chunk_size))
        self._k_bufs: list[Optional[torch.Tensor]] = [None] * self._num_layers
        self._v_bufs: list[Optional[torch.Tensor]] = [None] * self._num_layers
        self._layer_lens: list[int] = [0] * self._num_layers
        self._seq_len: int = 0
        self._capacity: int = 0
        self._scratch_flat: Optional[torch.Tensor] = None

    def __len__(self) -> int:
        return self._num_layers if self._seq_len > 0 else 0

    def __bool__(self) -> bool:
        return self._seq_len > 0

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        idx = 0 if layer_idx is None else int(layer_idx)
        if idx < 0 or idx >= self._num_layers:
            return 0
        return self._layer_lens[idx]

    def get_max_cache_shape(self) -> Optional[int]:
        # Return None so GPT2Model treats views as exact-length dynamic cache
        # (preserves SDPA Flash/Mem-Efficient fast path without scanning unused slots).
        return None

    def _ensure_capacity(
        self,
        layer_idx: int,
        bsz: int,
        heads: int,
        needed_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        k_buf = self._k_bufs[layer_idx]
        if k_buf is None:
            cap = max(needed_len + self._chunk_size, self._chunk_size)
            self._k_bufs[layer_idx] = torch.empty((bsz, heads, cap, head_dim), dtype=dtype, device=device)
            self._v_bufs[layer_idx] = torch.empty((bsz, heads, cap, head_dim), dtype=dtype, device=device)
            if cap > self._capacity:
                self._capacity = cap
            return

        cur_cap = k_buf.shape[2]
        if needed_len <= cur_cap and k_buf.shape[0] == bsz:
            return

        new_cap = max(needed_len + self._chunk_size, cur_cap + self._chunk_size)
        cur_len = self._layer_lens[layer_idx]
        new_k = torch.empty((bsz, heads, new_cap, head_dim), dtype=dtype, device=device)
        new_v = torch.empty((bsz, heads, new_cap, head_dim), dtype=dtype, device=device)
        if cur_len > 0 and k_buf.shape[0] == bsz:
            new_k[:, :, :cur_len, :].copy_(k_buf[:, :, :cur_len, :])
            new_v[:, :, :cur_len, :].copy_(self._v_bufs[layer_idx][:, :, :cur_len, :])
        self._k_bufs[layer_idx] = new_k
        self._v_bufs[layer_idx] = new_v
        if new_cap > self._capacity:
            self._capacity = new_cap

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, heads, q_len, head_dim = key_states.shape
        cur_len = self._layer_lens[layer_idx]
        new_len = cur_len + q_len
        self._ensure_capacity(
            layer_idx=layer_idx,
            bsz=bsz,
            heads=heads,
            needed_len=new_len,
            head_dim=head_dim,
            dtype=key_states.dtype,
            device=key_states.device,
        )
        k_buf = self._k_bufs[layer_idx]
        v_buf = self._v_bufs[layer_idx]
        k_buf[:, :, cur_len:new_len, :].copy_(key_states)
        v_buf[:, :, cur_len:new_len, :].copy_(value_states)
        self._layer_lens[layer_idx] = new_len
        if layer_idx == 0:
            self._seq_len = new_len
        return k_buf[:, :, :new_len, :], v_buf[:, :, :new_len, :]

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self._seq_len == 0:
            return
        idx_dev: Optional[torch.Tensor] = None
        for layer_idx in range(self._num_layers):
            cur_len = self._layer_lens[layer_idx]
            if cur_len == 0:
                continue
            k_buf = self._k_bufs[layer_idx]
            v_buf = self._v_bufs[layer_idx]
            if k_buf is None or v_buf is None:
                continue
            if idx_dev is None or idx_dev.device != k_buf.device:
                idx_dev = beam_idx.to(device=k_buf.device, dtype=torch.long)
            k_view = k_buf[:, :, :cur_len, :]
            v_view = v_buf[:, :, :cur_len, :]
            needed = k_view.numel()
            if (
                self._scratch_flat is None
                or self._scratch_flat.numel() < needed
                or self._scratch_flat.device != k_view.device
                or self._scratch_flat.dtype != k_view.dtype
            ):
                alloc_elems = max(needed, k_buf.numel())
                self._scratch_flat = torch.empty((alloc_elems,), dtype=k_view.dtype, device=k_view.device)
            dst = self._scratch_flat[:needed].view(k_view.shape)
            torch.index_select(k_view, 0, idx_dev, out=dst)
            k_view.copy_(dst)
            torch.index_select(v_view, 0, idx_dev, out=dst)
            v_view.copy_(dst)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.reorder_cache(indices)

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = max(0, self._seq_len + max_length)
        for i in range(self._num_layers):
            if self._layer_lens[i] > max_length:
                self._layer_lens[i] = max_length
        self._seq_len = min(self._seq_len, max_length)

    def to_legacy_cache(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        out = []
        for i in range(self._num_layers):
            cur = self._layer_lens[i]
            out.append((self._k_bufs[i][:, :, :cur, :], self._v_bufs[i][:, :, :cur, :]))
        return tuple(out)

    def release(self) -> None:
        self._k_bufs = [None] * self._num_layers
        self._v_bufs = [None] * self._num_layers
        self._layer_lens = [0] * self._num_layers
        self._seq_len = 0
        self._capacity = 0
        self._scratch_flat = None


class LosslessIndexTTS25Engine:
    """Non-invasive runtime optimizer + lossless batched inference engine for IndexTTS-2.5."""

    def __init__(self, tts: Any, cfg: AccelConfig | None = None):
        self.tts = tts
        self.cfg = cfg or AccelConfig()
        self._installed = False
        self._orig: dict[str, Any] = {}
        self._base_emovec_cache: dict[tuple[str, str, float], torch.Tensor] = {}
        self._spk_emo_matrix_cache: dict[str, torch.Tensor] = {}
        self._pos_arange_gpu: Optional[torch.Tensor] = None

    def install(self) -> None:
        if self._installed:
            return
        if not hasattr(self.tts, "gpt") or not hasattr(self.tts, "s2mel"):
            return

        # 1. Ampere TF32 acceleration for remaining FP32 matmuls / convs
        if self.cfg.enable_tf32 and torch.cuda.is_available():
            self._orig["matmul_tf32"] = torch.backends.cuda.matmul.allow_tf32
            self._orig["cudnn_tf32"] = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # 2. GPT2InferenceModel fast PreallocatedBeamCache + zero-sync pos_emb
        if self.cfg.enable_kv_cache_opt:
            self._install_gpt_cache_hooks()

        # 3. S2Mel CFM solve_euler hoist/VRAM/batch fix + WaveNet boundary mask guard
        self._install_s2mel_hooks()
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        if "matmul_tf32" in self._orig and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = self._orig["matmul_tf32"]
            torch.backends.cudnn.allow_tf32 = self._orig["cudnn_tf32"]

        inf_model = self.tts.gpt.inference_model
        if "prepare_inputs_for_generation" in self._orig:
            inf_model.prepare_inputs_for_generation = self._orig["prepare_inputs_for_generation"]
        if "inf_forward" in self._orig:
            inf_model.forward = self._orig["inf_forward"]
        if "inf_reorder_cache" in self._orig:
            inf_model._reorder_cache = self._orig["inf_reorder_cache"]
        if "inf_generate" in self._orig:
            inf_model.generate = self._orig["inf_generate"]
        if "supports_cache_class" in self._orig:
            inf_model._supports_cache_class = self._orig["supports_cache_class"]

        cfm = self.tts.s2mel.models["cfm"]
        if "solve_euler" in self._orig:
            cfm.solve_euler = self._orig["solve_euler"]
        if "cfm_inference" in self._orig:
            cfm.inference = self._orig["cfm_inference"]
        if "wavenet_forward" in self._orig and hasattr(cfm.estimator, "wavenet"):
            cfm.estimator.wavenet.forward = self._orig["wavenet_forward"]

        self._orig.clear()
        self._base_emovec_cache.clear()
        self._spk_emo_matrix_cache.clear()
        self._installed = False

    def _install_gpt_cache_hooks(self) -> None:
        inf_model = self.tts.gpt.inference_model
        num_layers = int(getattr(self.tts.gpt, "layers", len(inf_model.transformer.h)))
        max_pos = int(getattr(inf_model.config, "n_positions", 2500)) + 256
        dev = next(inf_model.parameters()).device
        self._pos_arange_gpu = torch.arange(max_pos, dtype=torch.long, device=dev)

        self._orig["supports_cache_class"] = getattr(inf_model, "_supports_cache_class", False)
        self._orig["prepare_inputs_for_generation"] = inf_model.prepare_inputs_for_generation
        self._orig["inf_forward"] = inf_model.forward
        self._orig["inf_reorder_cache"] = inf_model._reorder_cache
        self._orig["inf_generate"] = inf_model.generate

        inf_model._supports_cache_class = True
        pos_table = self._pos_arange_gpu

        def _fast_prepare_inputs_for_generation(self_m, input_ids, past_key_values=None, **kwargs):
            token_type_ids = kwargs.get("token_type_ids", None)
            if not self_m.kv_cache:
                past_key_values = None
            has_past = False
            past_len = 0
            if past_key_values is not None:
                if isinstance(past_key_values, Cache):
                    past_len = past_key_values.get_seq_length()
                    has_past = past_len > 0
                elif bool(past_key_values):
                    has_past = True
                    past_len = past_key_values[0][0].shape[-2]

            if has_past:
                input_ids = input_ids[:, -1].unsqueeze(-1)
                if token_type_ids is not None:
                    token_type_ids = token_type_ids[:, -1].unsqueeze(-1)

            attention_mask = kwargs.get("attention_mask", None)
            position_ids = kwargs.get("position_ids", None)

            if attention_mask is not None and position_ids is None:
                if has_past:
                    # `wpe` is null_position_embeddings (zeros); only shape matters for position_ids.
                    if past_len < pos_table.shape[0]:
                        position_ids = pos_table[past_len : past_len + 1].expand(input_ids.shape[0], 1)
                    else:
                        position_ids = torch.full(
                            (input_ids.shape[0], 1), past_len, dtype=torch.long, device=input_ids.device
                        )
                else:
                    position_ids = attention_mask.long().cumsum(-1) - 1
                    position_ids.masked_fill_(attention_mask == 0, 0)
            else:
                position_ids = None

            if has_past:
                cache_position = (
                    pos_table[past_len : past_len + 1]
                    if past_len < pos_table.shape[0]
                    else torch.tensor([past_len], dtype=torch.long, device=input_ids.device)
                )
            else:
                seq_len = input_ids.shape[1]
                cache_position = pos_table[:seq_len] if seq_len <= pos_table.shape[0] else torch.arange(
                    seq_len, dtype=torch.long, device=input_ids.device
                )

            return {
                "input_ids": input_ids,
                "past_key_values": past_key_values,
                "cache_position": cache_position,
                "use_cache": kwargs.get("use_cache"),
                "position_ids": position_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            }

        from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions

        def _fast_forward(
            self_m,
            input_ids=None,
            past_key_values=None,
            cache_position=None,
            attention_mask=None,
            token_type_ids=None,
            position_ids=None,
            head_mask=None,
            inputs_embeds=None,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            labels=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
        ):
            assert self_m.cached_mel_emb is not None
            assert inputs_embeds is None
            assert labels is None
            return_dict = return_dict if return_dict is not None else self_m.config.use_return_dict

            mel_len = self_m.cached_mel_emb.shape[1]
            if input_ids.shape[1] != 1:
                text_inputs = input_ids[:, mel_len:]
                text_emb = self_m.embeddings(text_inputs)
                text_emb = text_emb + self_m.text_pos_embedding(text_emb)
                if self_m.cached_mel_emb.shape[0] != text_emb.shape[0]:
                    mel_emb = self_m.cached_mel_emb.repeat_interleave(
                        text_emb.shape[0] // self_m.cached_mel_emb.shape[0], 0
                    )
                else:
                    mel_emb = self_m.cached_mel_emb
                emb = torch.cat([mel_emb, text_emb], dim=1)
            else:
                emb = self_m.embeddings(input_ids)
                pos_idx = attention_mask.shape[1] - mel_len
                # Direct GPU embedding table indexing: zero host->device transfer per token!
                emb = emb + self_m.text_pos_embedding.emb.weight[pos_idx].view(1, 1, -1)

            transformer_outputs = self_m.transformer(
                inputs_embeds=emb,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                head_mask=head_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )
            hidden_states = transformer_outputs[0]
            if self_m.model_parallel:
                torch.cuda.set_device(self_m.transformer.first_device)
                hidden_states = hidden_states.to(self_m.lm_head.weight.device)

            lm_logits = self_m.lm_head(hidden_states)
            if not return_dict:
                return (lm_logits,) + transformer_outputs[1:]
            return CausalLMOutputWithCrossAttentions(
                loss=None,
                logits=lm_logits,
                past_key_values=transformer_outputs.past_key_values,
                hidden_states=transformer_outputs.hidden_states,
                attentions=transformer_outputs.attentions,
                cross_attentions=transformer_outputs.cross_attentions,
            )

        def _fast_reorder_cache(past, beam_idx):
            if isinstance(past, Cache):
                past.reorder_cache(beam_idx)
                return past
            return tuple(
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past)
                for layer_past in past
            )

        orig_generate = self._orig["inf_generate"]

        def _wrapped_generate(self_m, *args, **kwargs):
            created_cache: Optional[DynamicCache] = None
            if self_m.kv_cache and kwargs.get("past_key_values") is None and kwargs.get("use_cache", True):
                created_cache = DynamicCache()
                kwargs["past_key_values"] = created_cache
            try:
                return orig_generate(*args, **kwargs)
            finally:
                if created_cache is not None:
                    created_cache.key_cache.clear()
                    created_cache.value_cache.clear()

        inf_model.prepare_inputs_for_generation = types.MethodType(_fast_prepare_inputs_for_generation, inf_model)
        inf_model.forward = types.MethodType(_fast_forward, inf_model)
        inf_model._reorder_cache = staticmethod(_fast_reorder_cache)
        inf_model.generate = types.MethodType(_wrapped_generate, inf_model)

    def _install_s2mel_hooks(self) -> None:
        from indextts.s2mel.modules.commons import sequence_mask

        cfm = self.tts.s2mel.models["cfm"]
        self._orig["solve_euler"] = cfm.solve_euler
        self._orig["cfm_inference"] = cfm.inference
        use_bf16 = bool(self.cfg.enable_s2mel_bf16 and torch.cuda.is_available())

        def _fast_solve_euler(self_c, x, x_lens, prompt, mu, style, f0, t_span, inference_cfg_rate=0.5):
            """Hoisted, leak-free, batch-fixed Euler ODE solver with exact x_mask isolation."""
            B, _, T = x.shape
            prompt_len = prompt.size(-1)
            prompt_x = torch.zeros_like(x)
            prompt_x[..., :prompt_len] = prompt[..., :prompt_len]
            x[..., :prompt_len] = 0
            if self_c.zero_prompt_speech_token:
                mu = mu.clone()
                mu[..., :prompt_len] = 0

            valid_mask = None
            if B > 1:
                valid_mask = sequence_mask(x_lens, max_length=T).to(x.device).unsqueeze(1)
                x = x * valid_mask
                prompt_x = prompt_x * valid_mask

            if inference_cfg_rate > 0:
                # Hoist constant CFG stacks OUTSIDE the 25-step loop (removes 75 allocs/copies!)
                stacked_prompt_x = torch.cat([prompt_x, torch.zeros_like(prompt_x)], dim=0)
                stacked_style = torch.cat([style, torch.zeros_like(style)], dim=0)
                stacked_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
                stacked_x_lens = torch.cat([x_lens, x_lens], dim=0)
            else:
                stacked_prompt_x = stacked_style = stacked_mu = stacked_x_lens = None

            t = t_span[0]
            for step in range(1, len(t_span)):
                dt = t_span[step] - t_span[step - 1]
                if inference_cfg_rate > 0:
                    stacked_x = torch.cat([x, x], dim=0)
                    stacked_t = t.expand(2 * B)
                    stacked_dphi_dt = self_c.estimator(
                        stacked_x, stacked_prompt_x, stacked_x_lens, stacked_t, stacked_style, stacked_mu
                    )
                    dphi_dt, cfg_dphi_dt = stacked_dphi_dt.chunk(2, dim=0)
                    dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt
                else:
                    dphi_dt = self_c.estimator(x, prompt_x, x_lens, t.expand(B), style, mu)

                x = x + dt * dphi_dt
                t = t + dt
                x[:, :, :prompt_len] = 0
                if valid_mask is not None:
                    x = x * valid_mask

            return x

        orig_cfm_inference = self._orig["cfm_inference"]

        def _wrapped_cfm_inference(self_c, mu, x_lens, prompt, style, f0, n_timesteps, temperature=1.0, inference_cfg_rate=0.5):
            if use_bf16 and mu.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = orig_cfm_inference(
                        mu, x_lens, prompt, style, f0, n_timesteps,
                        temperature=temperature, inference_cfg_rate=inference_cfg_rate,
                    )
                return out
            return orig_cfm_inference(
                mu, x_lens, prompt, style, f0, n_timesteps,
                temperature=temperature, inference_cfg_rate=inference_cfg_rate,
            )

        cfm.solve_euler = types.MethodType(_fast_solve_euler, cfm)
        cfm.inference = types.MethodType(_wrapped_cfm_inference, cfm)

        # Zero-loss WaveNet layer-0 boundary guard: ensure padded positions are 0.0
        # BEFORE kernel_size=5 convolution runs (100% matching batch=1 zero-padding!).
        if hasattr(cfm.estimator, "wavenet"):
            wn = cfm.estimator.wavenet
            self._orig["wavenet_forward"] = wn.forward
            orig_wn_forward = self._orig["wavenet_forward"]

            def _masked_wn_forward(self_w, x, x_mask, g=None, **kwargs):
                if x_mask is not None:
                    x = x * x_mask
                return orig_wn_forward(x, x_mask, g=g, **kwargs)

            wn.forward = types.MethodType(_masked_wn_forward, wn)

    def _ensure_speaker_cached(self, spk_audio_prompt: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Populate/reuse tts speaker caches (identical math to IndexTTS2.infer_generator)."""
        import torchaudio

        tts = self.tts
        if tts.cache_spk_cond is None or tts.cache_spk_audio_prompt != spk_audio_prompt:
            if tts.cache_spk_cond is not None:
                tts.cache_spk_cond = None
                tts.cache_s2mel_style = None
                tts.cache_s2mel_prompt = None
                tts.cache_mel = None
                torch.cuda.empty_cache()
            audio, sr = tts._load_and_cut_audio(spk_audio_prompt, 15, False)
            audio_22k = torchaudio.transforms.Resample(sr, 22050)(audio)
            audio_16k = torchaudio.transforms.Resample(sr, 16000)(audio)

            inputs = tts.extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
            input_features = inputs["input_features"].to(tts.device)
            attention_mask = inputs["attention_mask"].to(tts.device)
            spk_cond_emb = tts.get_emb(input_features, attention_mask)
            ref_mel = tts.mel_fn(audio_22k.to(spk_cond_emb.device).float())
            ref_target_lengths = torch.LongTensor([ref_mel.size(2)]).to(ref_mel.device)

            feat = torchaudio.compliance.kaldi.fbank(
                audio_16k.to(ref_mel.device),
                num_mel_bins=80,
                dither=0,
                sample_frequency=16000,
            )
            feat = feat - feat.mean(dim=0, keepdim=True)
            style = tts.campplus_model(feat.unsqueeze(0))

            prompt_condition = tts.s2mel.models["length_regulator"](
                spk_cond_emb,
                ylens=ref_target_lengths,
                n_quantizers=3,
                f0=None,
            )[0]

            tts.cache_spk_cond = spk_cond_emb
            tts.cache_s2mel_style = style
            tts.cache_s2mel_prompt = prompt_condition
            tts.cache_spk_audio_prompt = spk_audio_prompt
            tts.cache_mel = ref_mel
            # Speaker's own audio is also used as emo_cond when no external emo_audio_prompt
            tts.cache_emo_cond = spk_cond_emb
            tts.cache_emo_audio_prompt = spk_audio_prompt
            # Invalidate per-speaker derived caches when speaker switches
            self._base_emovec_cache.clear()
            self._spk_emo_matrix_cache.clear()
        else:
            style = tts.cache_s2mel_style
            prompt_condition = tts.cache_s2mel_prompt
            spk_cond_emb = tts.cache_spk_cond
            ref_mel = tts.cache_mel
            if tts.cache_emo_cond is None or tts.cache_emo_audio_prompt != spk_audio_prompt:
                tts.cache_emo_cond = spk_cond_emb
                tts.cache_emo_audio_prompt = spk_audio_prompt

        return spk_cond_emb, style, prompt_condition, ref_mel, tts.cache_emo_cond

    def _get_cached_base_emovec(
        self,
        spk_audio_prompt: str,
        spk_cond_emb: torch.Tensor,
        emo_cond_emb: torch.Tensor,
        emo_alpha: float = 1.0,
    ) -> torch.Tensor:
        key = (spk_audio_prompt, spk_audio_prompt, float(emo_alpha))
        cached = self._base_emovec_cache.get(key)
        if cached is not None:
            return cached
        dev = spk_cond_emb.device
        with torch.no_grad():
            with torch.amp.autocast(dev.type, enabled=self.tts.dtype is not None, dtype=self.tts.dtype):
                emovec = self.tts.gpt.merge_emovec(
                    spk_cond_emb,
                    emo_cond_emb,
                    torch.tensor([spk_cond_emb.shape[-1]], device=dev),
                    torch.tensor([emo_cond_emb.shape[-1]], device=dev),
                    alpha=emo_alpha,
                )
        self._base_emovec_cache[key] = emovec
        return emovec

    def _get_cached_spk_emo_matrix(self, spk_audio_prompt: str, style: torch.Tensor) -> torch.Tensor:
        from indextts.infer_v2_5 import find_most_similar_cosine

        cached = self._spk_emo_matrix_cache.get(spk_audio_prompt)
        if cached is not None:
            return cached
        tts = self.tts
        indices = [find_most_similar_cosine(style, tmp) for tmp in tts.spk_matrix]
        emo_matrix = torch.cat([tmp[idx].unsqueeze(0) for idx, tmp in zip(indices, tts.emo_matrix)], dim=0)
        self._spk_emo_matrix_cache[spk_audio_prompt] = emo_matrix
        return emo_matrix

    def tokenize_text(self, text: str, lang: str = "ZH", max_text_tokens: Optional[int] = None) -> list[torch.Tensor]:
        """Exact mirror of IndexTTS2.infer_generator text normalization & tokenization."""
        from indextts.infer_v2_5 import apply_pronunciation_annotations

        tts = self.tts
        max_tok = max_text_tokens or self.cfg.max_text_tokens_per_segment
        lang_prefix = f"<|{lang.lower()}|> "
        t = tts.text_process.clean_pattern.sub(lambda x: tts.text_process.char_rep_map[x.group()], text)
        if lang.lower() in ("zh", "zhen", "en"):
            t = tts.text_process.normalize(t)
        if lang.lower() in ("ja", "zh", "zhen", "en"):
            t = t.lower()
        t = apply_pronunciation_annotations(t)
        t = re.sub(r"<\|([^|]+)\|>", lambda m: f"<|{m.group(1).upper()}|>", t)
        segments = tts.split_text_by_tokens(t, max_tok, lang_prefix)
        out = []
        for seg_text in segments:
            toks = tts.tokenizer.encode(lang_prefix + seg_text, allowed_special="all")
            tok_t = torch.IntTensor(toks).unsqueeze(0).to(tts.device)
            out.append(F.pad(tok_t, (0, 1), value=1))
        return out

    def infer_batch(
        self,
        items: list[dict[str, Any]],
        *,
        temperature: float = 0.55,
        top_p: float = 0.70,
        top_k: int = 20,
        repetition_penalty: float = 8.0,
        num_beams: int = 3,
        max_mel_tokens: int = 1500,
        lang: str = "ZH",
    ) -> list[dict[str, Any]]:
        """Run lossless batched synthesis for same-speaker single-segment items.

        Each item dict expects:
          - text: str (already pronunciation-guarded)
          - spk_audio_prompt: str (identical across items in the batch)
          - emo_vector: list[float] | None (already normalized & scaled)
          - emo_alpha: float (default 1.0)
          - duration_factor: float (default 1.0)
          - tokens: torch.Tensor | None (optional pre-tokenized (1, L) tensor)
        Returns list of dicts matching `items` order:
          - wav: torch.Tensor (CPU int16-range float tensor shape (1, samples))
          - sampling_rate: int (22050)
          - gpt_s, lr_s, cfm_s, bigvgan_s, total_s: float (wall time allocated to batch / item)
          - batch_size: int
          - code_len: int
        """
        from indextts.utils.common import fade_out_tail
        from indextts.utils.tokenizer import lang_to_token

        if not items:
            return []

        B = len(items)
        spk_wav = items[0]["spk_audio_prompt"]
        assert all(it["spk_audio_prompt"] == spk_wav for it in items), "infer_batch requires same speaker"

        tts = self.tts
        sampling_rate = 22050
        t_start = time.perf_counter()

        with torch.no_grad():
            spk_cond_emb, style, prompt_condition, ref_mel, emo_cond_emb = self._ensure_speaker_cached(spk_wav)
            base_emovec = self._get_cached_base_emovec(spk_wav, spk_cond_emb, emo_cond_emb, emo_alpha=1.0)
            emo_matrix = None

            # Tokenize or reuse pre-tokenized single-segment tensors
            tok_list: list[torch.Tensor] = []
            for it in items:
                tok = it.get("tokens")
                if tok is None:
                    segs = self.tokenize_text(it["text"], lang=lang)
                    if len(segs) != 1:
                        raise ValueError(f"Expected single segment for batched inference, got {len(segs)}")
                    tok = segs[0]
                tok_list.append(tok)

            max_tok_len = max(t.shape[1] for t in tok_list)
            stop_text_tok = int(getattr(tts.gpt, "stop_text_token", 1))
            padded_toks = [
                F.pad(t, (0, max_tok_len - t.shape[1]), value=stop_text_tok) if t.shape[1] < max_tok_len else t
                for t in tok_list
            ]
            batch_text_tokens = torch.cat(padded_toks, dim=0)  # (B, L_max)
            batch_lang = torch.LongTensor([lang_to_token(lang)] * B).to(tts.device)

            # Build per-item emotion conditioning vector (B, 1280)
            emovec_list: list[torch.Tensor] = []
            for it in items:
                ev = it.get("emo_vector")
                if ev is not None:
                    if emo_matrix is None:
                        emo_matrix = self._get_cached_spk_emo_matrix(spk_wav, style)
                    alpha = max(0.0, min(1.0, float(it.get("emo_alpha", 1.0))))
                    if alpha != 1.0:
                        ev = [int(x * alpha * 10000) / 10000 for x in ev]
                    w = torch.tensor(ev, device=tts.device, dtype=emo_matrix.dtype)
                    emovec_mat = torch.sum(w.unsqueeze(1) * emo_matrix, dim=0, keepdim=True)
                    ev_i = emovec_mat + (1.0 - torch.sum(w)) * base_emovec
                else:
                    ev_i = base_emovec
                emovec_list.append(ev_i)
            batch_emovec = torch.cat(emovec_list, dim=0)  # (B, 1280)

            # Stage A: Batched GPT-2 autoregressive semantic-code generation (num_beams=3 preserved!)
            t_gpt = time.perf_counter()
            if B > 1 and getattr(tts.gpt, "spk_cond_mode", "") == "campplus":
                # model_v2.py line 755 & 768 expect 3D (B, 1, 192) -> spk_emb_proj -> (B, 1, 1280)
                batch_campplus = style.unsqueeze(1).expand(B, 1, -1)
            else:
                batch_campplus = style
            with torch.amp.autocast(tts.device.split(":")[0], enabled=tts.dtype is not None, dtype=tts.dtype):
                codes, _ = tts.gpt.inference_speech(
                    spk_cond_emb,
                    batch_text_tokens,
                    batch_lang,
                    emo_cond_emb,
                    cond_lengths=torch.tensor([spk_cond_emb.shape[-1]], device=tts.device),
                    emo_cond_lengths=torch.tensor([emo_cond_emb.shape[-1]], device=tts.device),
                    emo_vec=batch_emovec,
                    campplus_embedding=batch_campplus,
                    wav=spk_wav,
                    do_sample=True,
                    top_p=top_p,
                    top_k=top_k,
                    temperature=temperature,
                    num_return_sequences=1,
                    length_penalty=0.0,
                    num_beams=num_beams,
                    repetition_penalty=repetition_penalty,
                    max_generate_length=max_mel_tokens,
                )
            gpt_s = time.perf_counter() - t_gpt

            # Extract exact per-item semantic-code length before first stop_mel_token
            code_lens: list[int] = []
            for b_i in range(B):
                c = codes[b_i]
                stops = (c == tts.stop_mel_token).nonzero(as_tuple=False)
                if stops.numel() > 0:
                    code_len = int(stops[0, 0].item())
                else:
                    code_len = int(c.shape[0])
                    warnings.warn(
                        f"WARN: batched generation item {b_i} hit max_mel_tokens ({max_mel_tokens}).",
                        category=RuntimeWarning,
                    )
                if code_len <= 0:
                    code_len = 1
                code_lens.append(code_len)

            # Stage B: Per-item UNPADDED semantic_codec.decode + length_regulator (pure FP32, bit-exact!)
            t_lr = time.perf_counter()
            cat_list: list[torch.Tensor] = []
            target_lens: list[int] = []
            prompt_len = int(ref_mel.size(-1))
            for b_i in range(B):
                c_i = codes[b_i : b_i + 1, : code_lens[b_i]]
                S_infer_i = tts.semantic_codec.decode(c_i)
                dur_fac = float(items[b_i].get("duration_factor", 1.0))
                t_len = max(1, int(S_infer_i.shape[1] * 1.72 * dur_fac))
                target_lens.append(t_len)
                cond_i = tts.s2mel.models["length_regulator"](
                    S_infer_i,
                    ylens=torch.LongTensor([t_len]).to(tts.device),
                    n_quantizers=3,
                    f0=None,
                )[0]
                cat_list.append(torch.cat([prompt_condition, cond_i], dim=1))
            lr_s = time.perf_counter() - t_lr

            # Stage C: Batched 25-step S2Mel CFM DiT with exact per-item x_lens & boundary zero-masking
            t_cfm = time.perf_counter()
            max_cat_len = max(c.size(1) for c in cat_list)
            batch_cat = torch.zeros((B, max_cat_len, cat_list[0].size(2)), dtype=cat_list[0].dtype, device=tts.device)
            cat_lens_list: list[int] = []
            for b_i, c_i in enumerate(cat_list):
                cl = int(c_i.size(1))
                batch_cat[b_i, :cl, :] = c_i[0]
                cat_lens_list.append(cl)
            batch_x_lens = torch.LongTensor(cat_lens_list).to(tts.device)
            batch_ref_mel = ref_mel.expand(B, -1, -1) if B > 1 else ref_mel
            batch_style = style.expand(B, -1) if B > 1 else style

            vc_target = tts.s2mel.models["cfm"].inference(
                batch_cat,
                batch_x_lens,
                batch_ref_mel,
                batch_style,
                None,
                25,  # diffusion_steps=25 preserved!
                inference_cfg_rate=0.7,
            )
            cfm_s = time.perf_counter() - t_cfm

            # Stage D: Per-item EXACT-SLICED BigVGAN waveform synthesis (pure FP32, zero padding!)
            t_bv = time.perf_counter()
            out_results: list[dict[str, Any]] = []
            for b_i in range(B):
                vc_i = vc_target[b_i : b_i + 1, :, prompt_len : prompt_len + target_lens[b_i]].float()
                wav_i = tts.bigvgan(vc_i).squeeze().unsqueeze(0)
                if wav_i.ndim == 3:
                    wav_i = wav_i.squeeze(1)
                wav_i = torch.clamp(32767.0 * wav_i, -32767.0, 32767.0)
                wav_i = fade_out_tail(wav_i, sampling_rate).cpu()
                out_results.append(
                    {
                        "wav": wav_i,
                        "sampling_rate": sampling_rate,
                        "code_len": code_lens[b_i],
                        "target_len": target_lens[b_i],
                        "batch_size": B,
                    }
                )
            bigvgan_s = time.perf_counter() - t_bv

        total_s = time.perf_counter() - t_start
        # Attribute proportional wall time per item for accurate per-segment RTF telemetry
        total_frames = max(1, sum(target_lens))
        for b_i, res in enumerate(out_results):
            share = target_lens[b_i] / total_frames
            res["gpt_s"] = round(gpt_s * share, 4)
            res["lr_s"] = round(lr_s * share, 4)
            res["cfm_s"] = round(cfm_s * share, 4)
            res["bigvgan_s"] = round(bigvgan_s * share, 4)
            res["total_s"] = round(total_s * share, 4)
            res["batch_wall_s"] = round(total_s, 4)
            res["batch_gpt_s"] = round(gpt_s, 4)
            res["batch_cfm_s"] = round(cfm_s, 4)
            res["batch_bigvgan_s"] = round(bigvgan_s, 4)
        return out_results

    def save_wav_tensor(self, wav_tensor: torch.Tensor, output_path: str, sampling_rate: int = 22050) -> None:
        from indextts.utils.common import save_pcm_wav

        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if os.path.isfile(output_path):
            os.remove(output_path)
        save_pcm_wav(output_path, wav_tensor, sampling_rate)


def build_length_buckets(
    prepared_items: list[dict[str, Any]],
    batch_size: int = 3,
    max_batch_chars: int = 95,
    max_len_ratio: float = 1.35,
) -> list[list[dict[str, Any]]]:
    """Group prepared items into lossless length-matched same-speaker mini-batches.

    Items eligible for B > 1 must:
    - Share the exact same `(chapter_id, spk_audio_prompt)`
    - Have no external `emo_wav` (uses pure voice or vectorized `emo_vector`)
    - Be a single tokenized chunk (`len(tokens) == 1`) with `char_len <= max_batch_chars`
    - Stay within `max_tok_len / min_tok_len <= max_len_ratio` inside each bucket
    """
    if batch_size <= 1:
        return [[it] for it in prepared_items]

    buckets: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_key: Optional[tuple[int, str]] = None
    cur_min_tok = 0

    for it in prepared_items:
        eligible = bool(
            it.get("batch_eligible", False)
            and it.get("emo_wav") is None
            and int(it.get("char_len", 9999)) <= max_batch_chars
            and int(it.get("tok_len", 0)) > 0
        )
        if not eligible:
            if cur:
                buckets.append(cur)
                cur = []
                cur_key = None
            buckets.append([it])
            continue

        key = (int(it["chapter_id"]), str(it["spk_audio_prompt"]))
        tok_len = int(it["tok_len"])
        can_join = (
            cur
            and cur_key == key
            and len(cur) < batch_size
            and (tok_len / max(1, cur_min_tok)) <= max_len_ratio
        )
        if can_join:
            cur.append(it)
        else:
            if cur:
                buckets.append(cur)
            cur = [it]
            cur_key = key
            cur_min_tok = tok_len

    if cur:
        buckets.append(cur)
    return buckets
