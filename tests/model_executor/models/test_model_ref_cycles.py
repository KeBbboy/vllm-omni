# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for model/wrapper reference cycles released without cyclic GC."""

from __future__ import annotations

import contextlib
import functools
import gc
import inspect
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.model_executor.models.breeze_tts_2 import reference_encoder as breeze_ref_mod
from vllm_omni.model_executor.models.fish_speech import dac_channels_last as fish_dac_mod
from vllm_omni.model_executor.models.nemotron_voicechat.nemo_vendored.asr import features as nemotron_features_mod

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@contextlib.contextmanager
def _gc_disabled():
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect()


class _IdentityLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = SimpleNamespace(n_head=1, n_local_heads=1, head_dim=2)
        self.attention_norm = nn.Identity()
        self.attention_layer_scale = nn.Identity()
        self.ffn_norm = nn.Identity()
        self.feed_forward = nn.Identity()
        self.ffn_layer_scale = nn.Identity()


def _stub_transformer() -> SimpleNamespace:
    return SimpleNamespace(
        look_ahead_conv=nn.Identity(),
        input_proj=nn.Identity(),
        layers=[_IdentityLayer()],
        norm=nn.Identity(),
        output_proj=nn.Identity(),
    )


def _stub_fake_compile(fn, **kwargs):
    @functools.wraps(fn)
    def _wrapped(*args, **call_kwargs):
        return fn(*args, **call_kwargs)

    return _wrapped


_REAL_TORCH_COMPILE = torch.compile


def _stub_eager_compile(fn, **kwargs):
    return _REAL_TORCH_COMPILE(
        fn,
        backend="eager",
        fullgraph=kwargs.get("fullgraph", False),
        dynamic=kwargs.get("dynamic"),
        options=kwargs.get("options"),
    )


def _patch_breeze_deps(mp: pytest.MonkeyPatch, compile_fn) -> None:
    fake_encoder_cfg = SimpleNamespace(_attn_implementation=None)
    fake_cfg = SimpleNamespace(
        input_sample_rate=24000,
        encode_downsample_rate=1920,
        encoder_config=fake_encoder_cfg,
        encoder_valid_num_quantizers=3,
    )

    class _FakeMimiConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = SimpleNamespace(stride=(1920,))

    class _FakeEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = _FakeMimiConv()

        def encoder_stages(self):
            return (nn.Identity(), nn.Identity(), nn.Identity())

    mp.setattr(breeze_ref_mod, "MimiConv1d", _FakeMimiConv)
    mp.setattr(breeze_ref_mod, "BreezeReferenceConv", lambda source, hop: nn.Identity())
    mp.setattr(
        breeze_ref_mod.Qwen3TTSTokenizerV2Config,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: fake_cfg),
    )
    mp.setattr(
        breeze_ref_mod.Qwen3TTSTokenizerV2Encoder,
        "_from_config",
        staticmethod(lambda *args, **kwargs: _FakeEncoder()),
    )
    mp.setattr(breeze_ref_mod.torch, "compile", compile_fn)


def _fake_breeze_vllm_config() -> SimpleNamespace:
    return SimpleNamespace(model_config=SimpleNamespace(model="dummy", revision=None))


def _patch_torchaudio_mel(mp: pytest.MonkeyPatch) -> None:
    def _fake_melscale_fbanks(n_freqs, f_min, f_max, n_mels, sample_rate, norm, mel_scale):
        return torch.ones((n_freqs, n_mels), dtype=torch.float32)

    mp.setattr(nemotron_features_mod, "HAVE_TORCHAUDIO", True)
    mp.setattr(
        nemotron_features_mod,
        "torchaudio",
        SimpleNamespace(functional=SimpleNamespace(melscale_fbanks=_fake_melscale_fbanks)),
        raising=False,
    )


def test_fish_speech_compile_transformer_releases_without_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class _TestCodec(fish_dac_mod._ChannelsLastCodec):
        @staticmethod
        def _attention(attn, x, freqs, mask):
            calls.append("attn")
            return x

        @staticmethod
        def _attention_kv(attn, x, freqs, mask, cached_k, cached_v):
            calls.append("attn_kv")
            return x, cached_k, cached_v

    with _gc_disabled():
        codec = _TestCodec.__new__(_TestCodec)
        ref = weakref.ref(codec)
        with monkeypatch.context() as mp:
            mp.setattr(fish_dac_mod.torch, "compile", _stub_fake_compile)
            codec.compile_transformer()

        transformer = _stub_transformer()
        x = torch.zeros(1, 2, 2)
        freqs = torch.zeros(1, 2, 1)
        out = codec._transformer_layers(transformer, x, freqs, None)
        assert torch.equal(out, x * 4)
        out_kv, new_kv = codec._transformer_layers_kv(
            transformer, x, freqs, torch.ones(1, 1, 2, 4, dtype=torch.bool), [x], [x]
        )
        assert torch.equal(out_kv, x * 4)
        assert len(new_kv) == 1
        assert calls == ["attn", "attn_kv"]

        del codec, transformer, x, freqs, out, out_kv, new_kv
        assert ref() is None


def test_fish_speech_compile_transformer_real_eager_compile_releases_without_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _TestCodec(fish_dac_mod._ChannelsLastCodec):
        @staticmethod
        def _attention(attn, x, freqs, mask):
            return x + 1.0

    with _gc_disabled():
        codec = _TestCodec.__new__(_TestCodec)
        ref = weakref.ref(codec)
        with monkeypatch.context() as mp:
            mp.setattr(fish_dac_mod.torch, "compile", _stub_eager_compile)
            codec.compile_transformer()

        transformer = _stub_transformer()
        x = torch.ones(1, 2, 2)
        out = codec._transformer_layers(transformer, x, torch.zeros(1, 2, 1), None)
        assert torch.allclose(out, torch.full_like(x, 6.0))

        del codec, transformer, x, out
        assert ref() is None


def test_breeze_reference_encoder_releases_without_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    with _gc_disabled():
        with monkeypatch.context() as mp:
            _patch_breeze_deps(mp, _stub_fake_compile)

            def _fake_encode_impl(
                self: object,
                waveform_frames: torch.Tensor,
                sample_lengths: torch.Tensor,
            ) -> torch.Tensor:
                del self
                calls.append((waveform_frames, sample_lengths))
                return waveform_frames + 1.0

            mp.setattr(
                breeze_ref_mod.BreezeReferenceEncoder,
                "_encode_impl",
                _fake_encode_impl,
            )
            breeze = breeze_ref_mod.BreezeReferenceEncoder(_fake_breeze_vllm_config())

        ref = weakref.ref(breeze)
        assert list(inspect.signature(breeze._compiled_encode).parameters) == ["waveform_frames", "sample_lengths"]
        frames = torch.zeros(1, 2, 1920)
        lengths = torch.tensor([3840], dtype=torch.long)
        out = breeze._compiled_encode(frames, lengths)
        assert torch.allclose(out, frames + 1.0)
        assert len(calls) == 1

        compiled_fn = breeze._compiled_encode
        del breeze, out
        assert ref() is None

        with pytest.raises(ReferenceError):
            compiled_fn(frames, lengths)


def test_breeze_reference_encoder_real_eager_compile_releases_without_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _gc_disabled():
        with monkeypatch.context() as mp:
            _patch_breeze_deps(mp, _stub_eager_compile)
            mp.setattr(
                breeze_ref_mod.BreezeReferenceEncoder,
                "_encode_impl",
                lambda self, waveform_frames, sample_lengths: waveform_frames * 2.0,
            )
            breeze = breeze_ref_mod.BreezeReferenceEncoder(_fake_breeze_vllm_config())

        ref = weakref.ref(breeze)
        frames = torch.ones(1, 2, 4)
        lengths = torch.tensor([8], dtype=torch.long)
        out = breeze._compiled_encode(frames, lengths)
        assert torch.allclose(out, frames * 2.0)

        compiled_fn = breeze._compiled_encode
        del breeze, out
        assert ref() is None

        with pytest.raises(ReferenceError):
            compiled_fn(frames, lengths)


def test_nemotron_filterbank_features_no_grad_releases_without_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_grad_states: list[bool] = []

    class _RecordingFilterbank(nemotron_features_mod.FilterbankFeatures):
        def forward(self, x, seq_len, linear_spec=False):
            seen_grad_states.append(torch.is_grad_enabled())
            if linear_spec:
                raise RuntimeError("boom")
            return x + 1.0, seq_len

    with _gc_disabled():
        with monkeypatch.context() as mp:
            _patch_torchaudio_mel(mp)
            featurizer = _RecordingFilterbank(use_grads=False)

        ref = weakref.ref(featurizer)
        assert list(inspect.signature(featurizer.forward).parameters) == ["x", "seq_len", "linear_spec"]
        x = torch.ones(1, 4, requires_grad=True)
        lengths = torch.tensor([4], dtype=torch.long)

        assert torch.is_grad_enabled()
        out, out_len = featurizer(x, lengths)
        assert torch.is_grad_enabled()
        assert not out.requires_grad
        assert torch.equal(out_len, lengths)
        assert seen_grad_states == [False]

        with pytest.raises(RuntimeError, match="boom"):
            featurizer.forward(x, lengths, linear_spec=True)
        assert torch.is_grad_enabled()
        assert seen_grad_states == [False, False]

        saved_forward = featurizer.forward
        del featurizer, out, out_len
        assert ref() is None

        with pytest.raises(ReferenceError):
            saved_forward(x, lengths)


def test_nemotron_filterbank_features_use_grads_true_keeps_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_grad_states: list[bool] = []

    class _RecordingFilterbank(nemotron_features_mod.FilterbankFeatures):
        def forward(self, x, seq_len, linear_spec=False):
            seen_grad_states.append(torch.is_grad_enabled())
            return x * 2.0, seq_len

    with _gc_disabled():
        with monkeypatch.context() as mp:
            _patch_torchaudio_mel(mp)
            featurizer = _RecordingFilterbank(use_grads=True)

        ref = weakref.ref(featurizer)
        x = torch.ones(1, 4, requires_grad=True)
        lengths = torch.tensor([4], dtype=torch.long)
        out, _ = featurizer(x, lengths)
        assert out.requires_grad
        assert seen_grad_states == [True]

        del featurizer, out, x, lengths
        assert ref() is None
