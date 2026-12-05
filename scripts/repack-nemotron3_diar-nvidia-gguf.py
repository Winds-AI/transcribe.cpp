"""
repack-nemotron3_diar-nvidia-gguf.py - rewrite NVIDIA's published
Nemotron-3-Diarization GGUF (the NeMo-Speech.cpp layout,
`general.architecture = sortformer`, `sortformer.version = v3`) into the
transcribe.cpp `nemotron3_diar` layout, without touching tensor bytes.

Both files come from the same .nemo (revision f667ed73) and every tensor
the C++ graph reads has the same shape and ggml layout, so this is a
lossless rename: Q8_0 / F16 / F32 payloads are copied as-is. What changes:

  * general.architecture  sortformer -> nemotron3_diar
  * metadata              sortformer.* -> stt.nemotron3_diar.* / stt.frontend.*
                          (seconds -> samples for win/hop; derived frame_hop,
                          output_hop; NeMo defaults for keys NVIDIA omits:
                          layer_norm_eps 1e-5, activation gelu, max_index 99999)
  * stream defaults       transcribe.cpp card default (very_high_latency:
                          spkcache 264, fifo 40, chunk 340, rc 40, update 300)
                          instead of NVIDIA's 264/0/264/0/264, so the
                          `Default` preset matches convert-nemotron3_diar.py
  * dither                0.0 (inference; NVIDIA stores the training 1e-5)
  * tensors               renamed per convert-nemotron3_diar.py's tables;
                          head.activity_head.* dropped (training-only);
                          frontend.window ADDED: symmetric Hann(400) rounded
                          to BF16, which is what the .nemo stores (NVIDIA's
                          GGUF ships only the filterbank).

Usage:
    uv run --no-project --with gguf python -I \
      scripts/repack-nemotron3_diar-nvidia-gguf.py IN.gguf OUT.gguf
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter

ARCH = "nemotron3_diar"

RENAME = {
    "preprocessor.fb": "frontend.mel_filterbank",
    "encoder.pre_encode.proj.weight": "enc.pre_encode.proj.weight",
    "encoder.embed_norm.weight": "enc.embed.norm.weight",
    "encoder.embed_norm.bias": "enc.embed.norm.bias",
    "encoder.final_norm.weight": "enc.final_norm.weight",
    "encoder.final_norm.bias": "enc.final_norm.bias",
    "encoder_proj.weight": "diar.encoder_proj.weight",
    "encoder_proj.bias": "diar.encoder_proj.bias",
    "subpixel_upsample.weight": "diar.upsample.conv.weight",
    "subpixel_upsample.bias": "diar.upsample.conv.bias",
    "head.first_hidden_to_hidden.weight": "diar.fc1.weight",
    "head.first_hidden_to_hidden.bias": "diar.fc1.bias",
    "head.single_hidden_to_spks.weight": "diar.single_spk_head.weight",
    "head.single_hidden_to_spks.bias": "diar.single_spk_head.bias",
    "learnable_sil_emb": "diar.sil_emb",
}
BLOCK_RENAME = {
    "norm1.weight": "norm_1.weight",
    "norm1.bias": "norm_1.bias",
    "attn.w_qkv.weight": "attn.qkv.weight",
    "attn.out_proj.weight": "attn.out.weight",
    "attn.out_proj.bias": "attn.out.bias",
    "norm2.weight": "norm_2.weight",
    "norm2.bias": "norm_2.bias",
    "ffn.net.0.weight": "ff.in.weight",
    "ffn.net.0.bias": "ff.in.bias",
    "ffn.net.3.weight": "ff.out.weight",
    "ffn.net.3.bias": "ff.out.bias",
}
DROPPED_PREFIXES = ("head.activity_head.",)


def kv(r: GGUFReader, key: str):
    f = r.fields.get(key)
    if f is None:
        raise KeyError(f"missing NVIDIA GGUF key {key}")
    return f.contents()


def bf16_round(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000  # round-to-nearest-even
    return u.astype(np.uint32).view(np.float32)


def rename(name: str) -> str | None:
    if name.startswith(DROPPED_PREFIXES):
        return None
    if name in RENAME:
        return RENAME[name]
    if name.startswith("encoder.layers."):
        _, _, idx, rest = name.split(".", 3)
        if rest in BLOCK_RENAME:
            return f"enc.blocks.{idx}.{BLOCK_RENAME[rest]}"
    raise KeyError(f"unmapped NVIDIA tensor {name}")


def repack(src: str, dst: str) -> None:
    r = GGUFReader(src)
    if kv(r, "general.architecture") != "sortformer" or kv(r, "sortformer.version") != "v3":
        raise SystemExit("input is not NVIDIA's Nemotron-3-Diarization GGUF (sortformer v3)")
    if kv(r, "sortformer.encoder.type") != "transformer_rope" or \
       kv(r, "sortformer.encoder.subsampling_type") != "feature_stacking":
        raise SystemExit("unexpected encoder type in NVIDIA GGUF")

    p = "sortformer."
    sr = int(kv(r, p + "preprocessor.sample_rate"))
    hop = int(round(float(kv(r, p + "preprocessor.window_stride")) * sr))
    win = int(round(float(kv(r, p + "preprocessor.window_size")) * sr))
    sub = int(kv(r, p + "encoder.subsampling_factor"))
    out_sub = int(kv(r, p + "output_subsampling_factor"))
    upsample = int(kv(r, p + "upsample_factor"))
    normalize = str(kv(r, p + "preprocessor.normalize"))
    normalize = "none" if normalize in ("NA", "", "none", "None") else normalize

    w = GGUFWriter(dst, ARCH)
    w.add_name("Nemotron 3 Diarization")
    w.add_file_type(int(kv(r, "general.file_type")))
    w.add_string("stt.variant", "Nemotron-3-Diarization")
    w.add_uint32("stt.frontend.sample_rate", sr)
    w.add_uint32("stt.frontend.num_mels", int(kv(r, p + "preprocessor.features")))
    w.add_uint32("stt.frontend.n_fft", int(kv(r, p + "preprocessor.n_fft")))
    w.add_uint32("stt.frontend.hop_length", hop)
    w.add_uint32("stt.frontend.win_length", win)
    w.add_string("stt.frontend.window", "hann_symmetric")
    w.add_string("stt.frontend.normalize", normalize)
    w.add_float32("stt.frontend.pre_emphasis", float(kv(r, p + "preprocessor.preemph")))
    w.add_float32("stt.frontend.dither", 0.0)
    w.add_bool("stt.capability.streaming", True)
    w.add_bool("stt.capability.speaker_diarization", True)
    w.add_bool("stt.capability.lang_detect", False)
    w.add_bool("stt.capability.translate", False)
    w.add_bool("stt.capability.timestamps", False)

    q = f"stt.{ARCH}."
    w.add_uint32(q + "max_speakers", int(kv(r, p + "num_speakers")))
    w.add_uint32(q + "frame_hop", hop * sub)
    w.add_uint32(q + "output_hop", hop * out_sub)
    w.add_uint32(q + "upsample_factor", upsample)
    for k in ("n_layers", "d_model", "n_heads", "d_ff", "feat_in", "subsampling_factor"):
        w.add_uint32(q + "encoder." + k, int(kv(r, p + "encoder." + k)))
    w.add_string(q + "encoder.subsampling", "feature_stacking")
    w.add_float32(q + "encoder.rope_base", float(kv(r, p + "encoder.rope_base")))
    w.add_float32(q + "encoder.rotary_fraction", float(kv(r, p + "encoder.rotary_fraction")))
    w.add_float32(q + "encoder.layer_norm_eps", 1e-5)
    w.add_string(q + "encoder.activation", "gelu")
    w.add_uint32(q + "head.d_model", int(kv(r, p + "transformer.hidden_size")))
    w.add_uint32(q + "aosc.spkcache_sil_frames_per_spk", int(kv(r, p + "scoring.spkcache_sil_frames_per_spk")))
    for k in ("pred_score_threshold", "scores_boost_latest", "sil_threshold",
              "strong_boost_rate", "weak_boost_rate", "min_pos_scores_rate"):
        w.add_float32(q + "aosc." + k, float(kv(r, p + "scoring." + k)))
    w.add_uint32(q + "aosc.max_index", 99999)
    w.add_uint32(q + "stream.spkcache_len", 264)
    w.add_uint32(q + "stream.fifo_len", 40)
    w.add_uint32(q + "stream.chunk_len", 340)
    w.add_uint32(q + "stream.chunk_right_context", 40)
    w.add_uint32(q + "stream.spkcache_update_period", 300)

    n = np.arange(win, dtype=np.float64)
    window = bf16_round((0.5 - 0.5 * np.cos(2.0 * np.pi * n / (win - 1))).astype(np.float32))
    w.add_tensor("frontend.window", window, raw_dtype=GGMLQuantizationType.F32)

    kept = dropped = 0
    for t in r.tensors:
        name = rename(t.name)
        if name is None:
            dropped += 1
            continue
        w.add_tensor(name, t.data, raw_dtype=t.tensor_type)
        kept += 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {dst}: {kept} tensors copied + frontend.window, {dropped} dropped")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="NVIDIA Nemotron-3-Diarization.*.gguf")
    ap.add_argument("dst", help="output transcribe.cpp nemotron3_diar GGUF")
    a = ap.parse_args()
    repack(a.src, a.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
