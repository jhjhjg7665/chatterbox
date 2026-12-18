from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Generator, Union
from enum import Enum
import functools
import hashlib
import inspect
import logging

import librosa
import torch
import torch.nn.functional as F
import perth
import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

# Boids-Inspired Voice Cloning Rules
from .timbre_anchor import lock_timbre
from .momentum_scheduler import get_momentum_chunks, inject_breath_between_chunks
from .translation_shadow import apply_translation_shadow
from .pitch_contour_lock import match_pitch_contour
from .micro_jitter import add_micro_jitter

from .models.t3 import T3
from .models.s3tokenizer import S3_SR, drop_invalid_tokens
from .models.s3gen import S3GEN_SR, S3Gen
from .models.tokenizers import EnTokenizer
from .models.voice_encoder import VoiceEncoder
from .models.t3.modules.cond_enc import T3Cond
from .indic_prosody import (
    IndicProsodyEngine, IndicProsodicFeatures, Varna, SvaraPitch, Kala, Sthana,
    Anunasika, AyogavahaType, ClarityGuardrail, DEFAULT_ENGINE
)


REPO_ID = "ResembleAI/chatterbox"


# =============================================================================
# NATYASHASTRA EMOTION SYSTEM
# =============================================================================

class Rasa(Enum):
    """
    Nine Rasas (emotions) from Natyashastra (NS.6.15):
    "śṛṅgārahāsyakāruṇaraudravīrabhayānakībhatsādbhutāni navarasāḥ"
    """
    SHRINGARA = "shringara"      # शृङ्गार — Love, beauty, erotic
    HASYA = "hasya"              # हास्य — Mirth, laughter, comedy
    KARUNA = "karuna"            # करुण — Compassion, pathos, sorrow
    RAUDRA = "raudra"            # रौद्र — Anger, fury, wrath
    VEERA = "veera"              # वीर — Heroism, courage, energy
    BHAYANAKA = "bhayanaka"      # भयानक — Terror, fear, anxiety
    BEEBHATSA = "beebhatsa"      # बीभत्स — Disgust, aversion
    ADBHUTA = "adbhuta"          # अद्भुत — Wonder, amazement, curiosity
    SHANTA = "shanta"            # शान्त — Peace, tranquility, serenity


class KakuType(Enum):
    """
    Kaku (टोन से अर्थ बदलना) — Tone modifications that change meaning (NS.19):
    - Ucchairudatta: High pitch udatta
    - Nicairudatta: Low pitch udatta
    - Svarita: Svarita tone
    - etc.
    """
    UCCHAIR_UDATTA = "ucchair_udatta"    # High udatta
    NICAIR_UDATTA = "nicair_udatta"      # Low udatta
    SVARITA = "svarita"                   # Svarita
    PRAKARA = "prakara"                   # Natural/neutral
    MANDRA = "mandra"                     # Deep/bass
    ATI_MANDRA = "ati_mandra"             # Very deep
    TARA = "tara"                         # High/treble
    ATI_TARA = "ati_tara"                 # Very high


# Rasa → Prosodic feature mapping (based on Natyashastra + Sangita Ratnakara)
RASA_PROSODY_MAP: Dict[Rasa, Dict[str, float]] = {
    Rasa.SHRINGARA: {
        "pitch_mean_shift": +2.0,      # Slightly raised
        "pitch_range": 1.2,             # Wide expressive range
        "rate_factor": 0.95,            # Slightly slower
        "breathiness": 0.3,             # Breathy quality
        "nasal_resonance": 0.4,
        "gamak_prob": 0.4,              # Gentle gamak
        "gamak_freq": 5.5,
        "gamak_depth": 30.0,
        "kaku": KakuType.PRAKARA.value,
    },
    Rasa.HASYA: {
        "pitch_mean_shift": +3.0,      # Higher pitch
        "pitch_range": 1.5,             # Very wide (laughter contour)
        "rate_factor": 1.15,            # Faster
        "breathiness": 0.1,
        "nasal_resonance": 0.2,
        "gamak_prob": 0.2,
        "gamak_freq": 7.0,
        "gamak_depth": 20.0,
        "kaku": KakuType.TARA.value,
    },
    Rasa.KARUNA: {
        "pitch_mean_shift": -3.0,      # Lowered pitch
        "pitch_range": 0.7,             # Narrow (sorrow)
        "rate_factor": 0.8,             # Slower
        "breathiness": 0.5,             # Breathiness (crying)
        "nasal_resonance": 0.6,         # Nasal (tears)
        "gamak_prob": 0.9,              # Strong gamak (संगीत रत्नाकर: करुणे गमकः)
        "gamak_freq": 5.0,              # 5-7Hz per Sangita Ratnakara
        "gamak_depth": 60.0,            # Deep oscillation
        "kaku": KakuType.MANDRA.value,
    },
    Rasa.RAUDRA: {
        "pitch_mean_shift": +4.0,      # High intensity
        "pitch_range": 1.8,             # Very wide (shouting)
        "rate_factor": 1.25,            # Fast
        "breathiness": 0.0,
        "nasal_resonance": 0.1,
        "gamak_prob": 0.3,
        "gamak_freq": 6.5,
        "gamak_depth": 40.0,
        "kaku": KakuType.UCCHAIR_UDATTA.value,
    },
    Rasa.VEERA: {
        "pitch_mean_shift": +1.0,
        "pitch_range": 1.3,
        "rate_factor": 1.05,
        "breathiness": 0.0,
        "nasal_resonance": 0.2,
        "gamak_prob": 0.1,
        "gamak_freq": 6.0,
        "gamak_depth": 25.0,
        "kaku": KakuType.UCCHAIR_UDATTA.value,
    },
    Rasa.BHAYANAKA: {
        "pitch_mean_shift": -2.0,
        "pitch_range": 1.4,             # Trembling range
        "rate_factor": 0.85,            # Hesitant
        "breathiness": 0.4,
        "nasal_resonance": 0.3,
        "gamak_prob": 0.8,              # Strong gamak (fear tremolo)
        "gamak_freq": 7.0,              # Fast tremolo
        "gamak_depth": 50.0,
        "kaku": KakuType.NICAIR_UDATTA.value,
    },
    Rasa.BEEBHATSA: {
        "pitch_mean_shift": -1.0,
        "pitch_range": 0.8,
        "rate_factor": 0.9,
        "breathiness": 0.2,
        "nasal_resonance": 0.5,         # Nasal disgust quality
        "gamak_prob": 0.2,
        "gamak_freq": 5.0,
        "gamak_depth": 20.0,
        "kaku": KakuType.MANDRA.value,
    },
    Rasa.ADBHUTA: {
        "pitch_mean_shift": +2.5,
        "pitch_range": 1.6,             # Wonder/wide
        "rate_factor": 0.95,
        "breathiness": 0.3,
        "nasal_resonance": 0.3,
        "gamak_prob": 0.5,              # Gamak for wonder
        "gamak_freq": 6.0,
        "gamak_depth": 35.0,
        "kaku": KakuType.TARA.value,
    },
    Rasa.SHANTA: {
        "pitch_mean_shift": 0.0,
        "pitch_range": 0.5,             # Very narrow (peaceful)
        "rate_factor": 0.9,
        "breathiness": 0.1,
        "nasal_resonance": 0.2,
        "gamak_prob": 0.0,              # No gamak in shanta
        "gamak_freq": 0.0,
        "gamak_depth": 0.0,
        "kaku": KakuType.PRAKARA.value,
    },
}


@dataclass
class EmotionControl:
    """
    Unified emotion control for TTS.
    Combines Natyashastra Rasa + Kaku + Exaggeration.
    """
    rasa: Rasa = Rasa.SHRINGARA
    kaku: KakuType = KakuType.PRAKARA
    kaku_intensity: float = 1.0        # 0.0 to 1.0
    exaggeration: float = 0.5          # Legacy parameter (0.0 to 1.0)
    custom_pitch_shift: float = 0.0    # Additional semitone shift
    custom_rate_factor: float = 1.0    # Additional rate multiplier

    def get_prosody_params(self) -> Dict[str, float]:
        """Get merged prosody parameters from rasa + kaku + custom."""
        base = RASA_PROSODY_MAP[self.rasa].copy()

        # Apply kaku intensity modulation
        kaku_factor = self.kaku_intensity
        base["pitch_mean_shift"] += (base.get("pitch_mean_shift", 0) * (kaku_factor - 1.0))
        base["pitch_range"] = 1.0 + (base["pitch_range"] - 1.0) * kaku_factor
        base["gamak_depth"] *= kaku_factor
        base["gamak_prob"] *= kaku_factor

        # Legacy exaggeration blends with rasa
        if self.exaggeration != 0.5:
            exag_factor = self.exaggeration / 0.5
            base["pitch_range"] = 1.0 + (base["pitch_range"] - 1.0) * exag_factor
            base["gamak_depth"] *= exag_factor

        # Custom overrides
        base["pitch_mean_shift"] += self.custom_pitch_shift
        base["rate_factor"] *= self.custom_rate_factor

        return base


# =============================================================================
# SPEAKER EMBEDDING CACHE (Low-Compute Optimization)
# =============================================================================

class SpeakerEmbeddingCache:
    """
    LRU cache for speaker embeddings and reference conditionals.
    Eliminates re-encoding of same reference audio.
    """
    def __init__(self, max_size: int = 32, device: str = "cpu"):
        self.max_size = max_size
        self.device = device
        self._cache: Dict[str, Tuple[torch.Tensor, dict]] = {}
        self._access_order: List[str] = []

    def _get_key(self, wav_fpath: str, exaggeration: float, dec_cond_len: int) -> str:
        """Generate cache key from file path + params + file hash."""
        # Use file hash for content-addressable caching
        with open(wav_fpath, "rb") as f:
            file_hash = hashlib.blake2b(f.read(), digest_size=16).hexdigest()
        return f"{file_hash}_{exaggeration:.2f}_{dec_cond_len}"

    def get(self, wav_fpath: str, exaggeration: float, dec_cond_len: int) -> Optional[Tuple[torch.Tensor, dict]]:
        key = self._get_key(wav_fpath, exaggeration, dec_cond_len)
        if key in self._cache:
            # Move to front (LRU)
            self._access_order.remove(key)
            self._access_order.insert(0, key)
            return self._cache[key]
        return None

    def put(self, wav_fpath: str, exaggeration: float, dec_cond_len: int,
            ve_embed: torch.Tensor, s3gen_ref_dict: dict):
        key = self._get_key(wav_fpath, exaggeration, dec_cond_len)
        if key in self._cache:
            self._access_order.remove(key)
        elif len(self._cache) >= self.max_size:
            # Evict LRU
            lru_key = self._access_order.pop()
            del self._cache[lru_key]

        self._cache[key] = (ve_embed.to(self.device), s3gen_ref_dict)
        self._access_order.insert(0, key)

    def clear(self):
        self._cache.clear()
        self._access_order.clear()


# Global speaker cache instance
_SPEAKER_CACHE: Optional[SpeakerEmbeddingCache] = None


def get_speaker_cache(device: str = "cpu", max_size: int = 32) -> SpeakerEmbeddingCache:
    """Get or create global speaker embedding cache."""
    global _SPEAKER_CACHE
    if _SPEAKER_CACHE is None or _SPEAKER_CACHE.device != device:
        _SPEAKER_CACHE = SpeakerEmbeddingCache(max_size=max_size, device=device)
    return _SPEAKER_CACHE


# =============================================================================
# FP16 / QUANTIZATION SUPPORT
# =============================================================================

def apply_fp16_optimization(model: torch.nn.Module, device: str) -> torch.nn.Module:
    """Apply FP16 (half precision) optimization for CUDA devices."""
    if device.startswith("cuda"):
        model = model.half()
        # Enable TF32 for Ampere+ GPUs
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return model


def apply_int8_quantization(model: torch.nn.Module) -> torch.nn.Module:
    """Apply dynamic INT8 quantization for CPU inference."""
    # Only quantize linear layers (not embeddings, layernorm)
    quantized = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    return quantized


def optimize_for_inference(
    t3: T3,
    s3gen: S3Gen,
    device: str,
    use_fp16: bool = True,
    use_int8: bool = False,
    compile_mode: Optional[str] = None,
) -> Tuple[T3, S3Gen]:
    """Apply all inference optimizations."""
    # FP16
    if use_fp16 and device.startswith("cuda"):
        t3 = apply_fp16_optimization(t3, device)
        s3gen = apply_fp16_optimization(s3gen, device)

    # INT8 (CPU only, mutually exclusive with FP16)
    if use_int8 and not device.startswith("cuda"):
        t3 = apply_int8_quantization(t3)
        s3gen = apply_int8_quantization(s3gen)

    # torch.compile (PyTorch 2.0+)
    if compile_mode and hasattr(torch, "compile"):
        t3 = torch.compile(t3, mode=compile_mode)
        s3gen = torch.compile(s3gen, mode=compile_mode)

    return t3, s3gen


# =============================================================================
# STREAMING SUPPORT (<50ms Latency)
# =============================================================================

@dataclass
class StreamingConfig:
    """Configuration for chunked streaming generation."""
    chunk_size_tokens: int = 50          # Speech tokens per chunk (~2 seconds at 25Hz)
    overlap_tokens: int = 5              # Overlap for smooth transitions
    max_latency_ms: int = 50             # Target first-chunk latency
    enable_speculative: bool = True      # Speculative decoding
    draft_model: Optional[T3] = None     # Smaller draft model for speculation


class StreamingGenerator:
    """
    Streaming generator for real-time TTS.
    Yields audio chunks as they're generated.
    """
    def __init__(
        self,
        tts: "ChatterboxTTS",
        config: StreamingConfig,
    ):
        self.tts = tts
        self.config = config
        self._kv_cache: Optional[Tuple] = None
        self._generated_tokens: List[int] = []
        self._first_chunk = True

    def stream_generate(
        self,
        text: str,
        emotion: Optional[EmotionControl] = None,
        language_id: Optional[str] = None,
        **generate_kwargs,
    ) -> Generator[torch.Tensor, None, None]:
        """
        Generate audio in streaming chunks.
        Yields: torch.Tensor of shape (1, chunk_samples) at S3GEN_SR
        """
        # Prepare conditionals (with caching)
        if self.tts.conds is None:
            raise ValueError("Conditionals not prepared. Call prepare_conditionals first.")

        # Tokenize text (supports multilingual tokenizers with language_id)
        text = self.tts.punc_norm(text)
        tokenizer = self.tts.tokenizer
        if hasattr(tokenizer, 'text_to_tokens'):
            import inspect
            sig = inspect.signature(tokenizer.text_to_tokens)
            if 'language_id' in sig.parameters:
                text_tokens = tokenizer.text_to_tokens(text, language_id=language_id).to(self.tts.device)
            else:
                text_tokens = tokenizer.text_to_tokens(text).to(self.tts.device)
        else:
            text_tokens = tokenizer.text_to_tokens(text).to(self.tts.device)

        # Apply emotion prosody
        if emotion:
            prosody = emotion.get_prosody_params()
            # Modify generation params based on emotion
            generate_kwargs = {**generate_kwargs, **prosody}

        # CFG duplication
        cfg_weight = generate_kwargs.get("cfg_weight", 0.5)
        if cfg_weight > 0.0:
            text_tokens = torch.cat([text_tokens, text_tokens], dim=0)

        # Add SOT/EOT
        sot = self.tts.t3.hp.start_text_token
        eot = self.tts.t3.hp.stop_text_token
        text_tokens = F.pad(text_tokens, (1, 0), value=sot)
        text_tokens = F.pad(text_tokens, (0, 1), value=eot)

        # Stream tokens from T3
        token_stream = self._stream_t3_tokens(text_tokens, generate_kwargs)

        # Accumulate tokens and generate audio chunks
        token_buffer = []
        for token in token_stream:
            token_buffer.append(token)
            self._generated_tokens.append(token)

            # Yield chunk when buffer full
            if len(token_buffer) >= self.config.chunk_size_tokens:
                chunk_audio = self._tokens_to_audio(token_buffer)
                yield chunk_audio
                # Keep overlap tokens for next chunk
                token_buffer = token_buffer[-self.config.overlap_tokens:]

        # Final chunk
        if token_buffer:
            chunk_audio = self._tokens_to_audio(token_buffer)
            yield chunk_audio

    def _stream_t3_tokens(
        self,
        text_tokens: torch.Tensor,
        generate_kwargs: dict,
    ) -> Generator[int, None, None]:
        """Stream tokens from T3 using kv-cache."""
        t3 = self.tts.t3
        t3_cond = self.tts.conds.t3

        # Prepare input embeds
        embeds, len_cond = t3.prepare_input_embeds(
            t3_cond=t3_cond,
            text_tokens=text_tokens,
            speech_tokens=torch.tensor([[t3.hp.start_speech_token]], device=self.tts.device),
            cfg_weight=generate_kwargs.get("cfg_weight", 0.5),
        )

        # Initialize kv-cache
        if self._first_chunk:
            output = t3.patched_model(
                inputs_embeds=embeds,
                past_key_values=None,
                use_cache=True,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            self._kv_cache = output.past_key_values
            self._first_chunk = False

        # Generation loop
        max_new = generate_kwargs.get("max_new_tokens", 1000)
        temperature = generate_kwargs.get("temperature", 0.8)
        top_p = generate_kwargs.get("top_p", 0.95)
        repetition_penalty = generate_kwargs.get("repetition_penalty", 1.2)
        min_p = generate_kwargs.get("min_p", 0.05)
        cfg_weight = generate_kwargs.get("cfg_weight", 0.5)

        from transformers.generation.logits_process import (
            LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
            TemperatureLogitsWarper, TopPLogitsWarper, MinPLogitsWarper
        )

        logits_processors = LogitsProcessorList()
        if temperature != 1.0:
            logits_processors.append(TemperatureLogitsWarper(temperature))
        if top_p < 1.0:
            logits_processors.append(TopPLogitsWarper(top_p))
        if min_p > 0.0:
            logits_processors.append(MinPLogitsWarper(min_p))
        if repetition_penalty != 1.0:
            logits_processors.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

        generated_ids = torch.tensor([[t3.hp.start_speech_token]], device=self.tts.device)
        if cfg_weight > 0:
            generated_ids = torch.cat([generated_ids, generated_ids], dim=0)

        for step in range(max_new):
            # Forward with kv-cache
            output = t3.patched_model(
                inputs_embeds=t3.speech_emb(generated_ids[:, -1:]) +
                          t3.speech_pos_emb.get_fixed_embedding(step),
                past_key_values=self._kv_cache,
                use_cache=True,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            self._kv_cache = output.past_key_values

            # Get logits and apply CFG
            logits = output.logits[:, -1, :]
            if cfg_weight > 0:
                cond_logits = logits[0:1]
                uncond_logits = logits[1:2]
                logits = cond_logits + cfg_weight * (cond_logits - uncond_logits)

            # Apply processors
            logits = logits_processors(generated_ids[:1], logits)

            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Check EOS
            if next_token.item() == t3.hp.stop_speech_token:
                break

            # Yield token
            yield next_token.item()

            # Update generated_ids for next iteration
            generated_ids = torch.cat([generated_ids, next_token.repeat(generated_ids.size(0), 1)], dim=1)

    def _tokens_to_audio(self, tokens: List[int]) -> torch.Tensor:
        """Convert token chunk to audio via S3Gen."""
        speech_tokens = torch.tensor([tokens], device=self.tts.device, dtype=torch.long)

        with torch.inference_mode():
            wav, _ = self.tts.s3gen.inference(
                speech_tokens=speech_tokens,
                ref_dict=self.tts.conds.gen,
            )
            wav = wav.squeeze(0).detach().cpu().numpy()

        # Apply watermark
        wav = self.tts.watermarker.apply_watermark(wav, sample_rate=self.tts.sr)
        return torch.from_numpy(wav).unsqueeze(0)


# =============================================================================
# UPDATED CONDITIONALS CLASS
# =============================================================================

@dataclass
class Conditionals:
    """
    Conditionals for T3 and S3Gen with extended emotion/prosody support.
    """
    t3: T3Cond
    gen: dict
    # Extended fields
    emotion: Optional[EmotionControl] = None
    prosodic_features: Optional[IndicProsodicFeatures] = None
    varna_sequence: Optional[List[Varna]] = None

    def to(self, device):
        self.t3 = self.t3.to(device=device)
        for k, v in self.gen.items():
            if torch.is_tensor(v):
                self.gen[k] = v.to(device=device)
        return self

    def save(self, fpath: Path):
        arg_dict = dict(
            t3=self.t3.__dict__,
            gen=self.gen,
            emotion=self.emotion,
        )
        torch.save(arg_dict, fpath)

    @classmethod
    def load(cls, fpath, map_location="cpu"):
        if isinstance(map_location, str):
            map_location = torch.device(map_location)
        kwargs = torch.load(fpath, map_location=map_location, weights_only=True)
        return cls(
            T3Cond(**kwargs['t3']),
            kwargs['gen'],
            emotion=kwargs.get('emotion'),
        )


# =============================================================================
# UPDATED CHATTERBOXTTS CLASS
# =============================================================================

class ChatterboxTTS:
    ENC_COND_LEN = 6 * S3_SR
    DEC_COND_LEN = 10 * S3GEN_SR

    def __init__(
        self,
        t3: T3,
        s3gen: S3Gen,
        ve: VoiceEncoder,
        tokenizer: EnTokenizer,
        device: str,
        conds: Conditionals = None,
        use_fp16: bool = False,
        use_int8: bool = False,
        compile_mode: Optional[str] = None,
        speaker_cache_size: int = 32,
    ):
        self.sr = S3GEN_SR
        self.t3 = t3
        self.s3gen = s3gen
        self.ve = ve
        self.tokenizer = tokenizer
        self.device = device
        self.conds = conds
        self.watermarker = perth.PerthImplicitWatermarker()

        # Optimization flags
        self.use_fp16 = use_fp16
        self.use_int8 = use_int8
        self.compile_mode = compile_mode

        # Speaker embedding cache
        self.speaker_cache = SpeakerEmbeddingCache(max_size=speaker_cache_size, device=device)

        # Prosody engine
        self.prosody_engine = IndicProsodyEngine()

        # Streaming state
        self._streaming_generator: Optional[StreamingGenerator] = None

        # Apply optimizations
        if use_fp16 or use_int8 or compile_mode:
            self.t3, self.s3gen = optimize_for_inference(
                self.t3, self.s3gen, device, use_fp16, use_int8, compile_mode
            )

    @classmethod
    def from_local(
        cls,
        ckpt_dir,
        device,
        use_fp16: bool = False,
        use_int8: bool = False,
        compile_mode: Optional[str] = None,
        speaker_cache_size: int = 32,
    ) -> 'ChatterboxTTS':
        ckpt_dir = Path(ckpt_dir)

        if device in ["cpu", "mps"]:
            map_location = torch.device('cpu')
        else:
            map_location = None

        ve = VoiceEncoder()
        ve.load_state_dict(load_file(ckpt_dir / "ve.safetensors"))
        ve.to(device).eval()

        t3 = T3()
        t3_state = load_file(ckpt_dir / "t3_cfg.safetensors")
        if "model" in t3_state.keys():
            t3_state = t3_state["model"][0]
        t3.load_state_dict(t3_state)
        t3.to(device).eval()

        s3gen = S3Gen()
        s3gen.load_state_dict(
            load_file(ckpt_dir / "s3gen.safetensors"), strict=False
        )
        s3gen.to(device).eval()

        tokenizer = EnTokenizer(str(ckpt_dir / "tokenizer.json"))

        conds = None
        if (builtin_voice := ckpt_dir / "conds.pt").exists():
            conds = Conditionals.load(builtin_voice, map_location=map_location).to(device)

        return cls(
            t3, s3gen, ve, tokenizer, device, conds=conds,
            use_fp16=use_fp16, use_int8=use_int8, compile_mode=compile_mode,
            speaker_cache_size=speaker_cache_size,
        )

    @classmethod
    def from_pretrained(
        cls,
        device,
        use_fp16: bool = False,
        use_int8: bool = False,
        compile_mode: Optional[str] = None,
        speaker_cache_size: int = 32,
    ) -> 'ChatterboxTTS':
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"

        for fpath in ["ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json", "conds.pt"]:
            local_path = hf_hub_download(repo_id=REPO_ID, filename=fpath)

        return cls.from_local(
            Path(local_path).parent, device,
            use_fp16=use_fp16, use_int8=use_int8, compile_mode=compile_mode,
            speaker_cache_size=speaker_cache_size,
        )

    def punc_norm(self, text: str) -> str:
        """Quick cleanup for punctuation (kept from original)."""
        if len(text) == 0:
            return "You need to add some text for me to talk."
        if text[0].islower():
            text = text[0].upper() + text[1:]
        text = " ".join(text.split())
        punc_to_replace = [
            ("...", ", "), ("…", ", "), (":", ","), (" - ", ", "),
            (";", ","), ("—", "-"), ("–", "-"), (" ,", ","),
            ("“", "\""), ("”", "\""), ("‘", "'"), ("’", "'"),
        ]
        for old, new in punc_to_replace:
            text = text.replace(old, new)
        text = text.rstrip(" ")
        sentence_enders = {".", "!", "?", "-", ","}
        if not any(text.endswith(p) for p in sentence_enders):
            text += "."
        return text

    def prepare_conditionals(
        self,
        wav_fpath: str,
        exaggeration: float = 0.5,
        emotion: Optional[EmotionControl] = None,
        use_cache: bool = True,
    ):
        """
        Prepare speaker conditionals from reference audio with caching.
        """
        # Check cache first
        if use_cache:
            cached = self.speaker_cache.get(wav_fpath, exaggeration, self.DEC_COND_LEN)
            if cached:
                ve_embed, s3gen_ref_dict = cached
                # Rebuild T3Cond with cached ve_embed
                if plen := self.t3.hp.speech_cond_prompt_len:
                    s3gen_ref_wav, _sr = librosa.load(wav_fpath, sr=S3GEN_SR)
                    ref_16k_wav = librosa.resample(s3gen_ref_wav, orig_sr=S3GEN_SR, target_sr=S3_SR)
                    s3_tokzr = self.s3gen.tokenizer
                    t3_cond_prompt_tokens, _ = s3_tokzr.forward([ref_16k_wav[:self.ENC_COND_LEN]], max_len=plen)
                    t3_cond_prompt_tokens = torch.atleast_2d(t3_cond_prompt_tokens).to(self.device)
                else:
                    t3_cond_prompt_tokens = None

                t3_cond = T3Cond(
                    speaker_emb=ve_embed,
                    cond_prompt_speech_tokens=t3_cond_prompt_tokens,
                    emotion_adv=exaggeration * torch.ones(1, 1, 1),
                ).to(device=self.device)

                self.conds = Conditionals(t3_cond, s3gen_ref_dict, emotion=emotion)
                return

        # Load and process reference audio
        s3gen_ref_wav, _sr = librosa.load(wav_fpath, sr=S3GEN_SR)
        ref_16k_wav = librosa.resample(s3gen_ref_wav, orig_sr=S3GEN_SR, target_sr=S3_SR)

        s3gen_ref_wav = s3gen_ref_wav[:self.DEC_COND_LEN]
        s3gen_ref_dict = self.s3gen.embed_ref(s3gen_ref_wav, S3GEN_SR, device=self.device)

        # Speech cond prompt tokens
        if plen := self.t3.hp.speech_cond_prompt_len:
            s3_tokzr = self.s3gen.tokenizer
            t3_cond_prompt_tokens, _ = s3_tokzr.forward([ref_16k_wav[:self.ENC_COND_LEN]], max_len=plen)
            t3_cond_prompt_tokens = torch.atleast_2d(t3_cond_prompt_tokens).to(self.device)
        else:
            t3_cond_prompt_tokens = None

        # Voice-encoder speaker embedding
        ve_embed = torch.from_numpy(self.ve.embeds_from_wavs([ref_16k_wav], sample_rate=S3_SR))
        ve_embed = ve_embed.mean(axis=0, keepdim=True).to(self.device)

        # Store in cache
        if use_cache:
            self.speaker_cache.put(wav_fpath, exaggeration, self.DEC_COND_LEN, ve_embed, s3gen_ref_dict)

        t3_cond = T3Cond(
            speaker_emb=ve_embed,
            cond_prompt_speech_tokens=t3_cond_prompt_tokens,
            emotion_adv=exaggeration * torch.ones(1, 1, 1),
        ).to(device=self.device)

        # Extract prosodic features if emotion specified
        prosodic_features = None
        varna_sequence = None
        if emotion:
            # Parse text to varnas for prosody (will be done in generate)
            pass

        self.conds = Conditionals(
            t3_cond, s3gen_ref_dict,
            emotion=emotion,
            prosodic_features=prosodic_features,
            varna_sequence=varna_sequence,
        )

    def generate(
        self,
        text: str,
        repetition_penalty: float = 1.2,
        min_p: float = 0.05,
        top_p: float = 1.0,
        audio_prompt_path: Optional[str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        emotion: Optional[EmotionControl] = None,
        language: str = "en",
        return_prosody: bool = False,
        enable_boids_rules: bool = True,
        is_translation: bool = False,
        lpc_order: int = 12,
        momentum_decay: float = 0.85,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, IndicProsodicFeatures]]:
        """
        Generate speech from text with full emotion/prosody control.

        Args:
            text: Input text
            repetition_penalty: Repetition penalty for sampling
            min_p: Min-p sampling threshold
            top_p: Top-p sampling threshold
            audio_prompt_path: Optional reference audio path
            exaggeration: Legacy emotion intensity (0-1)
            cfg_weight: Classifier-free guidance weight
            temperature: Sampling temperature
            emotion: Natyashastra EmotionControl (rasa, kaku, etc.)
            language: Language code (for multilingual)
            return_prosody: Whether to return prosodic features
            enable_boids_rules: Enable Boids-Inspired Voice Cloning Rules (Timbre Anchor, Emotional Momentum, Translation Shadow)
            is_translation: If True, activates Translation Shadow (Rule 3) + Pitch Contour Lock for cross-language dubbing
            lpc_order: LPC order for Timbre Anchor spectral envelope (default 12)
            momentum_decay: Emotion decay factor per chunk for Emotional Momentum (default 0.85)

        Returns:
            Audio tensor (1, samples) or (audio, prosodic_features)

        Realism Enhancers (active when enable_boids_rules=True):
            - Breath Injector: Natural inhalation sounds between chunks
            - Micro-Jitter: Subtle shimmer/jitter for human vocal imperfections
            - Pitch Contour Lock: F0 warping to match reference (auto-enabled for is_translation)
        """
        # Fallback to original behavior if rules are disabled or no prompt
        if not enable_boids_rules or not audio_prompt_path:
            return self._original_generate_fallback(
                text=text,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
                audio_prompt_path=audio_prompt_path,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature,
                emotion=emotion,
                language=language,
                return_prosody=return_prosody,
                lpc_order=lpc_order,
                momentum_decay=momentum_decay,
            )

        # Load reference for Rules 1 & 3
        ref_wav, _ = librosa.load(audio_prompt_path, sr=self.sr)
        
        # RULE 2: Emotional Momentum (Chunked Generation)
        chunks = get_momentum_chunks(text, base_exaggeration=exaggeration, momentum_decay=momentum_decay)
        full_audio = []
        
        for chunk_text, chunk_exag, chunk_cfg in chunks:
            # Call the internal generation logic for each chunk
            chunk_wav = self._generate_single_chunk_internal(
                text=chunk_text,
                audio_prompt_path=audio_prompt_path,
                exaggeration=chunk_exag,
                cfg_weight=chunk_cfg,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
                emotion=emotion,
                language=language,
            )
            full_audio.append(chunk_wav.squeeze(0).cpu().numpy())
        
        # REALISM ENHANCER: Inject natural breaths between chunks
        generated_wav = inject_breath_between_chunks(full_audio, sr=self.sr)
        
        # RULE 1: Timbre Anchor (Lock Formants)
        generated_wav = lock_timbre(generated_wav, ref_wav, sr=self.sr, lpc_order=lpc_order)
        
        # REALISM ENHANCER: Micro-Jitter (Imperfection Injector)
        # Adds subtle shimmer/jitter for natural human vocal cord imperfection
        try:
            generated_wav = add_micro_jitter(generated_wav, sr=self.sr)
        except Exception as e:
            logger.warning(f"Micro-jitter failed, skipping: {e}")
        
        # REALISM ENHANCER: S2S Pitch Contour Lock (F0 Warping)
        # Match generated pitch contour to reference for S2S/translation
        if is_translation:
            try:
                generated_wav = match_pitch_contour(generated_wav, ref_wav, sr=self.sr)
            except Exception as e:
                logger.warning(f"Pitch contour lock failed, skipping: {e}")
        
        # RULE 3: Translation Shadow (Match Duration)
        if is_translation:
            generated_wav = apply_translation_shadow(generated_wav, ref_wav, sr=self.sr)
            
        # Apply existing watermarker
        watermarked_wav = self.watermarker.apply_watermark(generated_wav, sample_rate=self.sr)
        return torch.from_numpy(watermarked_wav).unsqueeze(0)

    def _generate_single_chunk_internal(
        self,
        text: str,
        audio_prompt_path: str,
        exaggeration: float,
        cfg_weight: float,
        temperature: float = 0.8,
        repetition_penalty: float = 1.2,
        min_p: float = 0.05,
        top_p: float = 1.0,
        emotion: Optional[EmotionControl] = None,
        language: str = "en",
    ) -> torch.Tensor:
        """
        Internal single-chunk generation logic (core T3 + S3Gen inference).
        Uses passed exaggeration and cfg_weight dynamically.
        """
        # Prepare conditionals for this chunk (uses cache if available)
        self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration, emotion=emotion, use_cache=True)

        # Update exaggeration in T3Cond
        if exaggeration != self.conds.t3.emotion_adv[0, 0, 0]:
            _cond: T3Cond = self.conds.t3
            self.conds.t3 = T3Cond(
                speaker_emb=_cond.speaker_emb,
                cond_prompt_speech_tokens=_cond.cond_prompt_speech_tokens,
                emotion_adv=exaggeration * torch.ones(1, 1, 1),
            ).to(device=self.device)

        # Norm and tokenize text
        text = self.punc_norm(text)
        text_tokens = self.tokenizer.text_to_tokens(text).to(self.device)

        # Extract prosodic features for Indic languages
        if language in {"hi", "sa", "mr", "ne", "bn", "gu", "ta", "te", "kn", "ml"}:
            varnas = self.prosody_engine.process_text(text, script="iast")
            prosodic_features = self.prosody_engine.extract_prosodic_features(varnas)
            self.conds.prosodic_features = prosodic_features
            self.conds.varna_sequence = varnas

        if cfg_weight > 0.0:
            text_tokens = torch.cat([text_tokens, text_tokens], dim=0)

        sot = self.t3.hp.start_text_token
        eot = self.t3.hp.stop_text_token
        text_tokens = F.pad(text_tokens, (1, 0), value=sot)
        text_tokens = F.pad(text_tokens, (0, 1), value=eot)

        with torch.inference_mode():
            speech_tokens = self.t3.inference(
                t3_cond=self.conds.t3,
                text_tokens=text_tokens,
                max_new_tokens=1000,
                temperature=temperature,
                cfg_weight=cfg_weight,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
            )
            speech_tokens = speech_tokens[0]
            speech_tokens = drop_invalid_tokens(speech_tokens)
            speech_tokens = speech_tokens[speech_tokens < 6561]
            speech_tokens = speech_tokens.to(self.device)

            wav, _ = self.s3gen.inference(
                speech_tokens=speech_tokens,
                ref_dict=self.conds.gen,
            )
            wav = wav.squeeze(0).detach().cpu().numpy()

        return torch.from_numpy(wav).unsqueeze(0)

    def _original_generate_fallback(
        self,
        text: str,
        repetition_penalty: float = 1.2,
        min_p: float = 0.05,
        top_p: float = 1.0,
        audio_prompt_path: Optional[str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        emotion: Optional[EmotionControl] = None,
        language: str = "en",
        return_prosody: bool = False,
        lpc_order: int = 12,
        momentum_decay: float = 0.85,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, IndicProsodicFeatures]]:
        """
        Preserves the exact original generate logic as a fallback when Boids rules are disabled.
        """
        if audio_prompt_path:
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration, emotion=emotion)
        else:
            assert self.conds is not None, "Please `prepare_conditionals` first or specify `audio_prompt_path`"
            # Update emotion if provided
            if emotion and self.conds.emotion != emotion:
                self.conds.emotion = emotion

        # Update exaggeration/emotion in T3Cond
        if self.conds.emotion:
            prosody_params = self.conds.emotion.get_prosody_params()
            # Use exaggeration from emotion if not explicitly set
            effective_exag = prosody_params.get("exaggeration", exaggeration)
        else:
            effective_exag = exaggeration

        if effective_exag != self.conds.t3.emotion_adv[0, 0, 0]:
            _cond: T3Cond = self.conds.t3
            self.conds.t3 = T3Cond(
                speaker_emb=_cond.speaker_emb,
                cond_prompt_speech_tokens=_cond.cond_prompt_speech_tokens,
                emotion_adv=effective_exag * torch.ones(1, 1, 1),
            ).to(device=self.device)

        # Norm and tokenize text
        text = self.punc_norm(text)
        text_tokens = self.tokenizer.text_to_tokens(text).to(self.device)

        # Extract prosodic features for Indic languages
        prosodic_features = None
        if language in {"hi", "sa", "mr", "ne", "bn", "gu", "ta", "te", "kn", "ml"}:
            varnas = self.prosody_engine.process_text(text, script="iast")
            prosodic_features = self.prosody_engine.extract_prosodic_features(varnas)
            self.conds.prosodic_features = prosodic_features
            self.conds.varna_sequence = varnas

        if cfg_weight > 0.0:
            text_tokens = torch.cat([text_tokens, text_tokens], dim=0)

        sot = self.t3.hp.start_text_token
        eot = self.t3.hp.stop_text_token
        text_tokens = F.pad(text_tokens, (1, 0), value=sot)
        text_tokens = F.pad(text_tokens, (0, 1), value=eot)

        with torch.inference_mode():
            speech_tokens = self.t3.inference(
                t3_cond=self.conds.t3,
                text_tokens=text_tokens,
                max_new_tokens=1000,
                temperature=temperature,
                cfg_weight=cfg_weight,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
            )
            speech_tokens = speech_tokens[0]
            speech_tokens = drop_invalid_tokens(speech_tokens)
            speech_tokens = speech_tokens[speech_tokens < 6561]
            speech_tokens = speech_tokens.to(self.device)

            wav, _ = self.s3gen.inference(
                speech_tokens=speech_tokens,
                ref_dict=self.conds.gen,
            )
            wav = wav.squeeze(0).detach().cpu().numpy()
            watermarked_wav = self.watermarker.apply_watermark(wav, sample_rate=self.sr)

        audio_tensor = torch.from_numpy(watermarked_wav).unsqueeze(0)

        if return_prosody and prosodic_features:
            return audio_tensor, prosodic_features
        return audio_tensor

    def stream(
        self,
        text: str,
        emotion: Optional[EmotionControl] = None,
        chunk_size_tokens: int = 50,
        **generate_kwargs,
    ) -> Generator[torch.Tensor, None, None]:
        """
        Stream audio generation in real-time chunks (<50ms first chunk latency).

        Yields:
            Audio chunks as torch.Tensor (1, chunk_samples)
        """
        if self._streaming_generator is None:
            config = StreamingConfig(chunk_size_tokens=chunk_size_tokens)
            self._streaming_generator = StreamingGenerator(self, config)

        yield from self._streaming_generator.stream_generate(text, emotion, **generate_kwargs)

    def reset_stream(self):
        """Reset streaming state for new generation."""
        self._streaming_generator = None


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_emotion(
    rasa: Union[str, Rasa],
    kaku: Union[str, KakuType] = KakuType.PRAKARA,
    kaku_intensity: float = 1.0,
    exaggeration: float = 0.5,
) -> EmotionControl:
    """Create EmotionControl from string or enum."""
    if isinstance(rasa, str):
        rasa = Rasa(rasa.lower())
    if isinstance(kaku, str):
        kaku = KakuType(kaku.lower())
    return EmotionControl(
        rasa=rasa,
        kaku=kaku,
        kaku_intensity=kaku_intensity,
        exaggeration=exaggeration,
    )


# Preset emotions for common use cases
EMOTION_PRESETS = {
    "neutral": create_emotion(Rasa.SHANTA, exaggeration=0.3),
    "happy": create_emotion(Rasa.HASYA, exaggeration=0.7),
    "sad": create_emotion(Rasa.KARUNA, exaggeration=0.8),
    "angry": create_emotion(Rasa.RAUDRA, exaggeration=0.9),
    "fearful": create_emotion(Rasa.BHAYANAKA, exaggeration=0.8),
    "wonder": create_emotion(Rasa.ADBHUTA, exaggeration=0.6),
    "romantic": create_emotion(Rasa.SHRINGARA, kaku=KakuType.PRAKARA, exaggeration=0.6),
    "heroic": create_emotion(Rasa.VEERA, exaggeration=0.7),
    "disgusted": create_emotion(Rasa.BEEBHATSA, exaggeration=0.7),
    "peaceful": create_emotion(Rasa.SHANTA, exaggeration=0.3),
}