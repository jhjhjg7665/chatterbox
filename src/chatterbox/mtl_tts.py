from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Generator, Union
import os
import functools
import hashlib

import librosa
import torch
import perth
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from huggingface_hub import snapshot_download

from .models.t3 import T3
from .models.t3.modules.t3_config import T3Config
from .models.s3tokenizer import S3_SR, S3_TOKEN_RATE, drop_invalid_tokens
from .models.s3gen import S3GEN_SR, S3Gen
from .models.tokenizers import MTLTokenizer
from .models.voice_encoder import VoiceEncoder
from .models.t3.modules.cond_enc import T3Cond
from .indic_prosody import (
    IndicProsodyEngine, IndicProsodicFeatures, Varna, SvaraPitch, Kala, Sthana,
    Anunasika, AyogavahaType, ClarityGuardrail, DEFAULT_ENGINE
)
from .tts import (
    Rasa, KakuType, RASA_PROSODY_MAP, EmotionControl,
    SpeakerEmbeddingCache, get_speaker_cache,
    apply_fp16_optimization, apply_int8_quantization, optimize_for_inference,
    StreamingConfig, StreamingGenerator,
    Conditionals, create_emotion, EMOTION_PRESETS
)


REPO_ID = "ResembleAI/chatterbox"
DEFAULT_MULTILINGUAL_T3_MODEL = "t3_mtl23ls_v2.safetensors"
MULTILINGUAL_T3_MODELS = {
    "v2": "t3_mtl23ls_v2.safetensors",
    "t3_mtl23ls_v2": "t3_mtl23ls_v2.safetensors",
    "v3": "t3_mtl23ls_v3.safetensors",
    "t3_mtl23ls_v3": "t3_mtl23ls_v3.safetensors",
}

# Supported languages for the multilingual model
SUPPORTED_LANGUAGES = {
  "ar": "Arabic", "da": "Danish", "de": "German", "el": "Greek",
  "en": "English", "es": "Spanish", "fi": "Finnish", "fr": "French",
  "he": "Hebrew", "hi": "Hindi", "it": "Italian", "ja": "Japanese",
  "ko": "Korean", "ms": "Malay", "nl": "Dutch", "no": "Norwegian",
  "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "sv": "Swedish",
  "sw": "Swahili", "tr": "Turkish", "zh": "Chinese",
}


def _resolve_multilingual_t3_model(t3_model: str | None) -> str:
    if t3_model is None:
        return DEFAULT_MULTILINGUAL_T3_MODEL
    if t3_model in MULTILINGUAL_T3_MODELS:
        return MULTILINGUAL_T3_MODELS[t3_model]
    if t3_model.endswith(".safetensors"):
        return t3_model
    raise ValueError(
        f"Unknown multilingual T3 model '{t3_model}'. "
        f"Expected one of {sorted(MULTILINGUAL_T3_MODELS)} or a .safetensors filename."
    )


def punc_norm(text: str) -> str:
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
    sentence_enders = {".", "!", "?", "-", ",", "、", "，", "。", "？", "！"}
    if not any(text.endswith(p) for p in sentence_enders):
        text += "."
    return text


class ChatterboxMultilingualTTS:
    ENC_COND_LEN = 6 * S3_SR
    DEC_COND_LEN = 10 * S3GEN_SR

    def __init__(
        self,
        t3: T3,
        s3gen: S3Gen,
        ve: VoiceEncoder,
        tokenizer: MTLTokenizer,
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

        # Prosody engine (for Indic languages)
        self.prosody_engine = IndicProsodyEngine()

        # Streaming state
        self._streaming_generator: Optional[StreamingGenerator] = None

        # Apply optimizations
        if use_fp16 or use_int8 or compile_mode:
            self.t3, self.s3gen = optimize_for_inference(
                self.t3, self.s3gen, device, use_fp16, use_int8, compile_mode
            )

    @classmethod
    def get_supported_languages(cls):
        return SUPPORTED_LANGUAGES.copy()

    @classmethod
    def from_local(
        cls,
        ckpt_dir,
        device,
        t3_model: str | None = None,
        use_fp16: bool = False,
        use_int8: bool = False,
        compile_mode: Optional[str] = None,
        speaker_cache_size: int = 32,
    ) -> 'ChatterboxMultilingualTTS':
        ckpt_dir = Path(ckpt_dir)
        t3_model = _resolve_multilingual_t3_model(t3_model)

        if device in ["cpu", "mps"]:
            map_location = torch.device('cpu')
        else:
            map_location = None

        ve = VoiceEncoder()
        ve.load_state_dict(
            torch.load(ckpt_dir / "ve.pt", map_location=map_location, weights_only=True)
        )
        ve.to(device).eval()

        t3 = T3(T3Config.multilingual())
        t3_state = load_safetensors(ckpt_dir / t3_model)
        if "model" in t3_state.keys():
            t3_state = t3_state["model"][0]
        t3.load_state_dict(t3_state)
        t3.to(device).eval()

        s3gen = S3Gen()
        s3gen.load_state_dict(
            torch.load(ckpt_dir / "s3gen.pt", map_location=map_location, weights_only=True)
        )
        s3gen.to(device).eval()

        tokenizer = MTLTokenizer(
            str(ckpt_dir / "grapheme_mtl_merged_expanded_v1.json")
        )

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
        device: torch.device,
        t3_model: str | None = None,
        use_fp16: bool = False,
        use_int8: bool = False,
        compile_mode: Optional[str] = None,
        speaker_cache_size: int = 32,
    ) -> 'ChatterboxMultilingualTTS':
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"

        t3_model = _resolve_multilingual_t3_model(t3_model)
        ckpt_dir = Path(
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="model",
                revision="main",
                allow_patterns=["ve.pt", t3_model, "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"],
                token=os.getenv("HF_TOKEN"),
            )
        )
        return cls.from_local(
            ckpt_dir, device, t3_model=t3_model,
            use_fp16=use_fp16, use_int8=use_int8, compile_mode=compile_mode,
            speaker_cache_size=speaker_cache_size,
        )

    def prepare_conditionals(
        self,
        wav_fpath: str,
        exaggeration: float = 0.5,
        emotion: Optional[EmotionControl] = None,
        use_cache: bool = True,
    ):
        # Check cache first
        if use_cache:
            cached = self.speaker_cache.get(wav_fpath, exaggeration, self.DEC_COND_LEN)
            if cached:
                ve_embed, s3gen_ref_dict = cached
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
        t3_cond_prompt_tokens = None
        if plen := self.t3.hp.speech_cond_prompt_len:
            s3_tokzr = self.s3gen.tokenizer
            t3_cond_prompt_tokens, _ = s3_tokzr.forward([ref_16k_wav[:self.ENC_COND_LEN]], max_len=plen)
            t3_cond_prompt_tokens = torch.atleast_2d(t3_cond_prompt_tokens).to(self.device)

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

        self.conds = Conditionals(t3_cond, s3gen_ref_dict, emotion=emotion)

    def generate(
        self,
        text: str,
        language_id: str,
        audio_prompt_path: Optional[str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.8,
        repetition_penalty: float = 1.2,
        min_p: float = 0.05,
        top_p: float = 1.0,
        emotion: Optional[EmotionControl] = None,
        return_prosody: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, IndicProsodicFeatures]]:
        # Validate language_id
        if language_id and language_id.lower() not in SUPPORTED_LANGUAGES:
            supported_langs = ", ".join(SUPPORTED_LANGUAGES.keys())
            raise ValueError(
                f"Unsupported language_id '{language_id}'. "
                f"Supported languages: {supported_langs}"
            )

        if audio_prompt_path:
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration, emotion=emotion)
        else:
            assert self.conds is not None, "Please `prepare_conditionals` first or specify `audio_prompt_path`"
            if emotion and self.conds.emotion != emotion:
                self.conds.emotion = emotion

        # Update exaggeration/emotion in T3Cond
        if self.conds.emotion:
            prosody_params = self.conds.emotion.get_prosody_params()
            effective_exag = prosody_params.get("exaggeration", exaggeration)
        else:
            effective_exag = exaggeration

        if float(effective_exag) != float(self.conds.t3.emotion_adv[0, 0, 0].item()):
            _cond: T3Cond = self.conds.t3
            self.conds.t3 = T3Cond(
                speaker_emb=_cond.speaker_emb,
                cond_prompt_speech_tokens=_cond.cond_prompt_speech_tokens,
                emotion_adv=effective_exag * torch.ones(1, 1, 1),
            ).to(device=self.device)

        # Norm and tokenize text
        text = punc_norm(text)
        text_tokens = self.tokenizer.text_to_tokens(
            text, language_id=language_id.lower() if language_id else None
        ).to(self.device)

        # Extract prosodic features for Indic languages
        prosodic_features = None
        indic_languages = {"hi", "sa", "mr", "ne", "bn", "gu", "ta", "te", "kn", "ml"}
        if language_id.lower() in indic_languages:
            varnas = self.prosody_engine.process_text(text, script="iast")
            prosodic_features = self.prosody_engine.extract_prosodic_features(varnas)
            self.conds.prosodic_features = prosodic_features
            self.conds.varna_sequence = varnas

        text_tokens = torch.cat([text_tokens, text_tokens], dim=0)  # CFG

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
            speech_tokens = speech_tokens.to(self.device)

            wav, _ = self.s3gen.inference(
                speech_tokens=speech_tokens,
                ref_dict=self.conds.gen,
            )
            wav = wav.squeeze(0).detach().cpu().numpy()

            # Drop final token noise
            n_tokens = int(speech_tokens.shape[-1])
            st_len = max(1, n_tokens - 1)
            wav = wav[: st_len * (S3GEN_SR // S3_TOKEN_RATE)]

            watermarked_wav = self.watermarker.apply_watermark(wav, sample_rate=self.sr)

        audio_tensor = torch.from_numpy(watermarked_wav).unsqueeze(0)

        if return_prosody and prosodic_features:
            return audio_tensor, prosodic_features
        return audio_tensor

    def stream(
        self,
        text: str,
        language_id: str,
        emotion: Optional[EmotionControl] = None,
        chunk_size_tokens: int = 50,
        **generate_kwargs,
    ) -> Generator[torch.Tensor, None, None]:
        if self._streaming_generator is None:
            config = StreamingConfig(chunk_size_tokens=chunk_size_tokens)
            self._streaming_generator = StreamingGenerator(self, config)

        # Validate language
        if language_id.lower() not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {language_id}")

        yield from self._streaming_generator.stream_generate(text, emotion, language_id=language_id, **generate_kwargs)

    def reset_stream(self):
        self._streaming_generator = None