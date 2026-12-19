try:
    from importlib.metadata import version
except ImportError:
    from importlib_metadata import version  # For Python <3.8

__version__ = version("chatterbox-tts")


from .tts import (
    ChatterboxTTS,
    Rasa, KakuType, EmotionControl,
    create_emotion, EMOTION_PRESETS,
    StreamingConfig, StreamingGenerator,
    IndicProsodyEngine, IndicProsodicFeatures,
    ClarityGuardrail,
    SpeakerEmbeddingCache, get_speaker_cache,
)
from .vc import ChatterboxVC
from .mtl_tts import (
    ChatterboxMultilingualTTS,
    SUPPORTED_LANGUAGES,
)
from .indic_prosody import (
    Varna, SvaraPitch, Kala, Sthana, Prayatna, Ghosha, Prana, Anunasika,
    AyogavahaType, SvaraModifiers,
    encode_varna, encode_varnas, decode_varna, decode_bytes,
    apply_sandhi, syllabify, Akshara,
    detect_chandas,
    verify_shiksha_compliance,
)
# Boids-Inspired Voice Cloning Rules
from .timbre_anchor import lock_timbre
from .momentum_scheduler import get_momentum_chunks, inject_breath_between_chunks
from .pitch_contour_lock import match_pitch_contour
from .micro_jitter import add_micro_jitter
from .translation_shadow import apply_translation_shadow