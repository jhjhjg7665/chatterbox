"""
Rule 3: Translation Shadow (Separation but Aligned)
====================================================
Time-stretches the generated audio to perfectly match the duration of the 
source reference. Ensures perfect lip-sync for cross-language dubbing.
"""
import logging
import numpy as np
import librosa

logger = logging.getLogger(__name__)


def apply_translation_shadow(
    generated_wav: np.ndarray,
    reference_wav: np.ndarray,
    sr: int = 24000,
) -> np.ndarray:
    """
    Rule 3: Translation Shadow (Separation but aligned)
    Time-stretches the generated audio to perfectly match the duration of the source reference.
    
    Args:
        generated_wav: The generated audio waveform (float32)
        reference_wav: The reference audio waveform (float32) - source language audio
        sr: Sample rate (default 24000 Hz for Chatterbox)
    
    Returns:
        Time-stretched waveform matching reference duration as float32
    """
    try:
        import pyrubberband as pyrb
        use_rubberband = True
    except ImportError:
        use_rubberband = False
        logger.warning(
            "pyrubberband not found, falling back to librosa. "
            "Quality may be lower. Install rubberband-cli for best results."
        )

    # Ensure inputs are float32 and 1D
    generated_wav = np.asarray(generated_wav, dtype=np.float32).flatten()
    reference_wav = np.asarray(reference_wav, dtype=np.float32).flatten()

    # 1. Calculate durations
    ref_duration = len(reference_wav) / sr
    gen_duration = len(generated_wav) / sr
    
    # 2. Calculate stretch rate (avoid division by zero)
    if gen_duration == 0:
        return generated_wav.astype(np.float32)
        
    stretch_rate = ref_duration / gen_duration
    
    # 3. Apply high-quality time-stretching without changing pitch
    try:
        if use_rubberband:
            shadowed_wav = pyrb.time_stretch(generated_wav, sr, stretch_rate)
        else:
            # Fallback to librosa
            shadowed_wav = librosa.effects.time_stretch(generated_wav, rate=stretch_rate)
    except Exception as e:
        logger.error(f"Time-stretching failed, returning original: {e}")
        return generated_wav.astype(np.float32)
        
    # Ensure exact same length as reference for perfect lip-sync
    target_samples = len(reference_wav)
    if len(shadowed_wav) > target_samples:
        shadowed_wav = shadowed_wav[:target_samples]
    else:
        shadowed_wav = np.pad(shadowed_wav, (0, target_samples - len(shadowed_wav)), mode='constant')
        
    return shadowed_wav.astype(np.float32)