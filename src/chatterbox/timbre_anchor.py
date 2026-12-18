"""
Rule 1: Timbre Anchor (Cohesion)
=================================
Matches the spectral envelope (vocal tract shape) of generated audio to the reference
using Linear Predictive Coding (LPC). Prevents the voice from sounding "generic" 
during extreme emotions or long generations.
"""
import logging
import numpy as np
import librosa
import scipy.signal as signal

logger = logging.getLogger(__name__)


def lock_timbre(
    generated_wav: np.ndarray,
    reference_wav: np.ndarray,
    sr: int = 24000,
    lpc_order: int = 12,
) -> np.ndarray:
    """
    Rule 1: Timbre Anchor (Cohesion)
    Matches the spectral envelope (vocal tract shape) of generated audio to the reference.
    
    Args:
        generated_wav: The generated audio waveform (float32)
        reference_wav: The reference audio waveform (float32)
        sr: Sample rate (default 24000 Hz for Chatterbox)
        lpc_order: LPC order for spectral envelope estimation (default 12 for F1, F2, F3)
    
    Returns:
        Timbre-anchored waveform as float32
    """
    try:
        # Ensure inputs are float32 and 1D
        generated_wav = np.asarray(generated_wav, dtype=np.float32).flatten()
        reference_wav = np.asarray(reference_wav, dtype=np.float32).flatten()
        
        # Extract LPC coefficients for spectral envelope
        # LPC order 12 captures first 3 formants well for 24kHz speech
        ref_lpc = librosa.lpc(reference_wav, order=lpc_order)
        gen_lpc = librosa.lpc(generated_wav, order=lpc_order)
        
        # Blend 70% reference envelope with 30% generated to keep it natural but anchored
        blended_lpc = (0.7 * ref_lpc) + (0.3 * gen_lpc)
        
        # Apply the filter to the generated waveform
        # signal.lfilter(b, a, x) where b=[1.0] (numerator), a=blended_lpc (denominator)
        anchored_wav = signal.lfilter([1.0], blended_lpc, generated_wav)
        
        # Normalize to prevent clipping (target -0.5 dBFS = 0.95 amplitude)
        max_val = np.max(np.abs(anchored_wav))
        if max_val > 0:
            anchored_wav = anchored_wav / max_val * 0.95
            
        return anchored_wav.astype(np.float32)
    except Exception as e:
        # Fallback: return original if LPC fails
        logger.warning(f"Timbre Anchor failed (lpc_order={lpc_order}), returning original: {e}")
        return np.asarray(generated_wav, dtype=np.float32).flatten()