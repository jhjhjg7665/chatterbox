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
        # Ensure inputs are float32 and 1D, clean NaN/Inf
        generated_wav = np.asarray(generated_wav, dtype=np.float32).flatten()
        reference_wav = np.asarray(reference_wav, dtype=np.float32).flatten()
        
        # Clean NaN/Inf from inputs
        generated_wav = np.nan_to_num(generated_wav, nan=0.0, posinf=0.0, neginf=0.0)
        reference_wav = np.nan_to_num(reference_wav, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Extract LPC coefficients for spectral envelope
        # LPC order 12 captures first 3 formants well for 24kHz speech
        ref_lpc = librosa.lpc(reference_wav, order=lpc_order)
        gen_lpc = librosa.lpc(generated_wav, order=lpc_order)
        
        # Clean LPC coefficients
        ref_lpc = np.nan_to_num(ref_lpc, nan=0.0, posinf=0.0, neginf=0.0)
        gen_lpc = np.nan_to_num(gen_lpc, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Blend 50% reference envelope with 50% generated (safer than 70/30)
        blended_lpc = (0.5 * ref_lpc) + (0.5 * gen_lpc)
        
        # Stability check: if filter poles are too close to unit circle, return original
        if np.max(np.abs(blended_lpc[1:])) > 0.99:
            logger.warning(f"Timbre Anchor: LPC filter unstable (max pole={np.max(np.abs(blended_lpc[1:])):.4f}), returning original")
            return generated_wav.astype(np.float32)
        
        # Apply the filter to the generated waveform
        # signal.lfilter(b, a, x) where b=[1.0] (numerator), a=blended_lpc (denominator)
        anchored_wav = signal.lfilter([1.0], blended_lpc, generated_wav)
        
        # Check for NaN/Inf in output
        if not np.isfinite(anchored_wav).all():
            logger.warning("Timbre Anchor: output contains NaN/Inf, returning original")
            return generated_wav.astype(np.float32)
        
        # Normalize to prevent clipping (target -0.5 dBFS = 0.95 amplitude)
        max_val = np.max(np.abs(anchored_wav))
        if max_val > 0:
            anchored_wav = anchored_wav / max_val * 0.95
            
        return anchored_wav.astype(np.float32)
    except Exception as e:
        # Fallback: return original if LPC fails
        logger.warning(f"Timbre Anchor failed (lpc_order={lpc_order}), returning original: {e}")
        return np.asarray(generated_wav, dtype=np.float32).flatten()