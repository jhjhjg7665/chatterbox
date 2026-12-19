"""
Micro-Jitter (Imperfection Injector)
=====================================
Applies subtle, high-frequency random modulation to simulate natural human
vocal cord imperfections (shimmer/jitter). Adds the "human touch" that
perfectly synthesized audio often lacks.
"""
import logging
import numpy as np
import librosa

logger = logging.getLogger(__name__)


def add_micro_jitter(
    wav: np.ndarray,
    sr: int = 24000,
    jitter_amount: float = 0.005,
    shimmer_amount: float = 0.003,
    seed: int = None,
) -> np.ndarray:
    """
    Add Micro-Jitter (Imperfection Injector) - Simple & Robust Version
    Applies subtle amplitude modulation (shimmer) and gentle pitch variation (jitter)
    to simulate natural human vocal cord imperfections.
    
    Args:
        wav: Input audio waveform (float32)
        sr: Sample rate (default 24000 Hz)
        jitter_amount: Standard deviation of pitch variation in semitones (default 0.005)
        shimmer_amount: Standard deviation of amplitude modulation as fraction (default 0.003)
        seed: Random seed for reproducibility (default None)
    
    Returns:
        Jittered waveform as float32, normalized to prevent clipping
    """
    try:
        if seed is not None:
            np.random.seed(seed)
        
        wav = np.asarray(wav, dtype=np.float32).flatten()
        n_samples = len(wav)
        
        if n_samples < 100:
            return wav.astype(np.float32)
        
        duration = n_samples / sr
        
        # Generate smooth random curves for jitter and shimmer using low-frequency noise
        control_rate = 50  # Hz - control points per second
        n_control = max(4, int(duration * control_rate))
        
        # Shimmer: amplitude variation (multiplicative)
        shimmer_control = np.random.normal(0, shimmer_amount, n_control)
        
        # Jitter: pitch variation in semitones (additive)
        jitter_control = np.random.normal(0, jitter_amount, n_control)
        
        # Smooth with low-pass filter (simple moving average for robustness)
        window_size = min(5, n_control // 2 * 2 + 1)
        if window_size >= 3:
            kernel = np.ones(window_size) / window_size
            shimmer_control = np.convolve(shimmer_control, kernel, mode='same')
            jitter_control = np.convolve(jitter_control, kernel, mode='same')
        
        # Interpolate to sample rate
        t_control = np.linspace(0, duration, n_control)
        t_samples = np.arange(n_samples) / sr
        
        shimmer_per_sample = np.interp(t_samples, t_control, shimmer_control)
        jitter_per_sample = np.interp(t_samples, t_control, jitter_control)
        
        # Apply shimmer (amplitude modulation) - centered at 1.0
        amp_mod = 1.0 + shimmer_per_sample
        wav = wav * amp_mod
        
        # Apply jitter via subtle time-warping (pitch variation)
        # Convert semitone deviation to time-stretch ratio
        # Positive jitter = higher pitch = faster playback = shorter duration
        stretch_ratios = 2 ** (-jitter_per_sample / 12)
        
        # Cumulative time warp
        cum_warp = np.cumsum(stretch_ratios) / sr
        
        # Normalize to maintain exact original duration
        if cum_warp[-1] > 0:
            cum_warp = cum_warp / cum_warp[-1] * duration
        
        # Resample with time warping (jitter)
        jittered_wav = np.interp(np.arange(n_samples) / sr, cum_warp, wav)
        
        # Ensure same length
        if len(jittered_wav) != n_samples:
            if len(jittered_wav) > n_samples:
                jittered_wav = jittered_wav[:n_samples]
            else:
                jittered_wav = np.pad(jittered_wav, (0, n_samples - len(jittered_wav)))
        
        # Clean NaN/Inf
        jittered_wav = np.nan_to_num(jittered_wav, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Normalize to prevent clipping (target -0.5 dBFS = 0.95 amplitude)
        max_val = np.max(np.abs(jittered_wav))
        if max_val > 0:
            jittered_wav = jittered_wav / max_val * 0.95
        
        return jittered_wav.astype(np.float32)
        
    except Exception as e:
        logger.warning(f"Micro-jitter failed, returning original: {e}")
        return np.asarray(wav, dtype=np.float32).flatten()