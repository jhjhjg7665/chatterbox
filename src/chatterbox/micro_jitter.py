"""
Micro-Jitter (Imperfection Injector)
=====================================
Applies subtle, high-frequency random modulation to simulate natural human
vocal cord imperfections (shimmer/jitter). Adds the "human touch" that
perfectly synthesized audio often lacks.
"""
import logging
import numpy as np
import scipy.signal as signal

logger = logging.getLogger(__name__)


def add_micro_jitter(
    wav: np.ndarray,
    sr: int = 24000,
    jitter_amount: float = 0.005,
    shimmer_amount: float = 0.003,
    jitter_freq_range: tuple = (2.0, 15.0),
    seed: int = None,
) -> np.ndarray:
    """
    Add Micro-Jitter (Imperfection Injector)
    Applies subtle, high-frequency random modulation to simulate natural human
    vocal cord imperfections (jitter = frequency variation, shimmer = amplitude variation).
    
    Args:
        wav: Input audio waveform (float32)
        sr: Sample rate (default 24000 Hz)
        jitter_amount: Standard deviation of frequency modulation in semitones (default 0.005)
        shimmer_amount: Standard deviation of amplitude modulation as fraction (default 0.003)
        jitter_freq_range: Min/max frequency of jitter modulation in Hz (default 2-15 Hz)
        seed: Random seed for reproducibility (default None)
    
    Returns:
        Jittered waveform as float32, normalized to prevent clipping
    """
    try:
        if seed is not None:
            np.random.seed(seed)
        
        wav = np.asarray(wav, dtype=np.float32).flatten()
        n_samples = len(wav)
        duration = n_samples / sr
        
        if n_samples < 100:
            return wav.astype(np.float32)
        
        # 1. Generate Jitter (frequency modulation) - pitch variation
        # Create a slow-varying random walk for frequency deviation
        jitter_n = int(duration * 100)  # 100 control points per second
        jitter_curve = np.random.normal(0, jitter_amount, jitter_n)
        # Smooth the jitter curve
        jitter_curve = signal.savgol_filter(jitter_curve, window_length=min(51, jitter_n//2*2+1), polyorder=3)
        # Interpolate to sample rate
        jitter_t = np.linspace(0, duration, jitter_n)
        sample_t = np.arange(n_samples) / sr
        jitter_per_sample = np.interp(sample_t, jitter_t, jitter_curve)
        # Convert semitone deviation to frequency ratio
        freq_ratios = 2 ** (jitter_per_sample / 12)
        
        # 2. Generate Shimmer (amplitude modulation) - intensity variation
        shimmer_n = int(duration * 50)  # 50 control points per second
        shimmer_curve = np.random.normal(0, shimmer_amount, shimmer_n)
        shimmer_curve = signal.savgol_filter(shimmer_curve, window_length=min(51, shimmer_n//2*2+1), polyorder=3)
        shimmer_t = np.linspace(0, duration, shimmer_n)
        shimmer_per_sample = np.interp(sample_t, shimmer_t, shimmer_curve)
        # Amplitude modulation: 1 + shimmer (centered at 1)
        amp_mod = 1.0 + shimmer_per_sample
        
        # 3. Apply jitter via phase modulation (more natural than pitch shifting)
        # We'll use a phase vocoder approach for small jitter
        # For small amounts, we can approximate with time-varying delay
        
        # Simple approach: modulate instantaneous phase
        # Create analytic signal via Hilbert transform
        analytic = signal.hilbert(wav)
        instantaneous_phase = np.unwrap(np.angle(analytic))
        instantaneous_amplitude = np.abs(analytic)
        
        # Apply shimmer to amplitude
        instantaneous_amplitude = instantaneous_amplitude * amp_mod
        
        # Apply jitter to phase (frequency is derivative of phase)
        # Frequency deviation = 2π * f * jitter_ratio
        # Phase deviation = integral of frequency deviation
        nominal_freq = 2 * np.pi * np.arange(n_samples) / sr  # Not quite right, need actual frequency
        
        # Simpler approach: use time-varying resampling for jitter
        # This is more natural for small jitter amounts
        
        # Build time-warping function for jitter
        # Cumulative phase deviation
        cum_phase_dev = np.cumsum(jitter_per_sample) / sr * 2 * np.pi * 440  # Reference 440Hz
        # Time warping: t' = t + phase_dev / (2π * f_instant)
        # Approximate with dominant frequency
        f0_est = librosa.yin(wav, fmin=80, fmax=400, sr=sr)
        f0_median = np.nanmedian(f0_est[f0_est > 0])
        if np.isnan(f0_median):
            f0_median = 200.0  # Default
        
        time_warp = np.arange(n_samples) / sr + cum_phase_dev / (2 * np.pi * f0_median)
        time_warp = np.clip(time_warp, 0, duration - 1/sr)
        
        # Resample with time warping (jitter)
        jittered_wav = np.interp(np.arange(n_samples) / sr, time_warp, wav)
        
        # Apply shimmer (amplitude modulation)
        jittered_wav = jittered_wav * amp_mod
        
    except Exception as e:
        logger.warning(f"Advanced jitter failed, using simple method: {e}")
        # Fallback to simple method
        wav = np.asarray(wav, dtype=np.float32).flatten()
        n_samples = len(wav)
        jitter_per_sample = np.random.normal(0, jitter_amount / 12, n_samples)  # Convert to linear
        shimmer_per_sample = np.random.normal(0, shimmer_amount, n_samples)
        
        # Simple amplitude modulation
        jittered_wav = wav * (1 + shimmer_per_sample)
        
        # Simple pitch jitter via slight time-stretch per sample (approximation)
        # Not perfect but safe fallback
        return wav.astype(np.float32)

    # 4. Normalize to prevent clipping
    max_val = np.max(np.abs(jittered_wav))
    if max_val > 0:
        jittered_wav = jittered_wav / max_val * 0.95
    
    return jittered_wav.astype(np.float32)


def add_simple_jitter(
    wav: np.ndarray,
    sr: int = 24000,
    jitter_amount: float = 0.005,
    shimmer_amount: float = 0.003,
) -> np.ndarray:
    """
    Simple, robust micro-jitter using noise modulation.
    Less natural but guaranteed to work.
    
    Args:
        wav: Input audio waveform
        sr: Sample rate
        jitter_amount: Pitch variation in semitones (std)
        shimmer_amount: Amplitude variation as fraction (std)
    
    Returns:
        Jittered waveform as float32
    """
    try:
        wav = np.asarray(wav, dtype=np.float32).flatten()
        n_samples = len(wav)
        
        # Generate smooth random curves for jitter and shimmer
        # Use low-frequency noise for natural variation
        control_rate = 100  # Hz
        n_control = int(n_samples / sr * control_rate)
        
        # Jitter: pitch variation (convert to frequency ratio)
        jitter_control = np.random.normal(0, jitter_amount, n_control)
        # Shimmer: amplitude variation
        shimmer_control = np.random.normal(0, shimmer_amount, n_control)
        
        # Smooth with low-pass filter
        from scipy.signal import butter, filtfilt
        b, a = butter(2, 20 / (control_rate / 2), btype='low')
        jitter_control = filtfilt(b, a, jitter_control)
        shimmer_control = filtfilt(b, a, shimmer_control)
        
        # Interpolate to sample rate
        t_control = np.linspace(0, n_samples/sr, n_control)
        t_samples = np.arange(n_samples) / sr
        
        jitter_per_sample = np.interp(t_samples, t_control, jitter_control)
        shimmer_per_sample = np.interp(t_samples, t_control, shimmer_control)
        
        # Apply shimmer (amplitude modulation)
        wav = wav * (1 + shimmer_per_sample)
        
        # For jitter, we do a subtle time-warping
        # Convert semitone deviation to time-stretch ratio
        stretch_ratios = 2 ** (-jitter_per_sample / 12)
        
        # Cumulative time warp
        cum_warp = np.cumsum(stretch_ratios) / sr
        # Normalize to maintain duration
        cum_warp = cum_warp / cum_warp[-1] * (n_samples / sr)
        
        # Resample
        warped_wav = np.interp(np.arange(n_samples) / sr, cum_warp, wav)
        
        # Normalize
        max_val = np.max(np.abs(warped_wav))
        if max_val > 0:
            warped_wav = warped_wav / max_val * 0.95
        
        return warped_wav.astype(np.float32)
        
    except Exception as e:
        logger.error(f"Simple jitter failed, returning original: {e}")
        return np.asarray(wav, dtype=np.float32).flatten()