"""
Rule 2: Emotional Momentum (Alignment)
=======================================
Splits text by punctuation and decays exaggeration/cfg_weight naturally 
chunk-by-chunk, mimicking human breath and emotional fade.

Also includes Breath Injector for natural inhalation sounds between chunks.
"""
import logging
import re
from typing import List, Tuple
import numpy as np

logger = logging.getLogger(__name__)


def get_momentum_chunks(
    text: str,
    base_exaggeration: float = 0.7,
    momentum_decay: float = 0.85,
) -> List[Tuple[str, float, float]]:
    """
    Rule 2: Emotional Momentum (Alignment)
    Splits text by punctuation and decays exaggeration/cfg_weight naturally.
    
    Args:
        text: Input text to split into chunks
        base_exaggeration: Starting exaggeration value (0.0 to 1.0)
        momentum_decay: Decay factor for emotion intensity per chunk (default 0.85 = 85% retention)
    
    Returns:
        List of tuples: (chunk_text, chunk_exaggeration, chunk_cfg_weight)
    """
    # Split by major punctuation, keeping the delimiters
    # Pattern matches: . ! ? ; and their combinations
    chunks = re.split(r'([.!?;]+)', text)
    
    scheduled_chunks = []
    current_exag = base_exaggeration
    current_cfg = 0.3  # Start lower for expressive speech
    
    for i in range(0, len(chunks) - 1, 2):
        chunk_text = chunks[i].strip()
        punctuation = chunks[i+1].strip() if i+1 < len(chunks) else ""
        
        if not chunk_text:
            continue
            
        scheduled_chunks.append((
            chunk_text + " " + punctuation,
            current_exag,
            current_cfg
        ))
        
        # Apply Momentum Decay for the next chunk
        current_exag = max(0.3, current_exag * momentum_decay)
        current_cfg = min(0.6, current_cfg + 0.05)  # Slowly normalize CFG
        
    # Handle case where text has no punctuation
    if not scheduled_chunks and text.strip():
        scheduled_chunks.append((text.strip(), base_exaggeration, 0.3))
        
    return scheduled_chunks


def inject_breath_between_chunks(
    chunks_audio_list: List[np.ndarray],
    sr: int = 24000,
    breath_duration_range: tuple = (0.1, 0.2),
    breath_amplitude: float = 0.05,
    breath_noise_color: str = "pink",
) -> np.ndarray:
    """
    Breath Injector - Realism Enhancer
    Concatenates short, low-amplitude breath sounds between generated audio chunks
    to simulate natural inhalation between phrases.
    
    Args:
        chunks_audio_list: List of audio chunks (numpy arrays) to join
        sr: Sample rate (default 24000 Hz)
        breath_duration_range: Min/max breath duration in seconds (default 0.1-0.2s)
        breath_amplitude: Peak amplitude of breath sound (default 0.05 = -26 dB)
        breath_noise_color: Type of noise - "white", "pink", or "brown" (default "pink")
    
    Returns:
        Concatenated audio with breaths between chunks as float32
    """
    if not chunks_audio_list:
        return np.array([], dtype=np.float32)
    
    if len(chunks_audio_list) == 1:
        return np.asarray(chunks_audio_list[0], dtype=np.float32).flatten()
    
    try:
        result_chunks = []
        
        for i, chunk in enumerate(chunks_audio_list):
            chunk = np.asarray(chunk, dtype=np.float32).flatten()
            result_chunks.append(chunk)
            
            # Add breath after each chunk except the last
            if i < len(chunks_audio_list) - 1:
                # Random breath duration within range
                breath_duration = np.random.uniform(*breath_duration_range)
                breath_samples = int(sr * breath_duration)
                
                # Generate breath noise
                if breath_noise_color == "white":
                    breath = np.random.normal(0, 1, breath_samples)
                elif breath_noise_color == "pink":
                    # Pink noise: 1/f spectrum
                    breath = _generate_pink_noise(breath_samples)
                elif breath_noise_color == "brown":
                    # Brown noise: 1/f^2 spectrum (more low-end)
                    breath = _generate_brown_noise(breath_samples)
                else:
                    breath = np.random.normal(0, 1, breath_samples)
                
                # Apply breath envelope (fade in/out like natural inhalation)
                envelope = _breath_envelope(breath_samples)
                breath = breath * envelope
                
                # Scale to desired amplitude
                breath = breath * breath_amplitude
                
                result_chunks.append(breath)
        
        # Concatenate all
        result = np.concatenate(result_chunks)
        
        # Normalize to prevent clipping
        max_val = np.max(np.abs(result))
        if max_val > 0:
            result = result / max_val * 0.95
            
        return result.astype(np.float32)
        
    except Exception as e:
        logger.warning(f"Breath injection failed, concatenating without breaths: {e}")
        return np.concatenate([np.asarray(c, dtype=np.float32).flatten() for c in chunks_audio_list])


def _generate_pink_noise(n_samples: int) -> np.ndarray:
    """Generate pink noise (1/f spectrum) using Voss-McCartney algorithm."""
    # Simple approximation: filter white noise
    white = np.random.normal(0, 1, n_samples)
    # Simple 1/f filter using cumulative sum with decay
    pink = np.cumsum(white) * 0.99
    pink = pink - np.mean(pink)
    if np.max(np.abs(pink)) > 0:
        pink = pink / np.max(np.abs(pink))
    return pink


def _generate_brown_noise(n_samples: int) -> np.ndarray:
    """Generate brown noise (1/f^2 spectrum) - more low-frequency energy."""
    white = np.random.normal(0, 1, n_samples)
    brown = np.cumsum(white)
    brown = brown - np.mean(brown)
    if np.max(np.abs(brown)) > 0:
        brown = brown / np.max(np.abs(brown))
    return brown


def _breath_envelope(n_samples: int) -> np.ndarray:
    """Create natural breath envelope: slow attack, sustained, quick release."""
    # Attack: 30%, Sustain: 40%, Release: 30%
    attack_len = int(n_samples * 0.3)
    sustain_len = int(n_samples * 0.4)
    release_len = n_samples - attack_len - sustain_len
    
    envelope = np.ones(n_samples)
    if attack_len > 0:
        envelope[:attack_len] = np.linspace(0, 1, attack_len) ** 2  # Quadratic attack
    if release_len > 0:
        envelope[-release_len:] = np.linspace(1, 0, release_len) ** 0.5  # Square root release
    
    return envelope