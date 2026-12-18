"""
S2S Pitch Contour Lock (F0 Warping)
====================================
Matches the fundamental frequency (F0) contour of generated audio to the reference
using pitch shifting. Essential for Speech-to-Speech and translation dubbing
where the generated voice should follow the source speaker's prosody.
"""
import logging
import numpy as np
import librosa

logger = logging.getLogger(__name__)


def match_pitch_contour(
    generated_wav: np.ndarray,
    reference_wav: np.ndarray,
    sr: int = 24000,
    chunk_duration_ms: int = 100,
    max_shift_semitones: float = 3.0,
) -> np.ndarray:
    """
    S2S Pitch Contour Lock (F0 Warping)
    Subtly shifts the generated audio's pitch at the chunk level to loosely
    follow the reference's pitch trajectory, without changing duration.
    
    Args:
        generated_wav: The generated audio waveform (float32)
        reference_wav: The reference audio waveform (float32) - source speaker
        sr: Sample rate (default 24000 Hz for Chatterbox)
        chunk_duration_ms: Duration of pitch analysis windows in milliseconds
        max_shift_semitones: Maximum allowed pitch shift in semitones (safety limit)
    
    Returns:
        Pitch-warped waveform matching reference F0 contour as float32
    """
    try:
        import pyrubberband as pyrb
        use_rubberband = True
    except ImportError:
        use_rubberband = False
        logger.warning(
            "pyrubberband not found for pitch contour locking, "
            "falling back to librosa. Quality may be lower. "
            "Install rubberband-cli for best results."
        )

    # Ensure inputs are float32 and 1D
    generated_wav = np.asarray(generated_wav, dtype=np.float32).flatten()
    reference_wav = np.asarray(reference_wav, dtype=np.float32).flatten()

    # 1. Extract F0 contours using librosa.pyin (robust pitch tracking)
    # Frame length and hop length based on chunk_duration_ms
    frame_length = int(sr * chunk_duration_ms / 1000)
    hop_length = frame_length // 4  # 75% overlap for smooth contours

    # Extract F0 from reference
    f0_ref, voiced_flag_ref, voiced_probs_ref = librosa.pyin(
        reference_wav,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    # Extract F0 from generated
    f0_gen, voiced_flag_gen, voiced_probs_gen = librosa.pyin(
        generated_wav,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    # 2. Align F0 sequences (they may have different lengths)
    min_len = min(len(f0_ref), len(f0_gen))
    f0_ref = f0_ref[:min_len]
    f0_gen = f0_gen[:min_len]
    voiced_flag_ref = voiced_flag_ref[:min_len]
    voiced_flag_gen = voiced_flag_gen[:min_len]

    # 3. Compute pitch shift ratios per frame (only where both are voiced)
    shift_ratios = np.ones(min_len)
    valid_frames = (~np.isnan(f0_ref)) & (~np.isnan(f0_gen)) & voiced_flag_ref & voiced_flag_gen
    
    if np.any(valid_frames):
        # Calculate semitone difference: 12 * log2(f0_ref / f0_gen)
        semitone_diff = 12 * np.log2(f0_ref[valid_frames] / f0_gen[valid_frames])
        # Clamp to safety limit
        semitone_diff = np.clip(semitone_diff, -max_shift_semitones, max_shift_semitones)
        shift_ratios[valid_frames] = 2 ** (semitone_diff / 12)

    # 4. Apply pitch shifting in chunks using the computed ratios
    # We'll use a sliding window approach with overlap-add
    hop_samples = hop_length
    win_samples = frame_length
    
    output_wav = np.zeros_like(generated_wav)
    window = np.hanning(win_samples)
    
    for i in range(min_len):
        start = i * hop_samples
        end = min(start + win_samples, len(generated_wav))
        
        if end - start < win_samples // 2:
            break
            
        chunk = generated_wav[start:end]
        if len(chunk) == 0:
            continue
            
        # Get shift ratio for this frame (or average of nearby frames)
        ratio = shift_ratios[i]
        
        if abs(ratio - 1.0) > 0.001:  # Only shift if meaningful difference
            try:
                if use_rubberband:
                    shifted_chunk = pyrb.pitch_shift(chunk, sr, 12 * np.log2(ratio))
                else:
                    # librosa pitch shift uses n_steps in semitones
                    shifted_chunk = librosa.effects.pitch_shift(
                        chunk, sr=sr, n_steps=12 * np.log2(ratio)
                    )
                
                # Ensure same length
                if len(shifted_chunk) != len(chunk):
                    if len(shifted_chunk) > len(chunk):
                        shifted_chunk = shifted_chunk[:len(chunk)]
                    else:
                        shifted_chunk = np.pad(shifted_chunk, (0, len(chunk) - len(shifted_chunk)))
                
                chunk = shifted_chunk
            except Exception as e:
                logger.warning(f"Pitch shift failed at frame {i}: {e}")
        
        # Overlap-add
        if end - start == len(window):
            output_wav[start:end] += chunk * window
        else:
            output_wav[start:end] += chunk[:end-start] * window[:end-start]

    # Handle any remaining tail
    tail_start = min_len * hop_samples
    if tail_start < len(generated_wav):
        output_wav[tail_start:] = generated_wav[tail_start:]

    # Normalize to prevent clipping
    max_val = np.max(np.abs(output_wav))
    if max_val > 0:
        output_wav = output_wav / max_val * 0.95

    return output_wav.astype(np.float32)


def match_pitch_contour_simple(
    generated_wav: np.ndarray,
    reference_wav: np.ndarray,
    sr: int = 24000,
    max_shift_semitones: float = 3.0,
) -> np.ndarray:
    """
    Simplified pitch contour matching using global F0 statistics.
    Faster but less precise than frame-by-frame matching.
    
    Args:
        generated_wav: The generated audio waveform (float32)
        reference_wav: The reference audio waveform (float32)
        sr: Sample rate
        max_shift_semitones: Maximum allowed pitch shift in semitones
    
    Returns:
        Pitch-shifted waveform as float32
    """
    try:
        import pyrubberband as pyrb
        use_rubberband = True
    except ImportError:
        use_rubberband = False
        logger.warning("pyrubberband not found, using librosa fallback for pitch shift")

    generated_wav = np.asarray(generated_wav, dtype=np.float32).flatten()
    reference_wav = np.asarray(reference_wav, dtype=np.float32).flatten()

    # Get global F0 estimates
    f0_ref = librosa.yin(reference_wav, fmin=80, fmax=400, sr=sr)
    f0_gen = librosa.yin(generated_wav, fmin=80, fmax=400, sr=sr)

    # Use median of voiced frames
    f0_ref_median = np.nanmedian(f0_ref[f0_ref > 0])
    f0_gen_median = np.nanmedian(f0_gen[f0_gen > 0])

    if np.isnan(f0_ref_median) or np.isnan(f0_gen_median) or f0_gen_median == 0:
        logger.warning("Could not estimate F0, returning original")
        return generated_wav.astype(np.float32)

    # Calculate shift in semitones
    semitone_diff = 12 * np.log2(f0_ref_median / f0_gen_median)
    semitone_diff = np.clip(semitone_diff, -max_shift_semitones, max_shift_semitones)

    if abs(semitone_diff) < 0.1:
        return generated_wav.astype(np.float32)

    try:
        if use_rubberband:
            shifted = pyrb.pitch_shift(generated_wav, sr, semitone_diff)
        else:
            shifted = librosa.effects.pitch_shift(generated_wav, sr=sr, n_steps=semitone_diff)
        
        # Ensure same length
        if len(shifted) > len(generated_wav):
            shifted = shifted[:len(generated_wav)]
        else:
            shifted = np.pad(shifted, (0, len(generated_wav) - len(shifted)))
        
        # Normalize
        max_val = np.max(np.abs(shifted))
        if max_val > 0:
            shifted = shifted / max_val * 0.95
            
        return shifted.astype(np.float32)
    except Exception as e:
        logger.error(f"Simple pitch shift failed: {e}")
        return generated_wav.astype(np.float32)