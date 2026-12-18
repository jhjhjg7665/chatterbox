"""
Rule 2: Emotional Momentum (Alignment)
=======================================
Splits text by punctuation and decays exaggeration/cfg_weight naturally 
chunk-by-chunk, mimicking human breath and emotional fade.
"""
import re
from typing import List, Tuple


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