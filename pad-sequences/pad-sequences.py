import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code here
    
    # Step 1: Find target length
    if max_len is None:
        target_len = max((len(seq) for seq in seqs),default=0)
    else:
        target_len = max_len
            # Step 2: Store the final sequences
    result = []
# Step 3: Process each sequence
    for seq in seqs:

        # Step 4: Truncate if sequence is longer
        seq = seq[:target_len]

        # Step 5: Calculate padding count
        padding_count = target_len - len(seq)

        # Step 6: Add padding
        padded_seq = seq + [pad_value] * padding_count

        # Step 7: Store the result
        result.append(padded_seq)

    # Step 8: Convert to NumPy array
    return np.array(result, dtype=int).reshape(len(seqs), target_len)
    pass