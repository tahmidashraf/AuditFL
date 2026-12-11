"""Byzantine update manipulations applied by malicious clients."""
import numpy as np
def apply_attack(name, honest_update, rng, scale=10.0):
    if name in ("none","label_flip"): return honest_update
    if name=="sign_flip":   return -scale*honest_update
    if name=="gaussian":    return honest_update + rng.standard_normal(honest_update.shape).astype(np.float32)*scale
    if name=="scaling":     return scale*honest_update          # same direction, large norm
    raise ValueError(name)
