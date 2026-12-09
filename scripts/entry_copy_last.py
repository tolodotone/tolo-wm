# Template entry for speedrun.py: repeats the last context frame.
import numpy as np

PARAMS = 0


def predict(context, actions):
    # context is uint8 (16, 72, 128, 3), one action dict per future frame
    return np.repeat(context[-1:], len(actions), axis=0)
