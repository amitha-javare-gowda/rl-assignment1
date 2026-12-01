"""Pong-v5 helpers: the handout's preprocessing, frame differences, env factory."""
import ale_py
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)
ENV_ID = "ALE/Pong-v5"
ACTIONS = (2, 3)  # policy output 1 -> RIGHT (2), 0 -> LEFT (3)


def preprocess(image):
    """ prepro 210x160x3 uint8 frame into 6400 (80x80) 2D float array (handout, verbatim) """
    image = image[35:195]  # crop
    image = image[::2, ::2, 0]  # downsample by factor of 2
    image[image == 144] = 0  # erase background (background type 1)
    image[image == 109] = 0  # erase background (background type 2)
    image[image != 0] = 1  # everything else (paddles, ball) just set to 1
    return np.reshape(image.astype(np.float32).ravel(), [80, 80])


class FrameDiff:
    """Policy input = current preprocessed frame minus the previous one.

    A single frame does not show which way the ball moves; the difference does.
    Edge case: on the first step of every episode there is no previous frame, so
    the input is all zeros (not the raw frame, which would look like a huge jump).
    Values are in {-1, 0, 1}, so they are stored as int8 to keep long episodes small.
    """

    def __init__(self):
        self.prev = None

    def reset(self, frame):
        self.prev = preprocess(frame).ravel()
        return np.zeros(6400, dtype=np.int8)

    def step(self, frame):
        cur = preprocess(frame).ravel()
        d = (cur - self.prev).astype(np.int8)
        self.prev = cur
        return d


def make_env(**kw):
    return gym.make(ENV_ID, **kw)
