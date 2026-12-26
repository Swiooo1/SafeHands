"""GR00T GR1 embodiment-head adapter (2026-10-02, option A: the arm keeps the eef pose, the hand is aligned to the GR1 right-hand slots).
GR1 pretraining state/action concatenation order = left arm 7 | right arm 7 | left hand 6 | right hand 6; so that Revo2's 6 active DoF land in the GR1 right-hand slots (dims 20-25),
we use: left arm 7 (zeros) | right arm 9 (eef xyz + approach axis + palm row axis) | left hand 4 (zeros) | right hand 6. All-zero dims are skipped automatically by GR00T's min-max normalization.
GR1 right-hand order inferred from the pretraining statistics (first 4 dims have similar ranges = four fingers, last 2 = thumb): [index, middle, ring, pinky, thumb opposition, thumb flexion]."""
import numpy as np
S_HAND = [3, 5, 7, 9, 0, 1]        # hand11 (thumb meta, thumb prox, thumb dist, index prox, index dist, middle prox, middle dist, ring prox, ring dist, pinky prox, pinky dist) -> right hand 6
A_TO = [2, 3, 4, 5, 0, 1]          # our hand action (thumb meta, thumb, index, middle, ring, pinky) -> right hand 6
A_FROM = [4, 5, 0, 1, 2, 3]        # right hand 6 -> our hand action

def state_vec(eef9, hand11):
    """-> 26-dim GR1-layout state"""
    return np.concatenate([np.zeros(7, np.float32), np.asarray(eef9, np.float32), np.zeros(4, np.float32), np.asarray(hand11, np.float32)[S_HAND]])

def action_vec(arm9, hand6):
    return np.concatenate([np.zeros(7, np.float32), np.asarray(arm9, np.float32), np.zeros(4, np.float32), np.asarray(hand6, np.float32)[A_TO]])

def obs_to_gr1(obs):
    """Convert evaluator observations (state.eef_pos/axis/row/hand) to GR1 keys; other keys unchanged"""
    o = {k: v for k, v in obs.items() if not k.startswith('state.')}
    B = np.asarray(obs['state.eef_pos']).shape[0]
    o['state.left_arm'] = np.zeros((B, 7), np.float32)
    o['state.right_arm'] = np.concatenate([obs['state.eef_pos'], obs['state.eef_axis'], obs['state.eef_row']], -1).astype(np.float32)
    o['state.left_hand'] = np.zeros((B, 4), np.float32)
    o['state.right_hand'] = np.asarray(obs['state.hand'], np.float32)[:, S_HAND]
    return o

def act_from_gr1(act):
    """GR1-key actions -> action.arm (9) / action.hand (6)"""
    a = dict(act); a['action.arm'] = np.asarray(act['action.right_arm']); a['action.hand'] = np.asarray(act['action.right_hand'])[:, A_FROM]
    return a
