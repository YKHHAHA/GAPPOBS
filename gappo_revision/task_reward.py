"""Task reward timing; native agent learning and exploration stay unchanged."""
from .common import reward_to_unit


def transition_reward(reward, done, info, total_initial_load, physics, reward_unit, reward_mode):
    native_unit = 'fraction_initial_load' if physics == 'ac' else 'mw'
    if reward_mode == 'dense':
        return reward_to_unit(reward, total_initial_load, native_unit, reward_unit)
    if reward_mode == 'terminal':
        return reward_to_unit(float(info['loss_mw']) if done else 0.,
                              total_initial_load, 'mw', reward_unit)
    raise ValueError('reward_mode must be dense or terminal')
