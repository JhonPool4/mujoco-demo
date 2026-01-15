import gymnasium as gym
import mujoco_envs
import os
import numpy as np



render_kwargs = {'render_flag': True,
                  'render_mode' : 'window',
                  'viewer_width': 1500,
                  'viewer_height': 1000,           
                  'start_simulation_paused': True,
                  'plot_measurement': ['cartesian_space']
                  }
#create env
env = gym.make(
    'mujoco-v0',
    #model_path=os.path.join("mujoco_envs","xmls","arm", "myoarm.xml"),
    model_path = "./robotis_mujoco_menagerie/robotis_op3/op3.xml",
    **render_kwargs,
)

env = env.unwrapped

obs, _ = env.reset( seed=0,
                    **render_kwargs,
                    )

#while not terminated and not truncated:
while env.unwrapped.episode_steps < 1e4:
  action = np.zeros(env.unwrapped.nactuators)
  obs, reward, terminated, truncated, info = env.step(action)
  env.render()
  if env.unwrapped.episode_steps % int(1e3) == 0:
    print(f'steps: {env.unwrapped.episode_steps}')

env.close()
