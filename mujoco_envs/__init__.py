from gymnasium.envs.registration import register

register(
        id="mujoco-v0",
        entry_point="mujoco_envs.BasicEnv:BasicMujocoEnv",
        max_episode_steps=100_000,
        )

register(
  id="myoarm-v0",
  entry_point="mujoco_envs.BasicEnv:ReachArmEnv",
  max_episode_steps=100_000,
)

register(
  id="myoarm-v1",
  entry_point="mujoco_envs.BasicEnv:ReachExecutionNoiseArmEnv",
  max_episode_steps=100_000,
)

register(
  id="myoarm-v2",
  entry_point="mujoco_envs.BasicEnv:ReachStabArmEnv",
  max_episode_steps=100_000,
)


register(
  id="myoarm-v3",
  entry_point="mujoco_envs.BasicEnv:ReachStabExecutionNoiseArmEnv",
  max_episode_steps=100_000,
)

register(
  id="myoarm-v6",
  entry_point="mujoco_envs.BasicEnv:MuscleSynReachStabArmEnv",
  max_episode_steps=100_000,
)

register(
  id="myoarm-v7",
  entry_point="mujoco_envs.BasicEnv:MuscleSynReachStabExecutionNoiseArmEnv",
  max_episode_steps=100_000,
)

register(
  id="myoarm-v8",
  entry_point="mujoco_envs.BasicEnv:MuscleSynReachStabPropNoiseArmEnv",
  max_episode_steps=100_000,
)


register(
  id="myoarm-v9",
  entry_point="mujoco_envs.BasicEnv:MuscleSynReachStabPropNoiseKFilterArmEnv",
  max_episode_steps=100_000,
)



register(
  id="myoarm-v10",
  entry_point="mujoco_envs.BasicEnv:MuscleSynReachStabMuscleDisturbance",
  max_episode_steps=100_000,
)
