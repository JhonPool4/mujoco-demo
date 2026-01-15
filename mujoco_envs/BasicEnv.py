import mujoco
import numpy as np
import contextlib
import gymnasium as gym

global_info = {}

class BasicMujocoEnv(gym.Env):
  """
  @info general python class to simulate a mujoco model
  """
  def __init__(self, model_path=None, render_flag=False, **kwargs):
    self.model = mujoco.MjModel.from_xml_path(model_path) # load mujoco model
    self.data  = mujoco.MjData(self.model) # create simulation data
    self.render_flag = render_flag # render?
    self.njoints = self.model.nq # number of joints
    self.nactuators = self.model.nu # number of actuators

    self.episode_steps = 0 
    self.viewer = None

    # simulation frames
    self.world_frame = self.model.body_pos[0,:]    
    self.model_frame = self.model.body_pos[1,:]    

    self.state_names_initialization() # Important for measurements

    self.action_space = self._set_action_space()
    self.observation_space = self._set_observation_space(np.zeros(5))

    self.default_simulation_setup()
    
    
  def _set_action_space(self):
      bounds = self.model.actuator_ctrlrange.copy()
      low, high = bounds.T
      return gym.spaces.Box(low=np.float32(low), high=np.float32(high))
  def _set_observation_space(self, obs):
      return np.zeros(5)
  def state_names_initialization(self):
    # joint names
    self.joint_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, id) for id in range(self.model.nq)]
    # body names
    self.body_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, id) for id in range(self.model.nbody)]
    # actuator names
    self.actuator_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, id) for id in range(self.nactuators)]
          
    

  #=======================#
  # MuJoCo basic functions 
  #=======================#
  def default_simulation_setup(self):
    # default simulation setup: TODO load from configuration file
    self.sim_time = 5.0                               # simulation time (seconds)
    self.sim_dt = 0.002                               # physics simulation step (seconds)
    self.control_dt = 0.01                            # control time (seconds)
    
    self.model.opt.timestep = self.sim_dt             # seconds
    self.control_steps = int(self.control_dt/self.sim_dt) # for fast simulation-training
    self.max_episode_steps = int(self.sim_time/self.control_dt)
    
  def reset_model(self, init_qpos, init_qvel):
    """
    @info reset the simulation to default configuration in the .xml file
    """
    # reset model
    mujoco.mj_resetData(self.model, self.data)
    # set initial joint configuration
    np.copyto(self.data.qpos, init_qpos)
    np.copyto(self.data.qvel, init_qvel)
    
    # Disable actuation because during reset there is not meaninful control commands.
    with self.disable('actuation'):
      mujoco.mj_forward(self.model, self.data) 

  @contextlib.contextmanager
  def disable(self, flag):
    """
    @info to not consider ctrl commands during reset. Same as dm_control_suite
    """
    old_bitmask = self.model.opt.disableflags
    new_bitmask = old_bitmask   

    field_name = "mjDSBL_" + flag.upper()
    flag = getattr(mujoco.mjtDisableBit, field_name)
    
    new_bitmask |= flag.value
    self.model.opt.disableflags = new_bitmask         
    try:
      yield
    finally:
      self.model.opt.disableflags = old_bitmask


  def reset_initial_conditions(self):
    # Freejoints allow free movement in 3D space. It means translate and rotate without constraints
    # These joints add:
    #   - 7 values to qpos vector (3 for position and 4 for rotation)
    #   - 6 values to qvel vector (3 for linear velocity and 3 for angular velocity).    
    n_freejoints = sum([1 for jnt_type in self.model.jnt_type if jnt_type == mujoco.mjtJoint.mjJNT_FREE])
    
    init_qpos = np.zeros(self.njoints)
    init_qvel = np.zeros(self.njoints-n_freejoints)
  
    return init_qpos, init_qvel
      
  def reset_simulation(self, **kwargs): # requires load_configuration_file()
    """
    @info set initial joint configuration (only elbow)
    """
    if 'init_qpos' in kwargs and 'init_qvel' in kwargs:
      init_qpos = kwargs['init_qpos']
      init_qvel = kwargs['init_qvel']      
    else:
      init_qpos, init_qvel = self.reset_initial_conditions()
    
    self.episode_steps = 0
    self.reset_model(init_qpos=init_qpos, init_qvel=init_qvel) # reset MuJoCo model        
    
  def step_model(self,
                 ctrl_cmd=None, 
                 control_steps=1):
    """
    @references
      #1 https://mujoco.readthedocs.io/en/latest/computation.html#forward-dynamics  
        - describes how works the forward method
      #2 : https://github.com/deepmind/mujoco/issues/430
        - explain why use mj_step2 and mj_step1 instead of mj_step 

    @ctrl_cmd          neuro-stimulation signal
    @control_steps     to repeat the same ctrl singal
    """
    # update timestep
    self.episode_steps += 1
    
    # copy control command
    if ctrl_cmd is not None: np.copyto(self.data.ctrl, ctrl_cmd)

    # forward dynamics
    mujoco.mj_step2(self.model, self.data) # compute forces, torques and qacc
    if control_steps > 1: 
      mujoco.mj_step(self.model, self.data, control_steps-1) # step1 + step2
    mujoco.mj_step1(self.model, self.data) # update pos, vel based on last qacc
    

  #===================#
  # RL basic functions 
  #===================#
  def get_obs(self):
    #raise NotImplementedError("get_obs() not implemented")
    return np.zeros(5)
  
  def get_reward(self):
    #raise NotImplementedError("get_reward() not implemented")    
    return 0, {}
  
  def is_terminal_condition(self):
    #raise NotImplementedError("is_terminal_condition() not implemented")
    return False
  
  def is_truncation_condition(self):
    #raise NotImplementedError("is_truncation_condition() not implemented")
    return False
  
  def reset(self, *args, **kwargs):
    self.episode_steps = 0
    self.reset_simulation()
    return self.get_obs(), {}
  
  def step(self, action):
    self.step_model(ctrl_cmd=action,
                    control_steps=self.control_steps)
    obs = self.get_obs()
    reward, info = self.get_reward()
    terminated = self.is_terminal_condition()
    truncated = self.is_truncation_condition()
    return obs, reward, terminated, truncated, info
  
    
  def _set_action_space(self):
    bounds = self.model.actuator_ctrlrange.copy()
    low, high = bounds.T
    action_space = gym.spaces.Box(low=np.float32(low), high=np.float32(high))
    return action_space

  def _set_observation_space(self, obs):
    low = np.full(obs.shape, -np.inf, dtype=np.float32)
    high = np.full(obs.shape, np.inf, dtype=np.float32)
    space = gym.spaces.Box(low, high, dtype=np.float32)
    return space

  def create_mujoco_viewer(self, **kwargs):
    if self.render_flag and not self.viewer:
      from mujoco_viewer import MujocoViewer
      self.viewer = MujocoViewer( model=self.model, 
                                  data=self.data,
                                  control_dt=self.control_dt*1000, # ms
                                  render_rate = 50, # Hz
                                  **kwargs
                                  ) 
      self.viewer._paused = kwargs.get('paused', False)

      # viewer: add frames      
      self.viewer.attach_frame( obj_name='world',
                                obj_type=mujoco.mjtObj.mjOBJ_BODY)
      
      #self.viewer.joint_names = self.joint_names
      
  def render(self, *args, **kwargs):
    """
    @info simple render using glfw
    """
    if self.viewer:
      self.viewer.render()
    
    if not self.viewer and self.render_flag:
      # create viewer
      self.create_mujoco_viewer(*args, **kwargs)
      self.viewer.render()

  def close(self):
    if self.viewer:
      self.viewer.close()
      self.viewer = None


