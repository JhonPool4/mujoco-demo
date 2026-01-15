import mujoco
import glfw
import numpy as np
import yaml
import traceback
import time
from threading import Lock
import os 
from copy import deepcopy
import traceback
viewer_modes = ['offscreen', 'window']
from OpenGL.GL import glReadPixels, GL_RGB, GL_UNSIGNED_BYTE, glEnable, GL_FRAMEBUFFER_SRGB, GL_MULTISAMPLE
from PIL import Image

class Callbacks():
  """
  @info 
    - key_space: pause/resumen
    - key_t: trasparent
    - key_e: increse/reduce font size
    - key r: turn on/off label
    - key_s: save camera state
    
  """
  def __init__(self) -> None:
    
    self._button_left_pressed = False
    self._button_right_pressed = False
    self._last_mouse_pos_x = None
    self._last_mouse_pos_y = None
    self._paused = False
    self._transparent = False
    self._show_world_frame = False
    self._show_labels = True
    self._move_one_step_forward = False
    self._highlight_norm = False
    self._hide_decoretors = False
    self.scale = 0.001      # scale screen size to mouse resolution
    #self.joint_names = None
    self.joint_id = 0
    self.counter = 0
    self._control_dt = self.control_dt
    self._gui_lock = Lock()
    

  def _key_callback(self, window, key, scancode, action, mods):
    if action != glfw.RELEASE: # to consider only when the button is press
      pass
    elif key == glfw.KEY_ESCAPE:
      self.close()        # requires MujocoViewer()

    elif key == glfw.KEY_S:
      self.save_camera_configuration(save_name=self.save_name) # requires MujocoViewer()

    elif key == glfw.KEY_K:
      self._paused = not self._paused
    elif key== glfw.KEY_J:
      self.sim_hd.render_rate -= 5
      self.sim_hd.compute_render_paremeters()
      print(f"[{self.__class__.__name__}] render_rate: {self.sim_hd.render_rate} Hz")
    elif key== glfw.KEY_L:
      self.sim_hd.render_rate += 5
      self.sim_hd.compute_render_paremeters()
      print(f"[{self.__class__.__name__}] render_rate: {self.sim_hd.render_rate} Hz")
    
    elif key== glfw.KEY_Q:
      self._hide_decoretors = not self._hide_decoretors

    elif key == glfw.KEY_RIGHT and self._paused:
      self._move_one_step_forward = True

    elif key ==glfw.KEY_T:
      self._transparent = not self._transparent
      if self._transparent:
        self.model.geom_rgba[:, 3] *= 0.5
        self.model.site_rgba[:, 3] *= 0.5
      else:
        self.model.geom_rgba[:, 3] /= 0.5
        self.model.site_rgba[:, 3] /= 0.5
    
    elif key == glfw.KEY_F:
      self._show_world_frame = not self._show_world_frame
      self.vopt.frame = mujoco.mjtFrame.mjFRAME_CONTACT if self._show_world_frame else mujoco.mjtFrame.mjFRAME_NONE
    
    elif key == glfw.KEY_R:
      self._show_labels = not self._show_labels

    elif key == glfw.KEY_E:
      if (mods & glfw.MOD_SHIFT): # requires MujocoViewer()
        np.copyto(self.arrow_size, 1.1*self.arrow_size)
        print(f'[{self.__class__.__name__}] New arrow size: {self.arrow_size}')
      else:
        font_size = self.ctx.fontScale + 50
        if font_size > 300: font_size=50
        mujoco.mjr_changeFont(font_size, self.ctx)
        print(f'[{self.__class__.__name__}] New font size: {font_size}')

    elif key == glfw.KEY_H:
      self._highlight_norm = not self._highlight_norm

    #elif key == glfw.KEY_TAB:
    #  
    #  if (mods == glfw.MOD_ALT): # rotate camera
    #    self.counter += 1
    #    self.camera_pose(self.counter)
    #    glfw.NUM
    #  else: # change axes
    #    if (mods == glfw.MOD_SHIFT): self.joint_id -= 1        
    #    else: self.joint_id +=1
#
    #    if self.joint_id == len(self.joint_names): self.joint_id = 0
    #    if self.joint_id < 0: self.joint_id = len(self.joint_names) -1

    elif key == glfw.KEY_1:
      self.vopt.geomgroup[0] = not self.vopt.geomgroup[0]  # bones
    elif key == glfw.KEY_2:
      self.vopt.geomgroup[1] = not self.vopt.geomgroup[1]  # skin
    elif key == glfw.KEY_3:
      self.vopt.geomgroup[2] = not self.vopt.geomgroup[2]  # ?
    elif key == glfw.KEY_4:
      self.vopt.geomgroup[3] = not self.vopt.geomgroup[3]  # ?
    elif key == glfw.KEY_5:
      self.vopt.geomgroup[4] = not self.vopt.geomgroup[4]  # frames/senors?
    elif key == glfw.KEY_6:
      self.vopt.geomgroup[5] = not self.vopt.geomgroup[5]  # exo
      
    #elif key == glfw.KEY_1 or key == glfw.KEY_2 or key == glfw.KEY_3:
    #  self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    #  self.cam.trackbodyid = self.model.body('thorax').id
    #  self.cam.distance = 1.2
    #  
    #  if key == glfw.KEY_1:
    #    self.cam.azimuth = 45
    #  elif key == glfw.KEY_2:
    #    self.cam.azimuth = 135
    #  elif key == glfw.KEY_3:
    #    self.cam.azimuth = 180        

    #elif key == glfw.KEY_4 or key == glfw.KEY_5:
    #  # Define the rotation matrix for the z-axis
    #  angle = self.cam.azimuth
    #  rotz = np.array([[np.cos(angle), -np.sin(angle)],
    #                   [np.sin(angle),  np.cos(angle)]])
    #  
    #  if key == glfw.KEY_4: displacement = 0.1
    #  if key == glfw.KEY_5: displacement = -0.1
    #  self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    #  self.cam.lookat[:2] -= rotz @ np.array([displacement, 0])

    elif key == glfw.KEY_W:
      self.scn.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME ] = True 
  
  def _scroll_callback(self, window, x_offset, y_offset):
    """
    @info allow zoom in/out
    """
    with self._gui_lock:
      mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM,  0, -self.scale*y_offset, self.scn, self.cam)

  def _cursor_pos_callback(self, window, xpos, ypos):
    """
    @info move the viewpoint up/down when mouse_button_left.
          rotate the viewpoint left/right when mouse_button_right.
    @references:
      #1: https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjtmouse
        - mjtMouse: mouse actions
    """
    if not np.logical_or(self._button_left_pressed,
                         self._button_right_pressed): # it requires of mouse_button_callback
      return

    # compute displacement
    dx = xpos - self._last_mouse_pos_x
    dy = ypos - self._last_mouse_pos_y

    # move camera
    if self._button_left_pressed: # translation
      def rotation_matrix_y(theta):
          return np.array([
              [np.cos(theta), 0, np.sin(theta)],
              [0, 1, 0],
              [-np.sin(theta), 0, np.cos(theta)]
          ])

      def rotation_matrix_z(theta):
          return np.array([
              [np.cos(theta), -np.sin(theta), 0],
              [np.sin(theta), np.cos(theta), 0],
              [0, 0, 1]
          ])

      with self._gui_lock:
        # from window coordinates to world frame
        displacement = np.array([[0,0,1],[-1,0,0],[0,-1,0]]) @ np.array([self.scale*5*dx,self.scale*5*dy, 0])
        if glfw.PRESS == glfw.get_key(window, glfw.KEY_LEFT_CONTROL):
          displacement = rotation_matrix_y(np.pi/2) @ displacement # movement in orthogonal plane
        
        # new camera view
        self.cam.lookat += rotation_matrix_z(np.deg2rad(self.cam.azimuth)) @ displacement
        
        # old version
        #mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_MOVE_V,  0, self.scale*dy, self.scn, self.cam)
        #mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_MOVE_H,  self.scale*dx, 0, self.scn, self.cam)

    elif self._button_right_pressed: # rotation
      with self._gui_lock:
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,  0, self.scale*dy, self.scn, self.cam)
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ROTATE_H,  self.scale*dx, 0, self.scn, self.cam)

    # update last position
    self._last_mouse_pos_x = xpos
    self._last_mouse_pos_y = ypos

  def _mouse_button_callback(self, window, button, act, mods):
    """
    @info detect which mouse buttons are presed
    """
    self._button_left_pressed = (button == glfw.MOUSE_BUTTON_LEFT and act==glfw.PRESS)
    self._button_right_pressed = (button == glfw.MOUSE_BUTTON_RIGHT and act==glfw.PRESS)

    # get cursor position
    x,y = glfw.get_cursor_pos(window)
    self._last_mouse_pos_x = int(x)
    self._last_mouse_pos_y = int(y)

    # left click pressed + held down shift
    if self._button_left_pressed and (mods & glfw.MOD_SHIFT): # mods is a bit field
      aspectratio = float(self.sim_viewport.width/self.sim_viewport.height)
      relx = float(x/self.sim_viewport.width)
      rely = float((self.sim_viewport.height - y)/self.sim_viewport.height)

      selptn  = np.zeros((3,1), dtype=np.float64)  # the dtype is important! 
      geomid  = np.zeros((1,1), dtype=np.int32)    # the dtype is important!
      flexiod = np.zeros((1,1), dtype=np.int32)    # the dtype is important!
      skinid  = np.zeros((1,1), dtype=np.int32)    # the dtype is important!
      # selected geom
      body_id =  mujoco.mjv_select(self.model,
                                   self.data,
                                   self.vopt,
                                   aspectratio,
                                   relx,
                                   rely,
                                   self.scn,
                                   selptn,
                                   geomid,
                                   flexiod,
                                   skinid)
      
      if geomid != -1 and body_id != -1: 
        geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geomid)
        body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        #self.model.geom(geom_name).rgba = np.array([1,1,1,1])
        if geom_name != 'floor':
          self.attach_frame(obj_name=geom_name, obj_type=mujoco.mjtObj.mjOBJ_GEOM)
        
        #print(f'coor: {selptn}')
        #print(f'geom name: {geom_name}')
        #print(f'body name: {body_name}')
        #print(f'geom id: {geomid}')
        #print(f'body id: {body_id}')

        #if geom_name: print(f'geom pos #1: {self.data.geom(geom_name).xpos}')
        #print(f'geom pos #2: {self.data.geom_xpos[geomid]}')

        #if body_name: print(f'body pos #1: {self.data.body(body_name).xpos}')
        #print(f'body pos #2: {self.data.xpos[body_id]}')
        

import time
class SimulationMananger():
  """
  @info maximum rate is 100Hz
  """
  def __init__(self, render_rate, control_dt, approx_render_time):
    self.render_rate = render_rate
    self.control_dt = control_dt
    self.approx_render_time = approx_render_time
    self.compute_render_paremeters()

    # flags to control the states
    self.steps_done = False
    self.timer_running = False
    self.render_done = True
    # reference values
    self.step_counter = None
    self.render_ref_time = None
    self.global_ref_time = 0
    
  def compute_render_paremeters(self):
    update_every_ns = self.ms_to_ns(float(1000/self.render_rate))
    self.previous_render_time = self.ms_to_ns(self.approx_render_time)
    self.n_steps = int(update_every_ns/ self.ms_to_ns(self.control_dt))
    self.update_every_ns =self.n_steps*self.ms_to_ns(self.control_dt) # n_steps define the update time    
    
  def start(self):
    self.ref_time = self.get_time_ns()
    self.step_counter = 0
    self.timer_running = True
    self.render_done = False
  
  def get_time_ns(self):
    return time.perf_counter_ns()
  
  def ms_to_ns(self, val):
    return int(1e6*val)
  
  def ns_to_ms(self, val):
    return float(val/1e6)
  
  def sleep(self):
    if self.previous_render_time >= self.update_every_ns:
      #print(f'{self.__class__.__name__} Info: long render time (ms): {self.ns_to_ms(self.previous_render_time)}')
      self.previous_render_time = 0.8*self.update_every_ns #ns
    
    target_time = self.update_every_ns - self.previous_render_time
    
    # wait to meet the rate requirement
    while (self.get_time_ns() - self.ref_time <= target_time):
        pass
    self.render_ref_time = self.get_time_ns()
    self.timer_running = False
  
  def after_render(self):
    self.previous_render_time = self.get_time_ns() - self.render_ref_time
    self.render_done = True    
    #self.print_timer_rate()

  def print_timer_rate(self):
    dt_ms = round(self.ns_to_ms(self.get_time_ns() - self.global_ref_time),2)
    rate_hz = round(1000/dt_ms, 2)
    print(f'='*15)
    print(f'timer rate (ms): {dt_ms}')
    print(f'timer rate (hz): {rate_hz}')
    self.global_ref_time = self.get_time_ns()




class Label():
  def __init__(self, xmat, xpos, arrow_size, name) -> None:
    self.xmat = xmat      # pointer to object xmat, w.r.t. world frame
    self.xpos = xpos      # pointer to object xpos, w.r.t. world frame
    
    # pointer to self._markers
    self.label = name
    self.pos = np.array([0,0,0], dtype=np.float64) 
    self.arrow_size = arrow_size

  def update(self):
    p0 = np.array([0, 0, self.arrow_size[2]/2])
    # in-place update of pointer in self._markers
    np.copyto(self.pos, self.xmat @ p0 + self.xpos)


class Arrow():
  def __init__(self, xmat, xpos, arrow_mat, arrow_size, rgba, name=None):
    self.xmat = xmat      # pointer to object xmat, w.r.t. world frame or rotation axis
    self.xpos = xpos      # pointer to object xpos, w.r.t. world frame 
    
    self.arrow_mat = arrow_mat # rotation of each arrow to generate an standard 3D coordinate system
    
    # pointer to self._markers
    self.mat = (self.xmat @ self.arrow_mat).copy().astype(np.float64) \
                  if self.xmat.shape == (3,3) \
                  else self.axis_to_rotation_matrix(axis=self.xmat)
    self.pos = xpos.copy()
    self.arrow_size = arrow_size    # reference main class attribute
    self.rgba = rgba              
    self.name = name                # name of geom, site, joint
    
    # label geom
    if self.name:
      self.label = Label(xmat=self.mat,
                         xpos=xpos,
                         arrow_size=arrow_size,
                         name=name)

    
  def update(self, frame_mat=None):
    # 1: rotation axis  2: rotation matrix w.r.t to world frame
    if self.xmat.shape == (3,) :
      new_mat = self.axis_to_rotation_matrix(axis=self.xmat)
    else:
      # Post-multiplication: It applies the rotation around frame axis
      new_mat = frame_mat @ self.arrow_mat
    
    # in-place update of pointer in self._markers
    np.copyto(self.mat, new_mat)
    np.copyto(self.pos, self.xpos)
    
    if self.name:
      self.label.update()

  def axis_to_rotation_matrix(self, axis):
      """
      @info
        Compute the angle between the given 3D vector (axis) and axis z.
        Compute the orthogonal vector (axis).
        Compute the rotation matrix to align the z-axis to the input 3D vector
      """
      
      # Calculate the angles with respect to z-axis
      angle_z = np.arccos(axis[2])

      # orthogonal vector: z-axis & input axis
      v_orth = np.cross(np.array([0.0, 0.0, 1.0]), axis)

      # Compute the skew-symmetric matrix of the axis
      v_x, v_y, v_z = v_orth
      v_skew = np.array([
          [0, -v_z, v_y],
          [v_z, 0, -v_x],
          [-v_y, v_x, 0]
      ])
      
      # Compute the rotation matrix using the formula
      R = np.eye(3) + np.sin(angle_z) * v_skew + (1 - np.cos(angle_z)) * np.dot(v_skew, v_skew)
      
      approx_error = np.round(np.deg2rad(np.linalg.norm(np.dot(R[:,2],axis))),2)
      if approx_error > 5: 
        print(f'{__class__.__name__} Info: approximation error ({approx_error}) deg')
      return R


class Frame():
  def __init__(self, xpos, xmat, arrow_size, custom_mat):
    rotx = np.array([[ 1,  0,  0],[ 0,  0,  1],[ 0, -1,  0]])   # -np.pi/2
    roty = np.array([[ 0,  0,  1],[ 0,  1,  0],[-1,  0,  0]])   #  np.pi/2

    self.xmat = xmat      # pointer to object xmat, w.r.t. world frame
    self.xpos = xpos      # pointer to object xpos, w.r.t. world frame

    self.arrow_size = arrow_size    # reference main class attribute
    #self.R0 = xmat.copy()           # initial orientation w.r.t to world frame
    self.custom_mat = custom_mat    # custom frame orietation w.r.t world frame

    # xmat: pointer rotation matrix   
    # xpos: pointer cartesian
    self.arrow_z = Arrow(xmat=xmat,
                         xpos=xpos,
                         arrow_mat = np.eye(3),
                         arrow_size = self.arrow_size,
                         rgba=np.array([0., 0., 1., 1.]),
                         name='z')
  
    self.arrow_y = Arrow(xmat=xmat,
                         xpos=xpos,
                         arrow_mat = rotx,
                         arrow_size = self.arrow_size,
                         rgba=np.array([0., 1., 0., 1.]),
                         name='y')
    
    self.arrow_x = Arrow(xmat=xmat,
                         xpos=xpos,
                         arrow_mat= roty,
                         arrow_size = self.arrow_size,
                         rgba=np.array([1., 0., 0., 1.]),
                         name='x')    
    
    self.arrows = [self.arrow_z, self.arrow_y, self.arrow_x]

  def update(self):
    # self.frame_mat represents the orientation of the current frame w.r.t world frame.
    # Pre-multiplication: applies self.xmat to rotate (self.R0.T @ self.custom_mat) around the {0} frame
    
    # {0} world frame
    # {1} object frame
    # {2} init frame
    # {3} custom frame

    #self.frame_mat = self.xmat @ (self.R0.T @ self.custom_mat)
    self.frame_mat = self.xmat @ self.custom_mat
    for arrow in self.arrows: # update arrow pose
      arrow.update(self.frame_mat)


class MujocoDecorators():
  def __init__(self):

    self._markers = {}
    self._frames = {}
    self._arrows = {}
    self.arrow_size = 0.2*np.array([0.02, 0.02, 0.8])

  #=============================#
  # functions to add decorators 
  #=============================#
  def create_visual_marker(self, type, rgba, size=0.02, pos=np.zeros(3), mat=np.eye(3), label=''):
    """
    @info creates a visual decorator & keep the reference with the inputs
    @references 
      #1: https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjtgeom
        - available geom types
    """
    return {'type':type,
            'size':size if isinstance(size, np.ndarray) else np.array([size, size, size]),
            'pos':pos,
            'rgba':rgba,
            'mat':mat,
            'label':label,
            }

  def add_marker(self, marker, namespace):    
    """
    @info associate a namespace to the marker. 
    """
    if not namespace: namespace=f'default' 
    
    # group markers by namespaces
    if namespace in self._markers.keys():
      self._markers[namespace].append(marker)
    else:
      self._markers[namespace] = [marker]
      
    print(f'[MujocoViewer] Added decorator to {namespace}')
    
  def update_marker(self, key, new_value, namespace):
    """
    @info update an specific field of all the markers with the same namespace
    """
    try:
      for marker in self._markers[namespace]:
        marker[key] = new_value
        #print(f'Info: Updated {namespace}.{key} -> {new_value} ')
    
    except:
      raise Exception('There is not a goal marker.')

  def add_marker_to_scene(self, marker):
    """
    @add visual marker (decorators) that does not influence the physics simulation
    @refernce:
      #1: https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjtgeom
        - mjtGeom: available geom types
      #2: https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjvgeom
        - mjvGeom: visual description of a mujoco geom 
      #3: https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjtobjt
        - mjtObj: mujoco object types

    """
    new_geom = self.scn.geoms[self.scn.ngeom]
    # configuration for a decorator: type info
    new_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE # to modify
    new_geom.dataid = -1
    new_geom.objtype = mujoco.mjtObj.mjOBJ_SITE
    new_geom.objid = -1
    new_geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    #new_geom.matid = -1
    #new_geom.texid = -1
    #new_geom.texuniform = 0
    #new_geom.texcoord = 0
    #new_geom.segid = 0

    # configuration for a decorator: OpenGL info
    #new_geom.texrepeat[0] = 1
    #new_geom.texrepeat[1] = 1
    new_geom.size = np.ones(3) * 0.1  # to modify
    new_geom.pos = np.zeros(3)        # to modify
    new_geom.mat = np.ones(3)         # to modify
    new_geom.rgba = np.ones(4)        # to modify
    new_geom.emission = 0
    new_geom.specular = 0.1
    new_geom.shininess = 0.2
    new_geom.reflectance = 0.0
    new_geom.label = ''               # to modify

    for key, value in marker.items():
      if isinstance(value, (int, float, str, np.ndarray, mujoco._enums.mjtGeom)):
        setattr(new_geom, key, value)
      
    self.scn.ngeom += 1
    #print(f'ngeoms #2: {self.scn.ngeom}')

  def marker_exist(self, namespace):
    if namespace in self._markers.keys():
      return True
    else:
      return False
    
  def add_arrow(self, pos, rgba, size, mat, namespace='arrow', label=None, label_pos=None):
    """
    @info keep the reference to the input variables
    """
    self.add_marker(namespace=namespace,
                    marker=self.create_visual_marker( pos=pos,
                                                      mat=mat,
                                                      rgba=rgba,
                                                      size=size,
                                                      type=mujoco.mjtGeom.mjGEOM_ARROW))
    if label:
      self.add_marker(namespace=namespace,
                      marker=self.create_visual_marker( pos=label_pos,
                                                        label=label,
                                                        rgba=rgba,
                                                        type=mujoco.mjtGeom.mjGEOM_LABEL))    
  
  def add_frame(self, xpos, xmat, namespace='frame', custom_mat=np.eye(3)):
    # instanciate a frame with object pointers & keep reference
    self._frames[namespace] = Frame(xpos=xpos, xmat=xmat, arrow_size=self.arrow_size, custom_mat=custom_mat)
    # create markers for each arrow & keep the reference
    for arrow in self._frames[namespace].arrows:
      self.add_arrow(pos=arrow.pos,
                     mat=arrow.mat,
                     rgba=arrow.rgba,
                     size=arrow.arrow_size,
                     namespace=namespace,
                     label=arrow.name,
                     label_pos=arrow.label.pos)
    # create marker for the label
    self.add_marker(namespace=namespace,
                    marker=self.create_visual_marker(pos=self._frames[namespace].xpos,
                                                     size=2*self.arrow_size[0],
                                                     rgba=np.array([0.1, 0.1, 0.1, 1.]),
                                                     label=namespace,
                                                     type=mujoco.mjtGeom.mjGEOM_SPHERE
                                                     ))  
    
  def get_pose_pointers(self, obj_name, obj_type):
    """
    @ return pointers to the object pose
    """
    obj_id = mujoco.mj_name2id(self.model, obj_type, obj_name)

    if obj_type == mujoco.mjtObj.mjOBJ_BODY and obj_id>=0:
      pos = self.data.xpos[obj_id]
      rot_mat = self.data.xmat[obj_id]

    elif obj_type == mujoco.mjtObj.mjOBJ_GEOM and obj_id>=0:
      pos = self.data.geom_xpos[obj_id]
      rot_mat = self.data.geom_xmat[obj_id]
    
    elif obj_type == mujoco.mjtObj.mjOBJ_SITE and obj_id>=0:
      pos = self.data.site_xpos[obj_id]
      rot_mat = self.data.site_xmat[obj_id]

    elif obj_type == mujoco.mjtObj.mjOBJ_JOINT and obj_id>=0:
      pos = self.data.joint(obj_name).xanchor
      axis = self.data.joint(obj_name).xaxis
      return pos, axis # special case
    
    else:
      raise Exception(f'{obj_name, obj_type, obj_id}: Object type not available!')
    
    return pos, rot_mat.reshape((3,3))
      
  def attach_frame(self, obj_name, obj_type, custom_mat=np.eye(3)):
    try:
      if obj_name not in self._frames:
        xpos, xmat = self.get_pose_pointers(obj_name=obj_name, 
                                            obj_type=obj_type)
        
        self.add_frame( xpos=xpos,        # pointer to Cartesian position
                        xmat=xmat,        # pointer to Cartesian rotation
                        namespace=obj_name,
                        custom_mat=custom_mat)  # frame with custom orientation instead of default geom frame

        print(f'[{self.__class__.__name__}] Info: Frame attached to {obj_name}')
    
    except Exception as e:
      traceback.print_exc()
  

  def attach_axis(self, obj_name, obj_type):
    try:
      if obj_name not in self._arrows:
        xpos, xmat = self.get_pose_pointers(obj_name=obj_name, 
                                            obj_type=obj_type)    
        self._arrows[obj_name] = Arrow(xpos=xpos,          # pointer to Cartesian position
                                        xmat=xmat,          # pointer to Cartesian rotation
                                        arrow_mat=np.eye(3),
                                        arrow_size=self.arrow_size,
                                        rgba=np.array([.0,.8,.8, 1.]),
                                        name=obj_name)
        
        self.add_arrow(pos=self._arrows[obj_name].pos,
                        mat=self._arrows[obj_name].mat,
                        rgba=self._arrows[obj_name].rgba,
                        size=self._arrows[obj_name].arrow_size,
                        namespace=self._arrows[obj_name].name,
                        label=self._arrows[obj_name].name,
                        label_pos=self._arrows[obj_name].label.pos)      
        
        print(f'[{self.__class__.__name__}] Axis attached to {obj_name}')

    except Exception as e:
      traceback.print_exc()
    
class MujocoFigures():
  def __init__(self) -> None:
    
    self._figures = {} # namespace: Figure
    self.fig_width = None
    self.fig_height = None

  def default_figure_configuration(self):
    # default figure
    new_fig = mujoco.MjvFigure()
    # flags
    new_fig.flg_legend = 1
    new_fig.flg_ticklabel[:] = 1
    new_fig.flg_extend = 1
    # new_fig.flg_barplot = 0 # TODO understand 
    new_fig.flg_symmetric = 0
    #new_fig.flg_selection = 0  # TODO understand
    #new_fig.selection = 100  # TODO understand
    # style settings
    new_fig.linewidth = 1
    new_fig.gridwidth = 1
    new_fig.gridsize[0] = 6
    new_fig.gridsize[1] = 6
    new_fig.gridrgb = np.array([0.6,0.6,0.6]) 
    new_fig.figurergba = np.array([.1,.1,.1, 1])
    new_fig.panergba = np.array([.1,.1,.1, 1])
    new_fig.yformat = '%.2f'
    new_fig.xformat = '%.2f'
    new_fig.range[0] = np.array([0, 0.5])
    new_fig.range[1] = np.array([0, 0.5])

    # dynamic setting
    #new_fig.legendoffset = -10 TODO understand

    return new_fig

  def create_figure(self, data_namespace, is_cartesian=False, labels=None):
    """@info figure with three axis"""
    new_fig = self.default_figure_configuration()
    new_fig.title = data_namespace
    new_fig.xlabel = 'Time (s)'
    if is_cartesian:
      new_fig.linename[0] = 'x'
      new_fig.linename[1] = 'y'
      new_fig.linename[2] = 'z'
    elif labels:
      for id, name in enumerate(labels):
        new_fig.linename[id] = name

    # line data # MAXLINE = 100
    new_fig.linepnt[:] = 0  # how many points will have each line

    # to track figure by namespace
    self._figures[data_namespace] = new_fig

  def add_sensor2figure(self, sensor_name, ep_steps):
    # create default figure
    if sensor_name not in self._figures:
      self.create_figure(data_namespace=sensor_name,
                         is_cartesian=True)
    
    # get measurements in three axis & compute norm
    data = self.data.sensor(sensor_name).data.copy()
    data = np.insert(data, 3, np.linalg.norm(data))
    
    # update figure buffers
    for idx, value  in enumerate(data):
      if self._figures[sensor_name].linepnt[idx] < mujoco.mjMAXLINEPNT: # set maximum points per line
        self._figures[sensor_name].linedata[idx][2*self._figures[sensor_name].linepnt[idx]] =  0.001*self.control_dt*ep_steps # ms to s
        self._figures[sensor_name].linedata[idx][2*self._figures[sensor_name].linepnt[idx]+1] = value
        self._figures[sensor_name].linepnt[idx] += 1 # increase number of points in line
      else:
        pass
  
  def add_data2figure(self, namespace, data_dict, ep_steps):
    # create default figure
    if namespace not in self._figures:
      self.create_figure(data_namespace=namespace, 
                         labels=list(data_dict.keys()))
      
    # get measurements in three axis & compute norm
    #if 'jerk' in namespace:
    #  if 'articular' in namespace:
    #    val = list(data_dict.values())
    #    data_dict['norm'] = np.mean(np.power(val[-4:],2))
    #  else:
    #    data_dict['norm'] = np.mean(np.power(list(data_dict.values()),2))
    #else:
    #  data_dict['norm'] = np.linalg.norm(list(data_dict.values()))
    
    #data_dict['norm'] = np.linalg.norm(list(data_dict.values()))
    
    # update buffers  
    for idx, (key, value) in enumerate(data_dict.items()):
      if self._figures[namespace].linepnt[idx] < mujoco.mjMAXLINEPNT: # set maximum points per line
        self._figures[namespace].linedata[idx][2*self._figures[namespace].linepnt[idx]] = 0.001*self.control_dt*ep_steps # ms
        self._figures[namespace].linedata[idx][2*self._figures[namespace].linepnt[idx]+1] = value
        self._figures[namespace].linepnt[idx] += 1 # increase number of points in line

        #print(f'{key}: {value}')
      else:
        pass

  def print_last_point(self):
    for namespace in self._figures:
      print(f'{namespace}: {self._figures[namespace].linedata[3][2*(self._figures[namespace].linepnt[3]-1)+1]}')

  def reset_figure(self):
    self._figures = {}

class MujocoViewer(Callbacks, MujocoDecorators, MujocoFigures):
  def __init__(self,
               model,
               data,
               mode='window',
               title='mujoco_viewer',
               width=None,
               height=None,
               config_folder = None,
               save_name = None,
               load_name = None,
               render_rate = None,
               control_dt = None,
               **kwargs):
    
    self.model = model
    self.data = data
    self.mode = mode # offscreen, fullscreen, window
    self.title = title
    self.height = height
    self.width = width
    self.config_folder = config_folder if config_folder else './camera'
    self.save_name = save_name
    self.is_alive = True # true while running
    self.sim_hd = None
    self.control_dt = control_dt
    self.render_rate = render_rate
    self.fig_per_colum = 3 # to modify
    self.fig_cols_per_window = 4 # to modify

    # create/configure the new window & OpenGL context
    self.initialize()

    # mujoco types
    self.vopt = mujoco.MjvOption()
    self.cam = mujoco.MjvCamera()
    self.scn = mujoco.MjvScene(self.model, maxgeom=2000) # TODO modify maxgeom
    self.pert = mujoco.MjvPerturb()
    self.ctx = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)

    # maybe to reduce computational resources. TODO double check
    self.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    self.scn.flags[mujoco.mjtRndFlag.mjRND_WIREFRAME] = False
    self.scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
    self.scn.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = True
    self.scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = False
    self.scn.flags[mujoco.mjtRndFlag.mjRND_HAZE] = False
    self.scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = False
    self.scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = False
    self.scn.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = True

    # camera visualization
    self.vopt.frame = mujoco.mjtFrame.mjFRAME_CAMERA
    self.vopt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = False
    self.vopt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    self.vopt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
    
    # object visualization
    #self.vopt.label = mujoco.mjtLabel.mjLABEL_TENDON
    #self.vopt.label = mujoco.mjtLabel.mjLABEL_SITE
    #self.vopt.tendongroup[0] = True
    self.vopt.geomgroup[0] = True   # bones
    self.vopt.geomgroup[1] = False  # skin
    self.vopt.geomgroup[2] = True   # muscles
    self.vopt.geomgroup[3] = False
    self.vopt.geomgroup[4] = True   # sensors
    self.vopt.geomgroup[5] = True  # exo
    
    #self.vopt.geomgroup[2] = True # arm skin?
    self.vopt.tendongroup[5] = True
    self.vopt.sitegroup[5] = False

    #self.vopt.frame = mujoco.mjtFrame.mjFRAME_BODY
    #self.vopt.label = mujoco.mjtLabel.mjLABEL_CONTACTFORCE #[mujoco.mjtLabel.mjLABEL_BODY] = True
    #self.vopt.label = mujoco.mjtLabel.mjLABEL_CONTACTPOINT

    # load camera configuration
    if load_name: self.load_camera_configuration(path_to_file=os.path.join(self.config_folder, load_name))

    # screen in pixels
    self.framebuffer_width, self.framebuffer_height = glfw.get_framebuffer_size(self.window)    
    # create a viewport to update the simulation
    self.sim_viewport = mujoco.MjrRect(0,0, self.framebuffer_width, self.framebuffer_height)

    # add some calllbacks
    Callbacks.__init__(self)    
    glfw.set_key_callback(self.window, self._key_callback)
    glfw.set_scroll_callback(self.window, self._scroll_callback)
    glfw.set_mouse_button_callback(self.window, self._mouse_button_callback)
    glfw.set_cursor_pos_callback(self.window, self._cursor_pos_callback)    

    # control render rate
    if self.render_rate and self.control_dt and self.mode == 'window':
      self.sim_hd = SimulationMananger(render_rate=self.render_rate, # hz
                                       control_dt=self.control_dt,   # ms
                                       approx_render_time=10    # ms
                                       )
      
    # to add decorators
    MujocoDecorators.__init__(self)

    # to add figures
    MujocoFigures.__init__(self)

  #def camera_pose(self, idx):
  #  # left camera
  #  # propoerties of a "fixed camera" element
  #  self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING#mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODYCOM
  #  self.cam.fixedcamid = -1 #mujoco.mjtCamera.mjCAMERA_TRACKING
  #  self.cam.trackbodyid = self.model.body('thorax').id # TODO verify thorax id
  #  #self.cam.lookat = np.array(cam_config['lookat'])
  #  self.cam.distance = 1.2 #cam_config['distance']
  #  self.cam.azimuth = 45 * idx #cam_config['azimuth']
  #  #self.cam.elevation = cam_config['elevation']    
  #  print(f'{self.cam}')


  def load_camera_configuration(self, path_to_file):
    """
    @info load fixed camera configuration
    """
    try:
      with open(path_to_file, 'r') as f:
        cam_config = yaml.safe_load(f)
        # propoerties of a "fixed camera" element
        self.cam.type = cam_config['type']
        self.cam.fixedcamid = cam_config['fixedcamid']
        self.cam.lookat = np.array(cam_config['lookat'])
        self.cam.distance = cam_config['distance']
        self.cam.azimuth = cam_config['azimuth']
        self.cam.elevation = cam_config['elevation']
      
      print(f'[{self.__class__.__name__}] Loaded camera configuration: {path_to_file}')
        
    except Exception as e:
      traceback.print_tb(e.__traceback__)
      print(f'[{self.__class__.__name__}] Using default camera. Is the path "{path_to_file}" correct?')

  def save_camera_configuration(self, save_name):
    if not save_name: save_name ='new_config.yaml' 
    os.makedirs(self.config_folder, exist_ok=True)

    cam_config = {'type': self.cam.type,
                  'fixedcamid': self.cam.fixedcamid,
                  'lookat': self.cam.lookat.tolist(),
                  'distance': self.cam.distance,
                  'azimuth': self.cam.azimuth,
                  'elevation': self.cam.elevation}
    
    path_to_file = os.path.join(self.config_folder, save_name)
    with open(path_to_file, 'w') as f:
      yaml.dump(cam_config, f)
    print(f'[{self.__class__.__name__}] Saved camera configuration in: {path_to_file}')
                  
  def get_default_window_dimensions(self, width, height):
    screen = glfw.get_video_mode(glfw.get_primary_monitor())
    if not width:
      width = screen.size[0]
    if not height:
      height= screen.size[1]
    return width, height
  
  def initialize(self):
    # initilize glfw library
    glfw.init() 

    # verify screen mode
    if self.mode not in viewer_modes:
      raise NotImplementedError(f' {self.mode} is an available viewer mode!')
    
    # do not show window
    if self.mode == 'offscreen': 
      print(f'viewer mode: {self.mode}')
      glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
      glfw.window_hint(glfw.SRGB_CAPABLE, glfw.TRUE)
      glfw.window_hint(glfw.SAMPLES, 4)  # Enable 4x MSAA
      glfw.window_hint(glfw.RED_BITS, 8)
      glfw.window_hint(glfw.GREEN_BITS, 8)
      glfw.window_hint(glfw.BLUE_BITS, 8)
      glfw.window_hint(glfw.ALPHA_BITS, 8)
      glfw.window_hint(glfw.DEPTH_BITS, 24)
      #glEnable(GL_FRAMEBUFFER_SRGB)
      #glEnable(GL_MULTISAMPLE)

      self.frame_idx = 0    
    # dimensions of window
    self.width, self.height = self.get_default_window_dimensions(self.width, self.height)

    # create main window
    self.window = glfw.create_window(self.width, self.height, self.title, None, None)
    glfw.make_context_current(self.window)
    glfw.swap_interval(1) # number of screen updates to wait before swapping the buffer

  def close(self):
    self.is_alive = False
    glfw.set_window_should_close(self.window, glfw.TRUE)
    glfw.terminate() # clean and termiante the GLFW library

  def is_window_alive(self):
    if not self.is_alive:
      raise Exception('There is no GLFW window to render')

  def save_viewer_state(self):
    if hasattr(self, 'frame_idx'): self.frame_idx += 1
    if self.mode == 'offscreen' and self.frame_idx %2 == 0:
      save_viewer_path = os.path.join(os.getcwd(), 'camera', 'viewer')
      os.makedirs(save_viewer_path, exist_ok=True)
      frame_idx = int(self.frame_idx/2)
      path_to_file = os.path.join(save_viewer_path, f'frame_{frame_idx:04d}.png')

      width, height = glfw.get_framebuffer_size(self.window) 
      #gl_pixels = glfw.get_framebuffer_size(self.window)
      
      # Read pixel data from OpenGL buffer
      pixels = glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE)
      image = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
      
      # Flip vertically because OpenGL origin is bottom-left
      image = np.flipud(image)

      Image.fromarray(image).save(path_to_file)
      print(f'path: {path_to_file}')
      
    
  
  def render(self):

    self.is_window_alive()
    # create a viewport for the simulation
    sim_width, sim_height = glfw.get_framebuffer_size(self.window) 
    self.sim_viewport = mujoco.MjrRect(0,0, sim_width, sim_height)
    # update the simulation viewport to consider figures
    if self.fig_width and self._figures:
      self.sim_viewport.left = self.fig_width
      self.sim_viewport.width -= self.fig_width
    
    def update():
      # update window
      with self._gui_lock:
        # update scene
        mujoco.mjv_updateScene(self.model, self.data, self.vopt, self.pert,
                              self.cam, mujoco.mjtCatBit.mjCAT_ALL.value, self.scn)

        # add decorators: markers
        self.before_render()

        # render
        mujoco.mjr_render(self.sim_viewport, self.scn, self.ctx)
        
        # tmp
        self.save_viewer_state()

        # add overlays: figures
        self.after_render()

        # udpate buffer
        glfw.swap_buffers(self.window)
    
      glfw.poll_events() # update state of the window: keyboard and mouse inputs
      

    if self._paused:
      while self._paused:
        self.is_window_alive()
        update()
        if self._move_one_step_forward:
          self._move_one_step_forward = False
          break
    else: # continious render
      if self.sim_hd:
        # simulation time approx real time
        if not self.sim_hd.timer_running and self.sim_hd.render_done:
          self.sim_hd.start()
        
        elif self.sim_hd.timer_running and not self.sim_hd.steps_done:
          if self.sim_hd.step_counter  == self.sim_hd.n_steps: 
            self.sim_hd.steps_done = True
          else:
            self.sim_hd.step_counter += 1

        elif self.sim_hd.steps_done:  
          self.sim_hd.sleep()
          update() 
          # approx render time
          self.sim_hd.after_render()
      else:
        # simulation time != real time
        update() 

  def before_render(self):
    tmp_markers = deepcopy(self._markers)
    #tmp_black_list = [name for name in self.joint_names if name!=self.joint_names[self.joint_id]]
    tmp_black_list = []
    if not self._hide_decoretors:
      tmp_black_list = ['hand_xsens', 'goal_area_frame', 'goals', 'goal_area']
    # to add markers
    for namespace, marker_list in tmp_markers.items():
      # to update frames & arrows pose
      if namespace in self._frames: 
        self._frames[namespace].update()
      if namespace in self._arrows:
        self._arrows[namespace].update()

      for marker in marker_list:
        if self._transparent and namespace not in self._frames: marker['rgba'][3] *= 0.5 
        if not self._show_labels: marker['label'] = ''
        
        if namespace not in tmp_black_list:
          self.add_marker_to_scene(marker)
    
    # clean
    tmp_markers.clear()


  def after_render(self):
    # to add figures
    tmp_figures = deepcopy(self._figures)
    if len(tmp_figures) > 0:
      self.figure_general(tmp_figures)
    #if len(tmp_figures) == 4:
    #  self.figure_2x2(figures=tmp_figures)
    #elif len(tmp_figures) == 1:
    #  self.figure_1x1(figures=tmp_figures) 
    
    # clean
    tmp_figures.clear()
    
  # figure modes
  def figure_general(self, figures):
    # It uses the 1/fourth of the viewer for plots
    # Figures start on left and botton
    # create a viewport for the simulation
    
    window_width, window_height = glfw.get_framebuffer_size(self.window)     
    # consider the number of figures
    n_figures = len(figures)
    n_rows = n_figures if n_figures<=self.fig_per_colum else self.fig_per_colum
    n_cols = 1 if n_figures<=self.fig_per_colum else n_figures % self.fig_per_colum + 1
    # space (w,h) for the figures
    figs_width = int(window_width/self.fig_cols_per_window * n_cols)
    figs_height = int(window_height)    
    # default viewport for each figure
    fig_width = int(figs_width/n_cols)
    fig_height = int(figs_height/n_rows)
    # create viewport for each figure
    fig_viewport = mujoco.MjrRect(0,0, fig_width, fig_height)
    
    # render figure
    for idx, fig in enumerate(figures.values()):
      fig.linewidth=3
      if hasattr(self, 'rgb_list'):
        for rgb in self.rgb_list:
          fig.linergb[rgb[0]] = rgb[1:]
      #    #fig.linewidth = 3
      #    fig.linergb[4] = np.array([1, 1,1])
      ## highlight last line
      #last_line = min(np.where(fig.linename == b'')[0])
      #if self._highlight_norm:
      #  fig.highlightid = last_line
      #  fig.linename[last_line] = 'norm'
      #else:
      #  fig.highlightid = self.joint_id
      #  fig.linepnt[last_line] = 0
      
      ## update viewport of current figure
      i = idx % n_rows
      j = idx // n_rows
      fig_viewport.left = int(fig_width*j)
      fig_viewport.bottom = int(fig_height*i)

      mujoco.mjr_figure(fig_viewport, fig, self.ctx)

