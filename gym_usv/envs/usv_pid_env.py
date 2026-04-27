"""
@author: Alejandro Gonzalez 

Environment of an Unmanned Surface Vehicle with
PID Controller to train guidance laws on the 
OpenAI Gym library.
"""

import gymnasium as gym
from gymnasium import error, spaces, utils
from gymnasium.utils import seeding
import numpy as np

class UsvPidEnv(gym.Env):
    # 必须声明支持的 render_modes 且不能包含点
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 60}

    def __init__(self, render_mode=None): # 添加参数
        super().__init__()
        self.render_mode = render_mode
        self.screen = None  # 用于 pygame 窗口
        self.clock = None   # 用于控制帧率
        

        self.integral_step = 0.01
        self.min_speed = 0.3
        self.X_u_dot = -2.25
        self.Y_v_dot = -23.13
        self.Y_r_dot = -1.31
        self.N_v_dot = -16.41
        self.N_r_dot = -2.79
        self.Xuu = 0
        self.Yvv = -99.99
        self.Yvr = -5.49
        self.Yrv = -5.49
        self.Yrr = -8.8
        self.Nvv = -5.49
        self.Nvr = -8.8
        self.Nrv = -8.8
        self.Nrr = -3.49
        self.m = 30
        self.Iz = 4.1
        self.B = 0.41
        self.c = 0.78

        self.kp_u = 1.1
        self.ki_u = 0.2
        self.kd_u = 0.1
        self.kp_psi = 0.8
        self.kd_psi = 3

        self.k_ak = 5.72
        self.k_ye = 0.5
        self.sigma_ye = 1.

        self.state = None
        self.velocity = None
        self.position = None
        self.aux_vars = None
        self.last = None
        self.target = None

        self.max_y = 10
        self.min_y = -10
        self.max_x = 30
        self.min_x = -10

        self.viewer = None

        self.min_action = -np.pi/2
        self.max_action = np.pi/2

        self.c_action = 1. / np.power((self.max_action/2-self.min_action/2)/self.integral_step, 2)
        self.w_action = 0.2

        self.min_uv = -1.5
        self.max_uv = 1.5
        self.min_r = -1.
        self.max_r = 1.
        self.min_ye = -10
        self.max_ye = 10
        self.min_psi_ak = -np.pi
        self.max_psi_ak = np.pi

        self.low_state = np.array([self.min_uv, self.min_uv, self.min_r, self.min_ye, self.min_psi_ak, self.min_action], dtype=np.float32)
        self.high_state = np.array([self.max_uv, self.max_uv, self.max_r, self.max_ye, self.max_psi_ak, self.max_action], dtype=np.float32)

        self.action_space = spaces.Box(low=self.min_action, high=self.max_action,
                                       shape=(1,), dtype=np.float32)

        self.observation_space = spaces.Box(low=self.low_state, high=self.high_state,
                                            dtype=np.float32)

    # 直线===============================================
    # def step(self, action):
    #     if isinstance(action, (np.ndarray, list)):
    #         action = float(action[0]) 
    
    #     state = self.state
    #     velocity = self.velocity
    #     position = self.position
    #     aux_vars = self.aux_vars
    #     last = self.last
    #     target = self.target

    #     u, v_ak, r_ak, ye, psi_ak, action_last = state
    #     u, v, r = velocity
    #     x, y, psi = position
    #     e_u_int, Ka_u, Ka_psi = aux_vars
    #     x_dot_last, y_dot_last, psi_dot_last, u_dot_last, v_dot_last, r_dot_last, e_u_last, Ka_dot_u_last, Ka_dot_psi_last = last
    #     x_0, y_0, desired_speed, ak, x_d, y_d = target

    #     eta = np.array([x, y, psi])
    #     upsilon = np.array([u, v, r])
    #     eta_dot_last = np.array([x_dot_last, y_dot_last, psi_dot_last])
    #     upsilon_dot_last = np.array([u_dot_last, v_dot_last, r_dot_last])

    #     action_dot = (action - action_last)/self.integral_step
    #     action_last = action

    #     psi_d = action + ak
    #     psi_d = np.where(np.greater(np.abs(psi_d), np.pi), (np.sign(psi_d))*(np.abs(psi_d)-2*np.pi), psi_d)

    #     Xu = -25
    #     Xuu = 0
    #     if(abs(upsilon[0]) > 1.2):
    #         Xu = 64.55
    #         Xuu = -70.92

    #     Yv = 0.5*(-40*1000*abs(upsilon[1])) * \
    #         (1.1+0.0045*(1.01/0.09) - 0.1*(0.27/0.09)+0.016*(np.power((0.27/0.09), 2)))
    #     Yr = 6*(-3.141592*1000) * \
    #         np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01
    #     Nv = 0.06*(-3.141592*1000) * \
    #         np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01
    #     Nr = 0.02*(-3.141592*1000) * \
    #         np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01*1.01

    #     g_u = 1 / (self.m - self.X_u_dot)
    #     g_psi = 1 / (self.Iz - self.N_r_dot)

    #     f_u = (((self.m - self.Y_v_dot)*upsilon[1]*upsilon[2] + (Xuu*np.abs(upsilon[0]) + Xu*upsilon[0])) / (self.m - self.X_u_dot))
    #     f_psi = (((-self.X_u_dot + self.Y_v_dot)*upsilon[0]*upsilon[1] + (Nr * upsilon[2])) / (self.Iz - self.N_r_dot))

    #     e_psi = psi_d - eta[2]
    #     e_psi = np.where(np.greater(np.abs(e_psi), np.pi), (np.sign(e_psi))*(np.abs(e_psi)-2*np.pi), e_psi)
    #     e_psi_dot = 0 - upsilon[2]

    #     abs_e_psi = np.abs(e_psi)

    #     u_psi = 1/(1 + np.exp(10*(abs_e_psi*(2/np.pi) - 0.5)))

    #     u_d_high = (desired_speed - self.min_speed)*u_psi + self.min_speed
    #     u_d = u_d_high

    #     e_u = u_d - upsilon[0]
    #     e_u_int = self.integral_step*(e_u + e_u_last)/2 + e_u_int
    #     e_u_dot = (e_u - e_u_last) / self.integral_step

    #     ua_u = (self.kp_u * e_u) + (self.ki_u * e_u_int) + (self.kd_u * e_u_dot)
    #     ua_psi = (self.kp_psi * e_psi) + (self.kd_psi * e_psi_dot)

    #     Tx = (-f_u + ua_u) / g_u
    #     Tz = (-f_psi + ua_psi) / g_psi

    #     Tport = (Tx / 2) + (Tz / self.B)
    #     Tstbd = (Tx / (2*self.c)) - (Tz / (self.B*self.c))

    #     Tport = np.where(np.greater(Tport, 36.5), 36.5, Tport)
    #     Tport = np.where(np.less(Tport, -30), -30, Tport)
    #     Tstbd = np.where(np.greater(Tstbd, 36.5), 36.5, Tstbd)
    #     Tstbd = np.where(np.less(Tstbd, -30), -30, Tstbd)

    #     M = np.array([[self.m - self.X_u_dot, 0, 0],
    #                   [0, self.m - self.Y_v_dot, 0 - self.Y_r_dot],
    #                   [0, 0 - self.N_v_dot, self.Iz - self.N_r_dot]])

    #     Tport = float(np.squeeze(Tport))
    #     Tstbd = float(np.squeeze(Tstbd))
    #     T = np.array([Tport + self.c*Tstbd, 0, 0.5*self.B*(Tport - self.c*Tstbd)])

    #     CRB = np.array([[0, 0, 0 - self.m * upsilon[1]],
    #                     [0, 0, self.m * upsilon[0]],
    #                     [self.m * upsilon[1], 0 - self.m * upsilon[0], 0]])
        
    #     CA = np.array([[0, 0, 2 * ((self.Y_v_dot*upsilon[1]) + ((self.Y_r_dot + self.N_v_dot)/2) * upsilon[2])],
    #                    [0, 0, 0 - self.X_u_dot * self.m * upsilon[0]],
    #                    [2*(((0 - self.Y_v_dot) * upsilon[1]) - ((self.Y_r_dot+self.N_v_dot)/2) * upsilon[2]), self.X_u_dot * self.m * upsilon[0], 0]])

    #     C = CRB + CA

    #     Dl = np.array([[0 - Xu, 0, 0],
    #                    [0, 0 - Yv, 0 - Yr],
    #                    [0, 0 - Nv, 0 - Nr]])

    #     Dn = np.array([[Xuu * abs(upsilon[0]), 0, 0],
    #                    [0, self.Yvv * abs(upsilon[1]) + self.Yvr * abs(upsilon[2]), self.Yrv *
    #                     abs(upsilon[1]) + self.Yrr * abs(upsilon[2])],
    #                    [0, self.Nvv * abs(upsilon[1]) + self.Nvr * abs(upsilon[2]), self.Nrv * abs(upsilon[1]) + self.Nrr * abs(upsilon[2])]])

    #     D = Dl - Dn

    #     upsilon_dot = np.matmul(np.linalg.inv(
    #         M), (T - np.matmul(C, upsilon) - np.matmul(D, upsilon)))
    #     upsilon = (self.integral_step) * (upsilon_dot +
    #                                            upsilon_dot_last)/2 + upsilon  # integral
    #     upsilon_dot_last = upsilon_dot

    #     J = np.array([[np.cos(eta[2]), -np.sin(eta[2]), 0],
    #                   [np.sin(eta[2]), np.cos(eta[2]), 0],
    #                   [0, 0, 1]])

    #     eta_dot = np.matmul(J, upsilon)  # transformation into local reference frame
    #     eta = (self.integral_step)*(eta_dot+eta_dot_last)/2 + eta  # integral
    #     eta_dot_last = eta_dot

    #     psi = eta[2]
    #     psi = np.where(np.greater(np.abs(psi), np.pi), (np.sign(psi))*(np.abs(psi)-2*np.pi), psi)

    #     psi_ak = psi - ak
    #     psi_ak = np.where(np.greater(np.abs(psi_ak), np.pi), (np.sign(psi_ak))*(np.abs(psi_ak)-2*np.pi), psi_ak)

    #     ye = -(eta[0] - x_0)*np.math.sin(ak) + (eta[1] - y_0)*np.math.cos(ak)
    #     ye_abs = np.abs(ye)

    #     reward = self.compute_reward(ye_abs, psi_ak, action_dot)

    #     u_ak, v_ak = self.body_to_path(upsilon[0], upsilon[1], psi_ak)

    #     if ye_abs > self.max_ye or eta[0] < self.min_x:
    #         done = True
    #         reward = -1
    #     else:
    #         done = False

    #     self.state = np.array([upsilon[0], v_ak, upsilon[2], ye, psi_ak, action_last])
    #     self.velocity = np.array([upsilon[0], upsilon[1], upsilon[2]])
    #     self.position = np.array([eta[0], eta[1], psi])
    #     self.aux_vars = np.array([e_u_int, Ka_u, Ka_psi])
    #     self.last = np.array([eta_dot_last[0], eta_dot_last[1], eta_dot_last[2], upsilon_dot_last[0], upsilon_dot_last[1], upsilon_dot_last[2], e_u_last, Ka_dot_u_last, Ka_dot_psi_last])

    #     state = self.state.reshape(self.observation_space.shape[0])
    #     state = self.state.astype(np.float32)
    #     # return state, reward, done, {}return state, reward, done, False, {}return self.state, float(reward), done, False, {}
    #     self.state = np.array([
    #         float(upsilon[0]), 
    #         float(v_ak), 
    #         float(upsilon[2]), 
    #         float(ye), 
    #         float(psi_ak), 
    #         float(action_last)
    #     ], dtype=np.float32) # 强制指定 float32 解决之前的 Warning
    #     return self.state, float(reward), done, False, {}

    # 直线 ============================
    # def reset(self, seed=None, options=None):
    #     # 必须调用 super().reset(seed=seed) 来处理随机种子
    #     super().reset(seed=seed)

    #     x = np.random.uniform(low=-2.5, high=2.5)
    #     y = np.random.uniform(low=-2.5, high=2.5)
    #     psi = np.random.uniform(low=-np.pi, high=np.pi)
    #     eta = np.array([x, y])
    #     upsilon = np.array([0.,0.,0.])
    #     eta_dot_last = np.array([0.,0.,0.])
    #     upsilon_dot_last = np.array([0.,0.,0.])
    #     e_u_int = 0.
    #     Ka_u = 0.
    #     Ka_psi = 0.
    #     e_u_last = 0.
    #     Ka_dot_u_last = 0.
    #     Ka_dot_psi_last = 0.
    #     action_last = 0.

    #     x_0 = np.random.uniform(low=-2.5, high=2.5)
    #     y_0 = np.random.uniform(low=-2.5, high=2.5)
    #     x_d = np.random.uniform(low=15, high=30)
    #     y_d = y_0
    #     desired_speed = np.random.uniform(low=0.4, high=1.4)

    #     ak = np.math.atan2(y_d-y_0,x_d-x_0)
    #     ak = np.float32(ak)

    #     psi_ak = psi - ak
    #     psi_ak = np.where(np.greater(np.abs(psi_ak), np.pi), np.sign(psi_ak)*(np.abs(psi_ak)-2*np.pi), psi_ak)
    #     psi_ak = np.float32(psi_ak)
    #     ye = -(x - x_0)*np.math.sin(ak) + (y - y_0)*np.math.cos(ak)

    #     u_ak, v_ak = self.body_to_path(upsilon[0], upsilon[1], psi_ak)

    #     self.state = np.array([upsilon[0], v_ak, upsilon[2], ye, psi_ak, action_last])
    #     self.velocity = np.array([upsilon[0], upsilon[1], upsilon[2]])
    #     self.position = np.array([eta[0], eta[1], psi])
    #     self.aux_vars = np.array([e_u_int, Ka_u, Ka_psi])
    #     self.last = np.array([eta_dot_last[0], eta_dot_last[1], eta_dot_last[2], upsilon_dot_last[0], upsilon_dot_last[1], upsilon_dot_last[2], e_u_last, Ka_dot_u_last, Ka_dot_psi_last])
    #     self.target = np.array([x_0, y_0, desired_speed, ak, x_d, y_d])

    #     state = self.state.reshape(self.observation_space.shape[0])
    #     state = self.state.astype(np.float32)
    #     return state, {}

    # 圆形========================================================
    def step(self, action):
        if isinstance(action, (np.ndarray, list)):
            action = float(action[0]) 
    
        state = self.state
        velocity = self.velocity
        position = self.position
        aux_vars = self.aux_vars
        last = self.last
        target = self.target

        u, v_ak, r_ak, ye, psi_ak, action_last = state
        u, v, r = velocity
        x, y, psi = position
        e_u_int, Ka_u, Ka_psi = aux_vars
        x_dot_last, y_dot_last, psi_dot_last, u_dot_last, v_dot_last, r_dot_last, e_u_last, Ka_dot_u_last, Ka_dot_psi_last = last
        
        # ==========================================
        # 🔥 修改 2：解析圆形参数并实时计算初始切线角 ak
        # ==========================================
        circle_cx, circle_cy, desired_speed, circle_R = target
        
        # 计算当前时刻的切线方向 ak (用于底层动力学的 PID 计算 e_psi)
        dx_curr = x - circle_cx
        dy_curr = y - circle_cy

        
        ak = np.math.atan2(dy_curr, dx_curr) + np.pi / 2.0
        ak = np.where(np.greater(np.abs(ak), np.pi), np.sign(ak)*(np.abs(ak)-2*np.pi), ak)

        eta = np.array([x, y, psi])
        upsilon = np.array([u, v, r])
        eta_dot_last = np.array([x_dot_last, y_dot_last, psi_dot_last])
        upsilon_dot_last = np.array([u_dot_last, v_dot_last, r_dot_last])

        action_dot = (action - action_last)/self.integral_step
        action_last = action

        psi_d = action + ak
        psi_d = np.where(np.greater(np.abs(psi_d), np.pi), (np.sign(psi_d))*(np.abs(psi_d)-2*np.pi), psi_d)

        Xu = -25
        Xuu = 0
        if(abs(upsilon[0]) > 1.2):
            Xu = 64.55
            Xuu = -70.92

        Yv = 0.5*(-40*1000*abs(upsilon[1])) * \
            (1.1+0.0045*(1.01/0.09) - 0.1*(0.27/0.09)+0.016*(np.power((0.27/0.09), 2)))
        Yr = 6*(-3.141592*1000) * \
            np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01
        Nv = 0.06*(-3.141592*1000) * \
            np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01
        Nr = 0.02*(-3.141592*1000) * \
            np.sqrt(np.power(upsilon[0], 2)+np.power(upsilon[1], 2))*0.09*0.09*1.01*1.01

        g_u = 1 / (self.m - self.X_u_dot)
        g_psi = 1 / (self.Iz - self.N_r_dot)

        f_u = (((self.m - self.Y_v_dot)*upsilon[1]*upsilon[2] + (Xuu*np.abs(upsilon[0]) + Xu*upsilon[0])) / (self.m - self.X_u_dot))
        f_psi = (((-self.X_u_dot + self.Y_v_dot)*upsilon[0]*upsilon[1] + (Nr * upsilon[2])) / (self.Iz - self.N_r_dot))

        e_psi = psi_d - eta[2]
        e_psi = np.where(np.greater(np.abs(e_psi), np.pi), (np.sign(e_psi))*(np.abs(e_psi)-2*np.pi), e_psi)
        e_psi_dot = 0 - upsilon[2]

        abs_e_psi = np.abs(e_psi)

        u_psi = 1/(1 + np.exp(10*(abs_e_psi*(2/np.pi) - 0.5)))

        u_d_high = (desired_speed - self.min_speed)*u_psi + self.min_speed
        u_d = u_d_high

        e_u = u_d - upsilon[0]
        e_u_int = self.integral_step*(e_u + e_u_last)/2 + e_u_int
        e_u_dot = (e_u - e_u_last) / self.integral_step

        ua_u = (self.kp_u * e_u) + (self.ki_u * e_u_int) + (self.kd_u * e_u_dot)
        ua_psi = (self.kp_psi * e_psi) + (self.kd_psi * e_psi_dot)

        Tx = (-f_u + ua_u) / g_u
        Tz = (-f_psi + ua_psi) / g_psi

        Tport = (Tx / 2) + (Tz / self.B)
        Tstbd = (Tx / (2*self.c)) - (Tz / (self.B*self.c))

        Tport = np.where(np.greater(Tport, 36.5), 36.5, Tport)
        Tport = np.where(np.less(Tport, -30), -30, Tport)
        Tstbd = np.where(np.greater(Tstbd, 36.5), 36.5, Tstbd)
        Tstbd = np.where(np.less(Tstbd, -30), -30, Tstbd)

        M = np.array([[self.m - self.X_u_dot, 0, 0],
                      [0, self.m - self.Y_v_dot, 0 - self.Y_r_dot],
                      [0, 0 - self.N_v_dot, self.Iz - self.N_r_dot]])

        Tport = float(np.squeeze(Tport))
        Tstbd = float(np.squeeze(Tstbd))
        T = np.array([Tport + self.c*Tstbd, 0, 0.5*self.B*(Tport - self.c*Tstbd)])

        CRB = np.array([[0, 0, 0 - self.m * upsilon[1]],
                        [0, 0, self.m * upsilon[0]],
                        [self.m * upsilon[1], 0 - self.m * upsilon[0], 0]])
        
        CA = np.array([[0, 0, 2 * ((self.Y_v_dot*upsilon[1]) + ((self.Y_r_dot + self.N_v_dot)/2) * upsilon[2])],
                       [0, 0, 0 - self.X_u_dot * self.m * upsilon[0]],
                       [2*(((0 - self.Y_v_dot) * upsilon[1]) - ((self.Y_r_dot+self.N_v_dot)/2) * upsilon[2]), self.X_u_dot * self.m * upsilon[0], 0]])

        C = CRB + CA

        Dl = np.array([[0 - Xu, 0, 0],
                       [0, 0 - Yv, 0 - Yr],
                       [0, 0 - Nv, 0 - Nr]])

        Dn = np.array([[Xuu * abs(upsilon[0]), 0, 0],
                       [0, self.Yvv * abs(upsilon[1]) + self.Yvr * abs(upsilon[2]), self.Yrv *
                        abs(upsilon[1]) + self.Yrr * abs(upsilon[2])],
                       [0, self.Nvv * abs(upsilon[1]) + self.Nvr * abs(upsilon[2]), self.Nrv * abs(upsilon[1]) + self.Nrr * abs(upsilon[2])]])

        D = Dl - Dn

        upsilon_dot = np.matmul(np.linalg.inv(
            M), (T - np.matmul(C, upsilon) - np.matmul(D, upsilon)))
        upsilon = (self.integral_step) * (upsilon_dot +
                                               upsilon_dot_last)/2 + upsilon  # integral
        upsilon_dot_last = upsilon_dot

        J = np.array([[np.cos(eta[2]), -np.sin(eta[2]), 0],
                      [np.sin(eta[2]), np.cos(eta[2]), 0],
                      [0, 0, 1]])

        eta_dot = np.matmul(J, upsilon)  # transformation into local reference frame
        eta = (self.integral_step)*(eta_dot+eta_dot_last)/2 + eta  # integral
        eta_dot_last = eta_dot

        psi = eta[2]
        psi = np.where(np.greater(np.abs(psi), np.pi), (np.sign(psi))*(np.abs(psi)-2*np.pi), psi)

        # ==========================================
        # 🔥 修改 3：物理状态更新后，重新计算圆形轨迹误差
        # ==========================================
        dx_new = eta[0] - circle_cx
        dy_new = eta[1] - circle_cy
        dist_new = np.math.hypot(dx_new, dy_new)
        
        # 🔥 终极修复 1：反转 ye
        ye = circle_R - dist_new
        ye_abs = np.abs(ye)

        Delta = 4.0  # 必须和 reset 里保持一致
        angle_to_center_new = np.math.atan2(dy_new, dx_new)
        ak_new = angle_to_center_new + np.pi / 2.0
        
        ak_new = np.where(np.greater(np.abs(ak_new), np.pi), np.sign(ak_new)*(np.abs(ak_new)-2*np.pi), ak_new)

        psi_ak = psi - ak_new
        psi_ak = np.where(np.greater(np.abs(psi_ak), np.pi), np.sign(psi_ak)*(np.abs(psi_ak)-2*np.pi), psi_ak)

        reward = self.compute_reward(ye_abs, psi_ak, action_dot)

        u_ak, v_ak = self.body_to_path(upsilon[0], upsilon[1], psi_ak)

        # 🔥 修改 4：去除了原本的 eta[0] < self.min_x 限制，因为画圆必然会往回跑
        if ye_abs > self.max_ye:
            done = True
            reward = -1
        else:
            done = False

        self.state = np.array([upsilon[0], v_ak, upsilon[2], ye, psi_ak, action_last])
        self.velocity = np.array([upsilon[0], upsilon[1], upsilon[2]])
        self.position = np.array([eta[0], eta[1], psi])
        self.aux_vars = np.array([e_u_int, Ka_u, Ka_psi])
        self.last = np.array([eta_dot_last[0], eta_dot_last[1], eta_dot_last[2], upsilon_dot_last[0], upsilon_dot_last[1], upsilon_dot_last[2], e_u_last, Ka_dot_u_last, Ka_dot_psi_last])

        self.state = np.array([
            float(upsilon[0]), 
            float(v_ak), 
            float(upsilon[2]), 
            float(ye), 
            float(psi_ak), 
            float(action_last)
        ], dtype=np.float32)
        return self.state, float(reward), done, False, {}
    
    # 圆形 =======================================================
    def reset(self, seed=None, options=None):
        # 必须调用 super().reset(seed=seed) 来处理随机种子
        super().reset(seed=seed)

        # ==========================================
        # 🔥 修改出生点：让它出生在半径 7~13 米的环形区域内
        # ==========================================
        spawn_radius = np.random.uniform(low=7.0, high=13.0)  # 在圆的内侧或外侧附近
        spawn_angle = np.random.uniform(low=-np.pi, high=np.pi)
        
        x = spawn_radius * np.math.cos(spawn_angle)
        y = spawn_radius * np.math.sin(spawn_angle)
        psi = np.random.uniform(low=-np.pi, high=np.pi)
        
        eta = np.array([x, y])
        upsilon = np.array([0.,0.,0.])
        eta_dot_last = np.array([0.,0.,0.])
        upsilon_dot_last = np.array([0.,0.,0.])
        e_u_int = 0.
        Ka_u = 0.
        Ka_psi = 0.
        e_u_last = 0.
        Ka_dot_u_last = 0.
        Ka_dot_psi_last = 0.
        action_last = 0.

        # ==========================================
        # 🔥 修改 1：定义圆形轨迹的参数
        # ==========================================
        circle_cx = 0.0  # 圆心 X 坐标
        circle_cy = 0.0  # 圆心 Y 坐标
        circle_R = 10.0  # 圆形半径 (米)
        desired_speed = np.random.uniform(low=0.4, high=1.4)

        # 1. 计算当前船体到圆心的距离
        dx = x - circle_cx
        dy = y - circle_cy
        distance_to_center = np.hypot(dx, dy)
        
        # 2. 计算横向误差 ye：(当前距离 - 目标半径)
        ye = circle_R - distance_to_center

        Delta = 4.0  # 前视距离(米)，值越小切入越急，越大越平缓

        # 3. 计算目标航向角 ak (圆弧的切线方向)
        # 设定为逆时针画圆：切线角度 = 圆心连线角度 + 90度 (pi/2)
        angle_to_center = np.math.atan2(dy, dx)
        ak = angle_to_center + np.pi / 2.0
        
        ak = np.where(np.greater(np.abs(ak), np.pi), np.sign(ak)*(np.abs(ak)-2*np.pi), ak)
        ak = np.float32(ak)

        # 4. 计算航向误差 psi_ak
        psi_ak = psi - ak
        psi_ak = np.where(np.greater(np.abs(psi_ak), np.pi), np.sign(psi_ak)*(np.abs(psi_ak)-2*np.pi), psi_ak)
        psi_ak = np.float32(psi_ak)

        u_ak, v_ak = self.body_to_path(upsilon[0], upsilon[1], psi_ak)

        self.state = np.array([upsilon[0], v_ak, upsilon[2], ye, psi_ak, action_last])
        self.velocity = np.array([upsilon[0], upsilon[1], upsilon[2]])
        self.position = np.array([eta[0], eta[1], psi])
        self.aux_vars = np.array([e_u_int, Ka_u, Ka_psi])
        self.last = np.array([eta_dot_last[0], eta_dot_last[1], eta_dot_last[2], upsilon_dot_last[0], upsilon_dot_last[1], upsilon_dot_last[2], e_u_last, Ka_dot_u_last, Ka_dot_psi_last])
        
        # 将 target 数组改为存储圆的特征，供 step 函数调用
        self.target = np.array([circle_cx, circle_cy, desired_speed, circle_R])

        state = self.state.astype(np.float32)
        return state, {}
    
    def render(self):
        import pygame
        from pygame import gfxdraw

        screen_width, screen_height = 400, 800
        world_width = self.max_y - self.min_y
        scale = screen_width / world_width

        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                self.screen = pygame.display.set_mode((screen_width, screen_height))
            else: # rgb_array
                self.screen = pygame.Surface((screen_width, screen_height))
        
        if self.clock is None:
            self.clock = pygame.time.Clock()

        # 绘制背景
        self.screen.fill((255, 255, 255))

        # 绘制路径线 (target line)
        x_0, y_0 = (self.target[0] - self.min_x)*scale, (self.target[1] - self.min_y)*scale
        x_d, y_d = (self.target[4] - self.min_x)*scale, (self.target[5] - self.min_y)*scale
        pygame.draw.line(self.screen, (100, 100, 100), (y_0, x_0), (y_d, x_d), 2)

        # 绘制无人艇 (简化为一个矩形或多边形)
        curr_x, curr_y = (self.position[0] - self.min_x)*scale, (self.position[1] - self.min_y)*scale
        boat_surf = pygame.Surface((15, 25), pygame.SRCALPHA)
        pygame.draw.rect(boat_surf, (255, 0, 0), (0, 0, 15, 25)) # 红色小船
        
        # 旋转小船 (psi 是弧度，pygame 需要角度且方向相反)
        rotated_boat = pygame.transform.rotate(boat_surf, np.degrees(-self.position[2]))
        rect = rotated_boat.get_rect(center=(curr_y, curr_x))
        self.screen.blit(rotated_boat, rect)

        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])

        if self.render_mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )

    def close(self):
        if self.screen is not None:
            import pygame
            pygame.quit()
            self.screen = None

    def compute_reward(self, ye, psi_ak, action_dot):

        psi_ak = np.abs(psi_ak)

        reward_action = self.w_action*np.math.tanh(-self.c_action*np.power(action_dot, 2))
        reward_ye = np.where(np.greater(ye, self.sigma_ye), np.exp(-self.k_ye*ye), np.exp(-self.k_ye*np.power(ye, 2)/self.sigma_ye))
        reward_ak = -np.exp(self.k_ak*(psi_ak - np.pi))

        reward = np.where(np.less(psi_ak, np.pi/2), reward_action + reward_ye, reward_ak)
        return reward

    def body_to_path(self, x2, y2, alpha):
        '''
        @name: body_to_path
        @brief: Coordinate transformation between body and path reference frames.
        @param: x2: target x coordinate in body reference frame
                y2: target y coordinate in body reference frame
        @return: path_x2: target x coordinate in path reference frame
                 path_y2: target y coordinate in path reference frame
        '''
        p = np.array([x2, y2])
        J = self.rotation_matrix(alpha)
        n = J.dot(p)
        path_x2 = n[0]
        path_y2 = n[1]
        return (path_x2, path_y2)

    def rotation_matrix(self, angle):
        '''
        @name: rotation_matrix
        @brief: Transformation matrix template.
        @param: angle: angle of rotation
        @return: J: transformation matrix
        '''
        J = np.array([[np.math.cos(angle), -1*np.math.sin(angle)],
                      [np.math.sin(angle), np.math.cos(angle)]])
        return (J)
