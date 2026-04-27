"""
collect_usv_data.py
用于收集 USV 在 gym_usv 环境中的轨迹误差动态数据，供 EDMD 算法训练使用。
"""
import sys
import os
import numpy as np
import gymnasium as gym

# ==========================================
# 1. 解决本地环境 gym_usv 的导入路径问题
# ==========================================
# 获取项目根目录（如果你把这个脚本放在 gym-usv/train_test 目录下）
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)  # 指向 /home/cheng/Desktop/gym-usv

# 强制插入到 sys.path 最前面
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    print(f"[DEBUG] Added {project_root} to sys.path")

# 路径配置好后，正常导入你的环境
import gym_usv

def main():
    # 确保保存数据的目录存在 (如果为了和后面统一，可以存在项目根目录下的 Saved_data)
    save_dir = os.path.join(project_root, "Saved_data")
    os.makedirs(save_dir, exist_ok=True)

    # 2. 初始化环境，加上 TimeLimit 防止单局无限卡死
    env = gym.make("usv-pid-v0")
    env = gym.wrappers.TimeLimit(env, max_episode_steps=1000)

    tracking_error = []
    tracking_error_next = []
    U = []

    obs, info = env.reset()
    
    # 从环境内部提取当前回合的期望纵向速度 
    desired_speed = env.unwrapped.target[2]

    # 收集 15000 步的数据
    TOTAL_STEPS = 15000
    print(f"开始收集无人船状态偏差数据，共计 {TOTAL_STEPS} 步...")

    for step in range(TOTAL_STEPS):
        # 使用随机动作进行探索激励（均匀分布在动作空间内）
        action = env.action_space.sample()
        
        # 强制转换为标量，避免维度污染
        if isinstance(action, (np.ndarray, list)):
            action_val = float(action[0])
        else:
            action_val = float(action)

        next_obs, reward, done, truncated, info = env.step(action_val)
        
        # =======================================================
        # 提取当前误差 (5维)。你的 usv_pid_env obs 为: [u, v_ak, r, ye, psi_ak, action_last]
        # =======================================================
        curr_error = np.array([
            obs[0] - desired_speed,  # e_u: 纵向速度误差
            obs[1],                  # v_ak: 横向速度 (目标为0)
            obs[2],                  # r: 艏摇角速度 (目标为0)
            obs[3],                  # ye: 横向偏航误差 (环境已算好)
            obs[4]                   # psi_ak: 航向误差 (环境已算好)
        ], dtype=np.float32)
        
        # 提取下一时刻误差
        next_error = np.array([
            next_obs[0] - desired_speed, 
            next_obs[1],                 
            next_obs[2],                 
            next_obs[3],                 
            next_obs[4]                  
        ], dtype=np.float32)
        
        # 记录数据
        tracking_error.append(curr_error)
        tracking_error_next.append(next_error)
        U.append([action_val])  # U 必须是二维数组形状 (N, action_dim)，所以套个列表
        
        obs = next_obs
        
        # 如果回合结束，重置环境并更新期望速度
        if done or truncated:
            obs, info = env.reset()
            desired_speed = env.unwrapped.target[2]

    # 转换为 numpy 数组
    tracking_error = np.array(tracking_error)
    tracking_error_next = np.array(tracking_error_next)
    U = np.array(U)

    # 保存为 EDMD 训练所需的 .npz 文件
    save_path = os.path.join(save_dir, "data_EDMD_USV.npz")
    np.savez(save_path, 
             tracking_error=tracking_error, 
             tracking_error_next=tracking_error_next, 
             U=U)

    print("\n--- 数据收集完成！---")
    print(f"已保存至: {save_path}")
    print(f"tracking_error (X) 形状: {tracking_error.shape}  -> 必须是 (15000, 5)")
    print(f"U 形状: {U.shape} -> 必须是 (15000, 1)")

if __name__ == "__main__":
    main()