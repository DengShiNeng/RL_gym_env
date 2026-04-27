"""
LC-SAC (Lyapunov-Constrained Soft Actor-Critic) Training for USV
先求跑通版的纯净代码，不包含 WandB 和 SB3，完全基于原作者底层架构。
"""

import sys
import os

# 解决本地环境 gym_usv 的导入路径问题
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import torch
import matplotlib.pyplot as plt
import copy
import json
import pickle
from pathlib import Path
import gymnasium as gym

import gym_usv

# 引入原作者的 LC_SAC 大脑和经验池
from LC_SAC import LCSAC
from Modified_SAC_Buffer import SACBuffer

if torch.cuda.is_available():
    torch.cuda.empty_cache()

def get_traj_suffix():
    return '_usv_path'

def make_usv_env(max_steps=1000):
    """创建并包装 USV 环境"""
    env = gym.make("usv-pid-v0", render_mode="rgb_array")
    env = gym.wrappers.TimeLimit(env, max_episode_steps=max_steps)
    return env

def evaluate_agent(agent, env, num_episodes=5):
    """评估智能体"""
    agent.eval()
    total_rewards = []

    for _ in range(num_episodes):
        state, info = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = agent.select_action(state, deterministic=True)
            action_val = float(action[0]) if isinstance(action, (np.ndarray, list)) else float(action)
            
            state, reward, terminated, truncated, info = env.step(action_val)
            done = terminated or truncated
            episode_reward += reward

        total_rewards.append(episode_reward)

    return np.mean(total_rewards)

def train_lcsac(agent, env, replay_buffer, max_steps, warm_up_steps,
                train_interval, train_batch_size, eval_interval=0, eval_batch_size=5,
                log_interval=50, output_dir=None):
    """训练 LC-SAC 智能体"""
    if output_dir is None:
        output_dir = Path("RL_Model/LC_SAC_USV")

    episode_rewards = []
    episode_lengths = []
    training_losses = []
    eval_rewards = []
    best_eval_reward = float('-inf')

    state, info = env.reset()
    desired_speed = env.unwrapped.target[2]

    episode_reward = 0
    episode_length = 0
    total_steps = 0

    print(f"Starting LC-SAC training for {max_steps} steps (warm-up: {warm_up_steps})")

    while total_steps < max_steps:
        # 1. 动作选择
        if total_steps < warm_up_steps:
            action = env.action_space.sample()
            action_val = float(action[0]) if isinstance(action, (np.ndarray, list)) else float(action)
            action_array = np.array([action_val])
        else:
            action_array = agent.select_action(state, deterministic=False)
            action_val = float(action_array[0])

        # 2. 环境交互
        next_state, reward, terminated, truncated, info = env.step(action_val)
        done = terminated or truncated
        mask = 0.0 if terminated else 1.0

        # ========================================================
        # 3. 提取 USV 的 5维轨迹误差 (计算 Lyapunov Loss 必须用到)
        # ========================================================
        # USV state: [u, v_ak, r, ye, psi_ak, action_last]
        X_error = np.array([
            state[0] - desired_speed,  # e_u
            state[1],                  # v_ak
            state[2],                  # r
            state[3],                  # ye
            state[4]                   # psi_ak
        ], dtype=np.float32)

        # 4. 转换维度存入经验池
        obs_to_push = state.reshape(1, -1) if state.ndim == 1 else state
        next_obs_to_push = next_state.reshape(1, -1) if next_state.ndim == 1 else next_state
        act_to_push = action_array.reshape(1, -1)
        X_error_to_push = X_error.reshape(1, -1)

        transition_dict = {
            'obs': obs_to_push,
            'act': act_to_push,
            'rew': np.array([reward]),
            'next_obs': next_obs_to_push,
            'mask': np.array([mask]),
            'X_error': X_error_to_push
        }

        replay_buffer.push(transition_dict)

        state = next_state
        episode_reward += reward
        episode_length += 1
        total_steps += 1

        # 5. 更新神经网络
        if (total_steps > warm_up_steps and len(replay_buffer) >= train_batch_size
            and (total_steps % train_interval == 0)):
            losses = agent.update(replay_buffer, train_batch_size)
            if total_steps % train_interval == 0:
                training_losses.append({
                    'step': total_steps,
                    **losses
                })

        # 6. 回合结束处理
        if done:
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)

            if log_interval > 0 and len(episode_rewards) % log_interval == 0:
                recent_rewards = episode_rewards[-log_interval:]
                avg_lyap_loss = np.mean([l.get('lyap_loss', 0.0) for l in training_losses[-log_interval:]]) if training_losses else 0.0
                
                print(f"Episode {len(episode_rewards)}, Steps: {total_steps}, "
                      f"Reward: {episode_reward:.2f} (avg: {np.mean(recent_rewards):.2f}), "
                      f"Lyap Loss: {avg_lyap_loss:.4f}")

            state, info = env.reset()
            desired_speed = env.unwrapped.target[2]
            episode_reward = 0
            episode_length = 0

        # 7. 评估
        if eval_interval > 0 and total_steps % eval_interval == 0 and total_steps > warm_up_steps:
            eval_reward = evaluate_agent(agent, env, eval_batch_size)
            eval_rewards.append({'step': total_steps, 'reward': eval_reward})

            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                traj_suffix = get_traj_suffix()
                best_model_path = output_dir / f"best_lcsac_model{traj_suffix}.pth"
                agent.save(str(best_model_path))
                print(f"Saved best model to {best_model_path}")

    return {'episode_rewards': episode_rewards, 'training_losses': training_losses}

def main():
    # === 1. 初始化输出目录 ===
    OUTPUT_DIR = Path("RL_Model/LC_SAC_USV")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR.absolute()}")

    # === 2. 加载 USV 专属的 EDMD 模型和 LQR 矩阵 ===
    SAVE_DATA_DIR = Path(project_root) / "Saved_data"
    EDMD_MODEL_PATH = SAVE_DATA_DIR / 'edmd_model_USV.pkl'
    RICCATI_PATH = SAVE_DATA_DIR / 'lqr_matrices_USV.npz'

    print("Loading USV EDMD model and LQR matrices...")
    edmd_model = None
    if EDMD_MODEL_PATH.exists():
        with open(EDMD_MODEL_PATH, 'rb') as f:
            edmd_model = pickle.load(f)
    else:
        print(f"Error: 找不到 {EDMD_MODEL_PATH}，请先跑通收集数据脚本！")
        return

    mats = np.load(RICCATI_PATH)
    P_lifted = mats['P']
    P_lifted = P_lifted / 1000.0  # <--- 强行把惩罚能量降维打击！
    A = mats['A_lifted']
    B = mats['B_lifted']

    print(f"加载成功！ P_lifted shape: {P_lifted.shape}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # # === 3. 算法超参数 ===
    # config = {
    #     "hidden_dim": 128,
    #     "gamma": 0.99,
    #     "tau": 0.005,
    #     "init_temperature": 0.2,
    #     "use_entropy_tuning": True,
    #     "train_interval": 10,
    #     "train_batch_size": 256,
    #     "actor_lr": 3e-4,
    #     "critic_lr": 1e-4,
    #     "entropy_lr": 1e-4,
    #     "max_env_steps": 100000,
    #     "warm_up_steps": 1000,
    #     "max_buffer_size": 100000,
    #     "eval_interval": 4000
    # }
    # === 算法超参数 ===
    config = {
        "hidden_dim": 128,
        "gamma": 0.99,
        "tau": 0.005,
        "init_temperature": 0.2,
        "use_entropy_tuning": True,
        "train_interval": 10,
        "train_batch_size": 256,
        "actor_lr": 3e-4,  # 或者用你 config.py 里的 1e-4
        "critic_lr": 1e-4,
        "entropy_lr": 1e-4,
        
        # ====== 👇 修改下面这几个参数 👇 ======
        "max_env_steps": 2000000,   # 把 10万 改成 200万 (或者直接干到 500万)
        "warm_up_steps": 10000,     # 把 1000 改成 20000，给它足够的时间随机探索
        "eval_interval": 10000,     # 评估间隔拉长，没必要几千步就评估一次
        # ====== 👆 修改上面这几个参数 👆 ======
        
        "max_buffer_size": 400000,  # 跟你 config.py 里的 buffer_size 保持一致
    }

    # === 4. 初始化环境和 Agent ===
    env = make_usv_env(max_steps=1000)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_range = [env.action_space.low.copy(), env.action_space.high.copy()]

    print(f"USV State dim: {state_dim}, Action dim: {action_dim}")

    agent = LCSAC(
        state_dim=state_dim,
        action_dim=action_dim,
        action_range=action_range,
        hidden_dim=config["hidden_dim"],
        device=device,
        edmd_model=edmd_model,
        P_lifted=P_lifted,
        A=A,
        B=B,
        gamma=config["gamma"],
        init_temperature=config["init_temperature"],
        tau=config["tau"],
        actor_lr=config["actor_lr"],
        critic_lr=config["critic_lr"],
        entropy_lr=config["entropy_lr"],
        use_entropy_tuning=config["use_entropy_tuning"],
        quadtype="usv" # 任意标识符
    )

    replay_buffer = SACBuffer(
        obs_space=env.observation_space,
        act_space=env.action_space,
        max_size=config["max_buffer_size"],
        batch_size=config["train_batch_size"]
    )

    # === 5. 开始训练 ===
    training_results = train_lcsac(
        agent=agent,
        env=env,
        replay_buffer=replay_buffer,
        max_steps=config["max_env_steps"],
        warm_up_steps=config["warm_up_steps"],
        train_interval=config["train_interval"],
        train_batch_size=config["train_batch_size"],
        eval_interval=config["eval_interval"],
        output_dir=OUTPUT_DIR
    )

    print("\nTraining completed!")
    final_model_path = OUTPUT_DIR / f"lcsac_model_final_usv.pth"
    agent.save(str(final_model_path))
    env.close()

if __name__ == "__main__":
    main()