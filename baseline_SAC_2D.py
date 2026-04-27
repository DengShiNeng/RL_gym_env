"""
Baseline SAC Training for USV (Unmanned Surface Vehicle)

This script:
1. Initializes a standard SAC agent (without Lyapunov constraints)
2. Trains the agent on the gym_usv environment
3. Evaluates and visualizes the trained agent (X-Y plane trajectory)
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
import torch.nn
import matplotlib.pyplot as plt
import copy
import json
from pathlib import Path
import gymnasium as gym

import gym_usv

# 引入原项目的 SAC 核心组件
from safe_control_gym.controllers.sac.sac_utils import SACAgent, SACBuffer

# Clear cuda cache if using GPU
if torch.cuda.is_available():
    torch.cuda.empty_cache()


def get_traj_suffix():
    return '_usv_path'


def make_usv_env(max_steps=1000):
    """创建并包装 USV 环境"""
    env = gym.make("usv-pid-v0", render_mode="rgb_array")
    env = gym.wrappers.TimeLimit(env, max_episode_steps=max_steps)
    return env


def evaluate_agent(agent, env, num_episodes=5, device=None):
    """评估智能体"""
    agent.eval()
    total_rewards = []

    for _ in range(num_episodes):
        state, info = env.reset()
        episode_reward = 0
        done = False

        while not done:
            with torch.no_grad():
                # 转换 state 形状并传递给网络
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                action = agent.ac.act(state_tensor, deterministic=True)
                if isinstance(action, np.ndarray) and action.ndim > 0:
                    action = action[0]
            
            action_val = float(action[0]) if isinstance(action, (np.ndarray, list)) else float(action)
            state, reward, terminated, truncated, info = env.step(action_val)
            done = terminated or truncated
            episode_reward += reward

        total_rewards.append(episode_reward)

    return np.mean(total_rewards)


def train_sac(agent, env, replay_buffer, max_steps, warm_up_steps, train_interval,
              train_batch_size, eval_interval=0, eval_batch_size=5, log_interval=50,
              output_dir=None, device=None):
    """训练 SAC 智能体"""
    if output_dir is None:
        output_dir = Path("RL_Model/baseline_SAC_USV")

    episode_rewards = []
    episode_lengths = []
    training_losses = []
    eval_rewards = []
    best_eval_reward = float('-inf')

    state, info = env.reset()
    episode_reward = 0
    episode_length = 0
    total_steps = 0

    print(f"Starting training for {max_steps} steps (warm-up: {warm_up_steps})")
    agent.train()

    while total_steps < max_steps:
        # Select action
        if total_steps < warm_up_steps:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                action = agent.ac.act(state_tensor, deterministic=False)
                if isinstance(action, np.ndarray) and action.ndim > 0:
                    action = action[0]

        # 环境步进 (Gymnasium API)
        action_val = float(action[0]) if isinstance(action, (np.ndarray, list)) else float(action)
        next_state, reward, terminated, truncated, info = env.step(action_val)
        done = terminated or truncated

        # 计算 Mask (截断不算死，真实终止算死)
        mask = 0.0 if terminated else 1.0

        # 确保数据维度符合 Buffer 期望
        obs_to_push = state.reshape(1, -1) if state.ndim == 1 else state
        next_obs_to_push = next_state.reshape(1, -1) if next_state.ndim == 1 else next_state
        
        # 强制动作形状为二维 (1, action_dim)
        if isinstance(action, (float, int, np.float32, np.float64)):
            act_to_push = np.array([[action]])
        else:
            act_to_push = np.array(action).reshape(1, -1)

        # 存入经验回放池
        transition_dict = {
            'obs': obs_to_push,
            'act': act_to_push,
            'rew': np.array([reward]),
            'next_obs': next_obs_to_push,
            'mask': np.array([mask]),
        }
        replay_buffer.push(transition_dict)

        state = next_state
        episode_reward += reward
        episode_length += 1
        total_steps += 1

        # Train agent
        if total_steps > warm_up_steps and len(replay_buffer) >= train_batch_size:
            batch = replay_buffer.sample(batch_size=train_batch_size, device=device)
            losses = agent.update(batch)
            if total_steps % train_interval == 0:
                training_losses.append({
                    'step': total_steps,
                    'critic_loss': losses.get('critic_loss', 0.0),
                    'actor_loss': losses.get('policy_loss', 0.0),
                    'entropy_loss': losses.get('entropy_loss', 0.0),
                    'alpha': agent.alpha.item()
                })

        # 回合结束处理
        if done:
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)

            if log_interval > 0 and len(episode_rewards) % log_interval == 0:
                recent_rewards = episode_rewards[-log_interval:]
                recent_lengths = episode_lengths[-log_interval:]
                print(f"Episode {len(episode_rewards)}, Steps: {total_steps}, "
                      f"Reward: {episode_reward:.2f} (avg: {np.mean(recent_rewards):.2f}), "
                      f"Length: {episode_length} (avg: {np.mean(recent_lengths):.1f})")

            state, info = env.reset()
            episode_reward = 0
            episode_length = 0

        # 定期评估
        if eval_interval > 0 and total_steps % eval_interval == 0 and total_steps > warm_up_steps:
            eval_reward = evaluate_agent(agent, env, eval_batch_size, device)
            eval_rewards.append({'step': total_steps, 'reward': eval_reward})

            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                traj_suffix = get_traj_suffix()
                best_model_path = output_dir / f"best_sac_model{traj_suffix}.pth"
                torch.save(agent.state_dict(), str(best_model_path))
                print(f"Saved best model to {best_model_path}")

            print(f"Evaluation at step {total_steps}: Avg reward = {eval_reward:.2f} (Best: {best_eval_reward:.2f})")
            agent.train()

    return {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'training_losses': training_losses,
        'eval_rewards': eval_rewards,
        'best_eval_reward': best_eval_reward
    }


def evaluate_trajectory(agent, env, output_dir, device=None):
    """运行一次评估回合，绘制 USV 在 X-Y 平面的运动轨迹"""
    traj_suffix = get_traj_suffix()
    eval_agent = agent
    eval_agent.eval()

    print("\nRunning trajectory evaluation episode...")
    state, info = env.reset()

    agent_positions = []
    # USV 环境的 position 是 [x, y, psi]
    agent_positions.append(env.unwrapped.position.copy())

    # 获取参考目标
    target_info = env.unwrapped.target # [x_0, y_0, desired_speed, ak, x_d, y_d]
    x_0, y_0 = target_info[0], target_info[1]
    x_d, y_d = target_info[4], target_info[5]

    done = False
    step_count = 0

    while not done:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            action = eval_agent.ac.act(state_tensor, deterministic=True)
            if isinstance(action, np.ndarray) and action.ndim > 0:
                action = action[0]

        action_val = float(action[0]) if isinstance(action, (np.ndarray, list)) else float(action)
        next_state, reward, terminated, truncated, info = env.step(action_val)
        done = terminated or truncated
        step_count += 1

        agent_positions.append(env.unwrapped.position.copy())
        state = next_state

    agent_positions = np.array(agent_positions)
    print(f"Trajectory evaluation completed: {step_count} steps")

    # === 绘制 X-Y 轨迹对比图 ===
    fig = plt.figure(figsize=(10, 8))
    ax1 = fig.add_subplot(111)
    
    # 画出期望直线轨迹 (从起始点到终点)
    ax1.plot([x_0, x_d], [y_0, y_d], 'b-', linewidth=2, label='Reference Path', alpha=0.7)
    
    # 画出 USV 实际轨迹
    ax1.plot(agent_positions[:, 0], agent_positions[:, 1], 'r--', linewidth=2, label='USV Agent', alpha=0.7)
    
    # 画出起始点和目标点
    ax1.scatter(x_0, y_0, c='green', s=100, marker='o', label='Start', zorder=5)
    ax1.scatter(x_d, y_d, c='red', s=100, marker='*', label='End', zorder=5)
    
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('X-Y Trajectory: Reference vs SAC Agent (USV)')
    ax1.legend()
    ax1.grid(True)
    ax1.set_aspect('equal', adjustable='box')

    # 保存图片
    trajectory_plot_path = output_dir / f"evaluation_trajectory{traj_suffix}.png"
    plt.savefig(trajectory_plot_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved trajectory plot to {trajectory_plot_path}")
    plt.show()


def main():
    # === 1. 初始化输出目录 ===
    OUTPUT_DIR = Path("RL_Model/baseline_SAC_USV")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # === 2. 配置 SAC 超参数 ===
    # 移除了 YAML 读取，直接硬编码配置以防报错
    sac_config = {
        "hidden_dim": 128,
        "activation": "relu",
        "gamma": 0.99,
        "tau": 0.005,
        "use_entropy_tuning": True,
        "train_interval": 10,
        "train_batch_size": 256,
        "actor_lr": 0.0005,
        "critic_lr": 0.001,
        "entropy_lr": 0.0001,
        "max_env_steps": 2000000, # 可以根据需要调大
        "warm_up_steps": 10000,
        "init_temperature": 0.2,
        "max_buffer_size": 400000,
        "eval_batch_size": 5,
        "log_interval": 50,
        "eval_interval": 4000
    }

    # === 3. 初始化环境 ===
    env = make_usv_env(max_steps=2000)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_range = [env.action_space.low.copy(), env.action_space.high.copy()]

    print(f"State dimension: {state_dim} (USV: [u, v_ak, r, ye, psi_ak, action_last])")
    print(f"Action dimension: {action_dim} (USV: Rudder/Angular Velocity)")
    print(f"Action range: [{action_range[0]}, {action_range[1]}]")

    # === 4. 初始化 SAC Agent ===
    agent = SACAgent(
        obs_space=env.observation_space,
        act_space=env.action_space,
        hidden_dim=sac_config["hidden_dim"],
        gamma=sac_config["gamma"],
        tau=sac_config["tau"],
        use_entropy_tuning=sac_config["use_entropy_tuning"],
        actor_lr=sac_config["actor_lr"],
        critic_lr=sac_config["critic_lr"],
        entropy_lr=sac_config["entropy_lr"],
        activation=sac_config["activation"],
        init_temperature=sac_config["init_temperature"]
    )
    agent.to(device)

    # 修复自动调节温度的计算图问题
    if sac_config["use_entropy_tuning"]:
        if not isinstance(agent.log_alpha, torch.nn.Parameter) or getattr(agent.log_alpha, 'grad_fn', None) is not None:
            val = agent.log_alpha.detach().cpu().item() if isinstance(agent.log_alpha, torch.Tensor) else float(agent.log_alpha)
            agent.log_alpha = torch.nn.Parameter(torch.tensor(val, device=device))
        agent.log_alpha.requires_grad = True
        agent.alpha_opt = torch.optim.Adam([agent.log_alpha], lr=sac_config["entropy_lr"])

    replay_buffer = SACBuffer(
        obs_space=env.observation_space,
        act_space=env.action_space,
        max_size=sac_config["max_buffer_size"],
        batch_size=sac_config["train_batch_size"]
    )

    # === 5. 开始训练 ===
    training_results = train_sac(
        agent=agent,
        env=env,
        replay_buffer=replay_buffer,
        max_steps=sac_config["max_env_steps"],
        warm_up_steps=sac_config["warm_up_steps"],
        train_interval=sac_config["train_interval"],
        train_batch_size=sac_config["train_batch_size"],
        eval_interval=sac_config["eval_interval"],
        eval_batch_size=sac_config["eval_batch_size"],
        log_interval=sac_config["log_interval"],
        output_dir=OUTPUT_DIR,
        device=device
    )

    print("\nTraining completed!")
    
    # 保存最终模型
    final_model_path = OUTPUT_DIR / f"sac_model_final_usv.pth"
    torch.save(agent.state_dict(), str(final_model_path))

    # === 6. 绘图与评估 ===
    eval_env = make_usv_env(max_steps=1000)
    evaluate_trajectory(agent, eval_env, OUTPUT_DIR, device)

    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()