# 10.2.5 无辅助损失负载均衡算法
# pip install numpy torch gym==0.21.0




import gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

# =========================
# 1. 创建自定义的负载均衡环境
# =========================
class LoadBalanceEnv(gym.Env):
    """
    假设有 N 个节点，每个节点有一定的CPU容量，队列排队机制。
    每次有一个新任务到来，需要决定放到哪个节点。
    奖励为负的平均排队时延(越小越好)。
    """
    def __init__(self, num_nodes=3):
        super(LoadBalanceEnv, self).__init__()
        self.num_nodes = num_nodes
        
        # 动作空间: 零到 num_nodes-1，共 num_nodes 个
        self.action_space = gym.spaces.Discrete(num_nodes)
        
        # 状态空间: 简单起见，用一个长度为 num_nodes 的向量表示每个节点的排队长度
        self.observation_space = gym.spaces.Box(
            low=0, high=1e9, shape=(num_nodes,), dtype=np.float32
        )
        
        # 每个节点的"容量"简单化，不同节点有不同速率
        self.processing_rates = np.array([1.0, 1.2, 0.8])  # 模拟不同性能节点
        
        # 初始化状态(队列长度)
        self.state = None
        self.reset()
        
    def step(self, action):
        # action 即要把这个新任务分配到哪个节点
        # 这里模拟任务到来，对action指向的节点队列+1
        self.state[action] += 1
        
        # 所有节点都会处理各自的队列
        # 假设每个节点处理速率为 self.processing_rates[i], 处理后队列相应减少
        for i in range(self.num_nodes):
            # 如果队列>0，则处理一部分任务
            if self.state[i] > 0:
                # 简单用随机或固定速率减少，模拟节点工作
                self.state[i] = max(0, self.state[i] - self.processing_rates[i])
        
        # 计算奖励: 负的平均队列长度 (或平均时延近似)
        # 负号是因为我们希望奖励越大越好，但排队长度越小越好，所以取负值
        reward = -np.mean(self.state)
        
        # 假设这个环境可以一直进行
        done = False
        
        # 观察到新的状态
        obs = np.array(self.state, dtype=np.float32)
        
        return obs, reward, done, {}
    
    def reset(self):
        # 重置时，模拟节点都为空或者一个小随机值
        self.state = np.random.rand(self.num_nodes) * 5
        return np.array(self.state, dtype=np.float32)

# =========================
# 2. 定义一个简单的DQN网络
# =========================
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
    def forward(self, x):
        return self.net(x)

# =========================
# 3. DQN智能体封装
# =========================
class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=500):
        
        self.action_dim = action_dim
        self.gamma = gamma
        
        # 探索参数
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.epsilon_step = 0
        
        # 创建网络
        self.q_net = DQN(state_dim, action_dim)
        self.target_net = DQN(state_dim, action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        
        # 优化器
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        
        # 记忆池
        self.memory = []
        self.batch_size = 64
        self.max_memory_size = 10000
        
    def select_action(self, state):
        # epsilon-greedy
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.q_net(state_tensor)
                action = torch.argmax(q_values, dim=1).item()
            return action
    
    def store_transition(self, transition):
        # transition = (state, action, reward, next_state, done)
        if len(self.memory) >= self.max_memory_size:
            self.memory.pop(0)
        self.memory.append(transition)
    
    def update_epsilon(self):
        # 随着训练步数增加，epsilon 逐渐衰减
        self.epsilon_step += 1
        self.epsilon = max(self.epsilon_end,
                           self.epsilon - (1.0 - self.epsilon_end)/self.epsilon_decay)
    
    def update(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(next_states)
        dones = torch.BoolTensor(dones).unsqueeze(1)
        
        # 当前 Q
        q_values = self.q_net(states).gather(1, actions)
        
        # 目标 Q
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1, keepdim=True)[0]
            target_q = rewards + self.gamma * next_q_values * (~dones)
        
        loss = nn.MSELoss()(q_values, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
    def soft_update(self, tau=0.01):
        # 软更新 target_net
        for param, target_param in zip(self.q_net.parameters(), self.target_net.parameters()):
            target_param.data.copy_(
                tau * param.data + (1 - tau) * target_param.data
            )


# =========================
# 4. 训练过程主函数
# =========================
def train_dqn(env, agent, num_episodes=2000, max_steps=50):
    rewards_history = []
    
    for i_episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        
        for t in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            
            agent.store_transition((state, action, reward, next_state, done))
            agent.update()
            agent.update_epsilon()
            agent.soft_update(tau=0.01)
            
            state = next_state
            episode_reward += reward
            
            if done:
                break
        
        rewards_history.append(episode_reward)
        
        # 每隔一段打印
        if (i_episode+1) % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:])
            print(f"Episode {i_episode+1}/{num_episodes}, avg_reward={avg_reward:.3f}, epsilon={agent.epsilon:.3f}")
    
    return rewards_history

if __name__ == "__main__":
    # 创建环境
    env = LoadBalanceEnv(num_nodes=3)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # 创建智能体
    agent = DQNAgent(state_dim=state_dim, action_dim=action_dim)
    
    # 开始训练
    rewards_history = train_dqn(env, agent, num_episodes=500, max_steps=20)
    
    # 打印最终结果
    print("训练完成！最后 10 个Episode的平均奖励: ",
          np.mean(rewards_history[-10:]))
