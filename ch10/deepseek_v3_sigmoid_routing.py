# 10.2.4 Sigmoid路由机制
import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepSeekV3SigmoidRouter(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_routes):
        super().__init__()
        self.num_routes = num_routes
        # 每个子路径都是一个线性变换，可替换为更复杂的网络
        self.routes = nn.ModuleList([
            nn.Linear(input_dim, hidden_dim) for _ in range(num_routes)
        ])
        # 用于输出路由 logits 的线性层
        self.gate = nn.Linear(input_dim, num_routes)
    
    def forward(self, x):
        """
        x: [batch_size, input_dim]
        返回:
            weighted_output: [batch_size, hidden_dim] - 将所有子路径加权后的输出
            gate_probs: [batch_size, num_routes] - Sigmoid 路由概率
        """
        # 1. 计算路由 logits
        gate_logits = self.gate(x)  # [batch_size, num_routes]
        
        # 2. 用 Sigmoid 得到路由权重
        gate_probs = torch.sigmoid(gate_logits)  # [batch_size, num_routes]

        # 3. 计算每条子路径的输出
        route_outputs = []
        for i in range(self.num_routes):
            route_outputs.append(self.routes[i](x))
        # route_outputs 是一个长度为 num_routes 的 list，里面每项是 [batch_size, hidden_dim]

        # 合并成一个张量，形状 [num_routes, batch_size, hidden_dim]
        route_outputs = torch.stack(route_outputs, dim=0)

        # 4. 利用路由概率加权求和
        # gate_probs: [batch_size, num_routes] => 需要变成 [num_routes, batch_size, 1] 用于广播相乘
        gate_probs_expanded = gate_probs.permute(1, 0).unsqueeze(-1)  # [num_routes, batch_size, 1]

        # 按照子路径概率对路由结果做加权和 => [batch_size, hidden_dim]
        weighted_output = (route_outputs * gate_probs_expanded).sum(dim=0)

        return weighted_output, gate_probs

if __name__ == "__main__":
    # 固定随机种子以便演示结果复现
    torch.manual_seed(0)

    # 参数设定
    batch_size = 2
    input_dim = 4
    hidden_dim = 3
    num_routes = 2

    # 初始化模型
    model = DeepSeekV3SigmoidRouter(input_dim, hidden_dim, num_routes)

    # 随机生成输入 x
    x = torch.randn(batch_size, input_dim)
    
    # 前向传播
    output, gates = model(x)

    print("=== 输入 x ===")
    print(x)
    print("\n=== 路由概率 gates ===")
    print(gates)
    print("\n=== 最终输出 output ===")
    print(output)
