import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        out = F.relu(out)
        return out


class PolicyValueNet(nn.Module):
    def __init__(self, board_width, board_height, num_blocks=5, use_cuda=True,device=None):
        super(PolicyValueNet, self).__init__()

        self.board_width = board_width
        self.board_height = board_height
        self.planes_num = 9  # feature planes
        self.num_blocks = num_blocks

        # 设置设备
        if use_cuda and torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        if device is not None:
            self.device = device
        # 公共网络层
        self.conv_input = nn.Conv2d(self.planes_num, 64, kernel_size=1, padding=0)

        # 残差块
        self.residual_layers = nn.ModuleList([
            ResidualBlock(64) for _ in range(num_blocks)
        ])

        # 策略头（动作网络）
        self.policy_conv = nn.Conv2d(64, 2, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * board_width * board_height, board_width * board_height)

        # 价值头（评估网络）
        self.value_conv = nn.Conv2d(64, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(board_width * board_height, 256)
        self.value_fc2 = nn.Linear(256, 1)

        # 移动到指定设备
        self.to(self.device)

        # 优化器和损失函数
        self.optimizer = None
        self.l2_penalty_beta = 1e-4

    def forward(self, x):
        """前向传播"""
        # 输入形状: (batch_size, planes_num, height, width)
        x = F.relu(self.conv_input(x))

        # 通过残差块
        for residual_layer in self.residual_layers:
            x = residual_layer(x)

        # 策略头
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)  # flatten
        policy = F.log_softmax(self.policy_fc(policy), dim=1)

        # 价值头
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)  # flatten
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy, value

    def policy_value(self, state_batch):
        """
        输入一批状态，输出动作概率和状态价值
        """
        self.eval()  # 设置为评估模式
        with torch.no_grad():
            if isinstance(state_batch, np.ndarray):
                state_batch = torch.FloatTensor(state_batch).to(self.device)

            log_act_probs, value = self.forward(state_batch)
            act_probs = torch.exp(log_act_probs)

        return act_probs.cpu().numpy(), value.cpu().numpy()

    def policy_value_fn(self, board):
        """
        为棋盘状态返回动作概率和价值
        """
        legal_positions = board.availables
        current_state = np.ascontiguousarray(
            board.current_state().reshape(-1, self.planes_num, self.board_width, self.board_height)
        )

        act_probs, value = self.policy_value(current_state)
        act_probs = list(zip(legal_positions, act_probs[0][legal_positions]))

        return act_probs, value

    def policy_value_fn_random(self, board):
        """
        使用随机旋转和翻转的策略价值函数（数据增强）
        """
        legal_positions = board.availables
        current_state = np.ascontiguousarray(
            board.current_state().reshape(-1, self.planes_num, self.board_width, self.board_height)
        )

        # 随机旋转和翻转
        rotate_angle = np.random.randint(1, 5)
        flip = np.random.randint(0, 2)
        equi_state = np.array([np.rot90(s, rotate_angle) for s in current_state[0]])
        if flip:
            equi_state = np.array([np.fliplr(s) for s in equi_state])

        # 通过网络
        act_probs, value = self.policy_value(np.array([equi_state]))

        # 恢复旋转和翻转
        equi_mcts_prob = np.flipud(act_probs[0].reshape(self.board_height, self.board_width))
        if flip:
            equi_mcts_prob = np.fliplr(equi_mcts_prob)
        equi_mcts_prob = np.rot90(equi_mcts_prob, 4 - rotate_angle)
        act_probs = np.flipud(equi_mcts_prob).flatten()

        act_probs = list(zip(legal_positions, act_probs[legal_positions]))
        return act_probs, value

    def train_step(self, state_batch, mcts_probs, winner_batch, lr):
        """
        执行一次训练步骤
        """
        self.train()  # 设置为训练模式

        # 设置学习率
        if self.optimizer is None:
            self.optimizer = optim.Adam(self.parameters(), lr=lr, weight_decay=self.l2_penalty_beta)
        else:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

        # 转换为张量
        if isinstance(state_batch, np.ndarray):
            state_batch = torch.FloatTensor(state_batch).to(self.device)
        if isinstance(mcts_probs, np.ndarray):
            mcts_probs = torch.FloatTensor(mcts_probs).to(self.device)
        if isinstance(winner_batch, np.ndarray):
            winner_batch = torch.FloatTensor(winner_batch).to(self.device)

        winner_batch = winner_batch.view(-1, 1)

        # 前向传播
        log_act_probs, value = self.forward(state_batch)

        # 计算损失
        value_loss = F.mse_loss(value, winner_batch)
        policy_loss = -torch.mean(torch.sum(mcts_probs * log_act_probs, dim=1))

        # L2正则化已经在优化器中处理（weight_decay）
        loss = value_loss + policy_loss

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 计算熵（用于监控）
        entropy = -torch.mean(torch.sum(torch.exp(log_act_probs) * log_act_probs, dim=1))

        return loss.item(), entropy.item()

    def save_model(self, model_path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'board_width': self.board_width,
            'board_height': self.board_height,
            'num_blocks': self.num_blocks,
        }, model_path)
        print(f"模型已保存到 {model_path}")

    def load_model(self, model_path):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        print(f"模型已从 {model_path} 加载")

    @classmethod
    def load_from_checkpoint(cls, model_path, use_cuda=True,device=None):
        """从检查点加载模型"""
        checkpoint = torch.load(model_path, map_location='cpu')
        model = cls(
            board_width=checkpoint['board_width'],
            board_height=checkpoint['board_height'],
            num_blocks=checkpoint['num_blocks'],
            use_cuda=use_cuda,
            device=device
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        return model

    def save_numpy(self, save_path='model.npy'):
        """保存为numpy格式（兼容性）"""
        state_dict = self.state_dict()
        numpy_params = []
        for key, param in state_dict.items():
            numpy_params.append(param.cpu().numpy())
        np.save(save_path, numpy_params)
        print(f"模型已保存为numpy格式: {save_path}")

    def get_policy_param_count(self):
        """返回网络参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# 对战网络类（用于评估）
class OpponentNet:
    """对手网络，用于自我对弈评估"""

    def __init__(self, policy_value_net):
        self.net = PolicyValueNet(
            board_width=policy_value_net.board_width,
            board_height=policy_value_net.board_height,
            num_blocks=policy_value_net.num_blocks,
            use_cuda=policy_value_net.device.type == 'cuda'
        )
        # 复制参数
        self.net.load_state_dict(policy_value_net.state_dict())

    def policy_value_fn(self, board):
        """策略价值函数"""
        return self.net.policy_value_fn(board)

    def policy_value_fn_random(self, board):
        """带随机增强的策略价值函数"""
        return self.net.policy_value_fn_random(board)


# 使用示例
if __name__ == "__main__":
    # 创建网络
    net = PolicyValueNet(board_width=15, board_height=15, num_blocks=5)
    print(f"网络参数数量: {net.get_policy_param_count()}")
    print(f"使用设备: {net.device}")

    # 测试前向传播
    batch_size = 4
    test_input = torch.randn(batch_size, 9, 15, 15).to(net.device)
    log_probs, values = net.forward(test_input)
    print(f"策略输出形状: {log_probs.shape}")
    print(f"价值输出形状: {values.shape}")

    # 测试训练步骤
    mcts_probs = torch.randn(batch_size, 15 * 15).to(net.device)
    winners = torch.randn(batch_size, 1).to(net.device)
    loss, entropy = net.train_step(test_input, mcts_probs, winners, lr=0.001)
    print(f"训练损失: {loss:.4f}, 熵: {entropy:.4f}")