import numpy as np
import copy
import math
import torch
from typing import List, Tuple, Optional, Dict, Any, Callable
import logging
import torch.nn.functional as F
# 配置日志
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

class TreeNode:
    """
    AlphaZero MCTS树中的节点

    每个节点追踪自己的价值Q、先验概率P、访问次数和UCB分数
    """

    def __init__(self, parent: Optional['TreeNode'], prior_p: float):
        """
        初始化树节点

        Args:
            parent: 父节点
            prior_p: 先验概率
        """
        self._parent = parent
        self._children: Dict[int, 'TreeNode'] = {}  # 动作 -> 子节点映射
        self._n_visits = 0  # 访问次数
        self._Q = 0.0  # 平均价值
        self._u = 0.0  # UCB bonus
        self._P = prior_p  # 先验概率

    def expand(self, action_priors: List[Tuple[int, float]], add_noise: bool = False) -> None:
        """
        扩展树，创建新的子节点

        Args:
            action_priors: (动作, 先验概率) 的列表
            add_noise: 是否添加Dirichlet噪声（用于自我对弈）
        """
        if add_noise:
            # 自我对弈时添加Dirichlet噪声增加探索
            action_priors = list(action_priors)
            length = len(action_priors)

            if length > 0:
                # 根据棋盘大小调整Dirichlet参数
                # 对于较大的棋盘（如19x19围棋），使用较小的α值（如0.03）
                # 对于较小的棋盘（如11x11五子棋），使用较大的α值（如0.3）
                alpha = 0.3  # 可根据具体游戏调整
                dirichlet_noise = np.random.dirichlet(alpha * np.ones(length))

                # 混合先验概率和噪声，论文中使用0.75和0.25的权重
                noise_weight = 0.25
                prior_weight = 0.75

                for i, (action, prob) in enumerate(action_priors):
                    if action not in self._children:
                        mixed_prob = prior_weight * prob + noise_weight * dirichlet_noise[i]
                        self._children[action] = TreeNode(self, mixed_prob)
        else:
            # 正常扩展，不添加噪声
            for action, prob in action_priors:
                if action not in self._children:
                    self._children[action] = TreeNode(self, prob)

    def select(self, c_puct: float) -> Tuple[int, 'TreeNode']:
        """
        选择UCB值最大的子节点

        Args:
            c_puct: UCB公式中的探索参数

        Returns:
            Tuple[int, TreeNode]: (动作, 子节点)
        """
        if not self._children:
            raise ValueError("Cannot select from leaf node")

        return max(self._children.items(),
                   key=lambda item: item[1].get_value(c_puct))

    def update(self, leaf_value: float) -> None:
        """
        更新节点值

        Args:
            leaf_value: 叶子节点评估值
        """
        self._n_visits += 1
        # 增量更新Q值：Q = Q + (leaf_value - Q) / n_visits
        self._Q += (leaf_value - self._Q) / self._n_visits

    def update_recursive(self, leaf_value: float) -> None:
        """
        递归更新所有祖先节点

        Args:
            leaf_value: 叶子节点值
        """
        # 如果不是根节点，先更新父节点（值取负号切换视角）
        if self._parent:
            self._parent.update_recursive(-leaf_value)
        self.update(leaf_value)

    def get_value(self, c_puct: float) -> float:
        """
        计算UCB值

        UCB = Q + c_puct * P * sqrt(parent_visits) / (1 + visits)

        Args:
            c_puct: 探索vs利用平衡参数

        Returns:
            float: UCB值
        """
        if self._parent is None:
            self._u = 0
        else:
            self._u = (c_puct * self._P *
                       math.sqrt(self._parent._n_visits) / (1 + self._n_visits))
        return self._Q + self._u

    def is_leaf(self) -> bool:
        """检查是否为叶子节点"""
        return len(self._children) == 0

    def is_root(self) -> bool:
        """检查是否为根节点"""
        return self._parent is None

    @property
    def visit_count(self) -> int:
        """访问次数"""
        return self._n_visits

    @property
    def Q_value(self) -> float:
        """Q值"""
        return self._Q


class AlphaZeroMCTS:
    """
    AlphaZero的MCTS实现

    与标准MCTS的主要区别：
    1. 使用神经网络代替随机rollout
    2. 在自我对弈时添加Dirichlet噪声
    3. 使用温度参数控制探索
    """

    def __init__(self, policy_value_net, c_puct: float = 5.0, n_playout: int = 400,
                 is_selfplay: bool = False):
        """
        初始化AlphaZero MCTS

        Args:
            policy_value_net: 策略价值网络（PyTorch模型）
            c_puct: UCB公式中的探索参数
            n_playout: 模拟次数
            is_selfplay: 是否为自我对弈模式
        """
        self._root = TreeNode(None, 1.0)
        self._policy_value_net = policy_value_net
        self._c_puct = c_puct
        self._n_playout = n_playout
        self._is_selfplay = is_selfplay

    def _policy_value_fn(self, state) -> Tuple[List[Tuple[int, float]], float]:
        """
        使用神经网络获取策略和价值

        Args:
            state: 游戏状态

        Returns:
            Tuple: (动作概率列表, 状态价值)
        """
        if self._is_selfplay:
            # 自我对弈时使用随机增强
            return self._policy_value_net.policy_value_fn_random(state)
        else:
            # 正常对弈时使用确定性预测
            return self._policy_value_net.policy_value_fn(state)

    def _playout(self, state) -> None:
        """
        执行一次从根到叶的搜索

        与标准MCTS的区别：
        1. 使用神经网络评估叶子节点，不进行rollout
        2. 在自我对弈时添加Dirichlet噪声

        Args:
            state: 游戏状态的副本
        """
        node = self._root

        # Selection: 选择阶段 - 使用UCB从根节点选择到叶子节点
        while not node.is_leaf():
            action, node = node.select(self._c_puct)
            state.do_move(action)

        # Evaluation: 评估阶段 - 使用神经网络评估
        action_probs, leaf_value = self._policy_value_fn(state)

        # 检查游戏是否结束
        end, winner = state.game_end()
        if not end:
            # Expansion: 扩展阶段 - 游戏未结束，扩展节点
            node.expand(action_probs, add_noise=self._is_selfplay)
        else:
            # 游戏结束，使用真实结果而不是网络评估
            current_player = state.get_current_player()
            if winner == -1:  # 平局
                leaf_value = 0.0
            else:
                leaf_value = 1.0 if winner == current_player else -1.0

        # Backpropagation: 反向传播阶段
        node.update_recursive(-leaf_value)

    def get_move_visits(self, state) -> Tuple[List[int], List[int]]:
        """
        运行所有playout并返回动作和访问次数

        Args:
            state: 当前游戏状态

        Returns:
            Tuple[List[int], List[int]]: (动作列表, 访问次数列表)
        """
        # 执行指定次数的模拟
        for _ in range(self._n_playout):
            state_copy = copy.deepcopy(state)
            self._playout(state_copy)

        # 收集根节点的访问统计
        act_visits = [(act, node._n_visits)
                      for act, node in self._root._children.items()]

        if not act_visits:
            return [], []

        acts, visits = zip(*act_visits)
        return list(acts), list(visits)

    def update_with_move(self, last_move: int) -> None:
        """
        根据移动更新树，保留子树

        Args:
            last_move: 上一步移动
        """
        if last_move in self._root._children:
            # 移动到对应的子节点，保留子树
            self._root = self._root._children[last_move]
            self._root._parent = None
        else:
            # 创建新的根节点
            self._root = TreeNode(None, 1.0)

    def get_tree_stats(self) -> Dict[str, Any]:
        """获取树的统计信息"""
        stats = {
            'root_visits': self._root._n_visits,
            'root_Q': self._root._Q,
            'num_children': len(self._root._children),
            'children_stats': {}
        }

        for action, child in self._root._children.items():
            stats['children_stats'][action] = {
                'visits': child._n_visits,
                'Q_value': child._Q,
                'prior_prob': child._P,
                'UCB_value': child.get_value(self._c_puct)
            }

        return stats

    def __str__(self) -> str:
        return f"AlphaZero MCTS(c_puct={self._c_puct}, n_playout={self._n_playout})"


class AlphaZeroPlayer:
    """
    基于AlphaZero MCTS的AI玩家

    实现了AlphaZero论文中的温度控制策略：
    - 前几步使用温度τ=1，增加探索
    - 后续步骤使用τ→0，选择最优动作
    """

    def __init__(self, policy_value_net, c_puct: float = 5.0, n_playout: int = 400,
                 is_selfplay: bool = False, first_n_moves: int = 12):
        """
        初始化AlphaZero玩家

        Args:
            policy_value_net: 策略价值网络
            c_puct: MCTS探索参数
            n_playout: 模拟次数
            is_selfplay: 是否为自我对弈
            first_n_moves: 前几步使用高温度的移动数
        """
        self._is_selfplay = is_selfplay
        self.policy_value_net = policy_value_net
        self.first_n_moves = first_n_moves
        self.player = None

        # 根据论文，前30步使用τ=1，这里根据棋盘大小调整
        # 对于11x11棋盘使用12步，19x19可以使用30步

        self.mcts = AlphaZeroMCTS(
            policy_value_net=policy_value_net,
            c_puct=c_puct,
            n_playout=n_playout,
            is_selfplay=is_selfplay
        )

    def set_player_ind(self, player_id: int) -> None:
        """设置玩家ID"""
        self.player = player_id

    def reset_player(self) -> None:
        """重置玩家状态"""
        self.mcts.update_with_move(-1)

    def get_action(self, board,is_selfplay, temp: Optional[float] = None,
                   return_prob: bool = True, print_probs_value: bool = False) -> Tuple[int, Optional[np.ndarray]]:
        """
        获取动作

        Args:
            board: 游戏棋盘
            temp: 温度参数（如果None则自动根据步数决定）
            return_prob: 是否返回概率分布
            print_probs_value: 是否打印统计信息

        Returns:
            Tuple[int, Optional[np.ndarray]]: (动作, 概率分布)
        """
        sensible_moves = board.availables
        move_probs = np.zeros(board.width * board.height)

        if len(sensible_moves) == 0:
            logger.warning("No available moves on board")
            return -1, move_probs if return_prob else None

        # 获取当前移动数
        current_move = board.width * board.height - len(board.availables)

        # 确定温度参数
        if temp is None:
            if current_move <= self.first_n_moves:
                temp = 1.0  # 前几步使用高温度增加探索
            else:
                temp = 1e-3  # 后续使用低温度选择最优动作

        if self._is_selfplay:
            # 自我对弈模式
            acts, visits = self.mcts.get_move_visits(board)

            if acts and visits:
                # 使用访问次数计算概率分布
                visits_array = torch.tensor(visits, dtype=torch.float32)
                probs = F.softmax((1.0 / temp) * torch.log(visits_array + 1e-10), dim=0)
                # 根据概率采样动作
                selected_index = torch.multinomial(probs, num_samples=1, replacement=True).item()
                move = acts[selected_index]
                self.mcts.update_with_move(move)

                # 返回温度为1的概率分布用于训练
                if return_prob:
                    train_probs = F.softmax(1.0 / 1.0 * torch.log(visits_array + 1e-10), dim=0)
                    for i, act in enumerate(acts):
                        if act < len(move_probs):
                            move_probs[act] = train_probs[i]
            else:
                move = sensible_moves[0]
        else:
            # 正常对弈模式
            # 先更新树（对手的移动）
            if hasattr(board, 'last_move') and board.last_move != -1:
                self.mcts.update_with_move(board.last_move)

            acts, visits = self.mcts.get_move_visits(board)

            if acts and visits:
                visits_array = torch.tensor(visits, dtype=torch.float32)
                probs = F.softmax((1.0 / temp) * torch.log(visits_array + 1e-10), dim=0)
                selected_index = torch.multinomial(probs, num_samples=1, replacement=True).item()
                move = acts[selected_index]
                self.mcts.update_with_move(move)

                if return_prob:
                    for i, act in enumerate(acts):
                        if act < len(move_probs):
                            move_probs[act] = probs[i]
            else:
                move = sensible_moves[0]

        # 打印调试信息
        if print_probs_value and acts and visits:
            try:
                # 获取网络评估
                action_probs, value = self.policy_value_net.policy_value_fn(board)
                print('-' * 10)
                print(f'网络评估价值: {value}')
                print(f'当前移动数: {current_move}, 温度: {temp}')

                # 打印概率矩阵
                if return_prob:
                    probs_matrix = move_probs.reshape((board.width, board.height))[::-1, :]
                    print('动作概率分布:')
                    for row in probs_matrix:
                        for prob in row:
                            print(f"{prob:6.3f}", end='')
                        print()

                # 打印MCTS统计
                stats = self.mcts.get_tree_stats()
                print(f'MCTS统计: 根节点访问{stats["root_visits"]}次, Q值{float(stats["root_Q"]):.3f}')

            except Exception as e:
                logger.warning(f"打印统计信息时出错: {e}")

        if return_prob:
            return move, move_probs
        else:
            return move, None

    def __str__(self) -> str:
        return f"AlphaZero Player {self.player}"


# 温度控制辅助函数
def get_temperature_schedule(move_number: int, first_n_moves: int = 12,
                             high_temp: float = 1.0, low_temp: float = 1e-3) -> float:
    """
    获取基于移动数的温度调度

    Args:
        move_number: 当前移动数
        first_n_moves: 使用高温度的前几步
        high_temp: 高温度值
        low_temp: 低温度值

    Returns:
        float: 当前应使用的温度
    """
    if move_number <= first_n_moves:
        return high_temp
    else:
        return low_temp


# 使用示例和测试
if __name__ == "__main__":
    # 简化的测试用例
    class MockPolicyValueNet:
        """模拟的策略价值网络"""

        def __init__(self):
            self.board_width = 3
            self.board_height = 3

        def policy_value_fn(self, board):
            """返回均匀概率分布和随机价值"""
            availables = board.availables
            if not availables:
                return [], 0.0

            prob = 1.0 / len(availables)
            action_probs = [(action, prob) for action in availables]
            value = np.random.uniform(-1, 1)
            return action_probs, value

        def policy_value_fn_random(self, board):
            """带随机增强的版本"""
            return self.policy_value_fn(board)


    class MockBoard:
        """模拟棋盘"""

        def __init__(self):
            self.width = 3
            self.height = 3
            self.availables = list(range(9))
            self.last_move = -1
            self.moves = []

        def do_move(self, move):
            if move in self.availables:
                self.availables.remove(move)
                self.moves.append(move)
                self.last_move = move

        def game_end(self):
            return len(self.availables) == 0, 1 if len(self.moves) % 2 == 1 else 2

        def get_current_player(self):
            return 1 if len(self.moves) % 2 == 0 else 2


    # 测试AlphaZero玩家
    print("测试AlphaZero玩家...")

    # 创建模拟网络和玩家
    mock_net = MockPolicyValueNet()
    player = AlphaZeroPlayer(
        policy_value_net=mock_net,
        c_puct=5.0,
        n_playout=50,  # 减少模拟次数以便快速测试
        is_selfplay=True,
        first_n_moves=3
    )
    player.set_player_ind(1)

    # 测试游戏
    board = MockBoard()

    for i in range(3):
        print(f"\n--- 第{i + 1}步 ---")
        move, probs = player.get_action(
            board,
            is_selfplay=True,
            return_prob=True,
            print_probs_value=True
        )
        print(f"选择动作: {move}")

        # 执行移动
        board.do_move(move)
        print(f"剩余可用动作: {board.availables}")

        # 检查游戏是否结束
        end, winner = board.game_end()
        if end:
            print(f"游戏结束！获胜者: {winner}")
            break

    print("\nAlphaZero MCTS测试完成！")