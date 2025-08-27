import numpy as np
import copy
import math
from operator import itemgetter
from collections import defaultdict
from typing import List, Tuple, Optional, Dict, Any
import logging

# 配置日志
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


def random_rollout_policy(board) -> List[Tuple[int, float]]:
    """
    随机rollout策略函数
    在rollout阶段使用的粗糙但快速的策略

    Args:
        board: 游戏棋盘状态

    Returns:
        List[Tuple[int, float]]: (动作, 概率) 的列表
    """
    if not board.availables:
        return []

    # 为所有可用动作分配随机概率
    action_probs = np.random.rand(len(board.availables))
    return list(zip(board.availables, action_probs))


def uniform_policy_value(board) -> Tuple[List[Tuple[int, float]], float]:
    """
    均匀策略价值函数
    为纯MCTS返回均匀概率和0分数

    Args:
        board: 游戏棋盘状态

    Returns:
        Tuple: (动作概率列表, 状态价值)
    """
    if not board.availables:
        return [], 0

    # 为所有可用动作分配相等概率
    uniform_prob = 1.0 / len(board.availables)
    action_probs = [(action, uniform_prob) for action in board.availables]
    return action_probs, 0


class TreeNode:
    """
    MCTS树中的节点

    每个节点追踪自己的价值Q、先验概率P和访问次数调整的UCB分数u
    """

    def __init__(self, parent: Optional['TreeNode'], prior_p: float):
        """
        初始化树节点

        Args:
            parent: 父节点
            prior_p: 先验概率
        """
        self._parent = parent
        self._children: Dict[int, 'TreeNode'] = {}  # 动作 -> 子节点的映射
        self._n_visits = 0  # 访问次数
        self._Q = 0.0  # 平均价值
        self._u = 0.0  # UCB bonus
        self._P = prior_p  # 先验概率

    def expand(self, action_priors: List[Tuple[int, float]]) -> None:
        """
        扩展树，创建新的子节点

        Args:
            action_priors: (动作, 先验概率) 的列表
        """
        for action, prob in action_priors:
            if action not in self._children:
                self._children[action] = TreeNode(self, prob)

    def select(self, c_puct: float) -> Tuple[int, 'TreeNode']:
        """
        在子节点中选择具有最大UCB值的动作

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
        从叶子节点评估更新节点值

        Args:
            leaf_value: 从当前玩家视角的子树评估值
        """
        self._n_visits += 1
        # 更新Q值：使用增量平均公式
        self._Q += (leaf_value - self._Q) / self._n_visits

    def update_recursive(self, leaf_value: float) -> None:
        """
        递归更新所有祖先节点

        Args:
            leaf_value: 叶子节点值
        """
        # 如果不是根节点，先更新父节点（注意值要取负）
        if self._parent:
            self._parent.update_recursive(-leaf_value)
        self.update(leaf_value)

    def get_value(self, c_puct: float) -> float:
        """
        计算并返回节点的UCB值

        UCB = Q + c_puct * P * sqrt(parent_visits) / (1 + visits)

        Args:
            c_puct: 控制探索vs利用平衡的参数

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

    def get_children_stats(self) -> Dict[int, Dict[str, Any]]:
        """获取所有子节点的统计信息"""
        stats = {}
        for action, child in self._children.items():
            stats[action] = {
                'visits': child._n_visits,
                'Q_value': child._Q,
                'prior_prob': child._P,
                'UCB_value': child.get_value(5.0)  # 使用默认c_puct
            }
        return stats


class MCTS:
    """
    蒙特卡洛树搜索实现

    核心算法包含四个步骤：
    1. Selection: 从根节点开始，使用UCB选择最优路径到叶子节点
    2. Expansion: 如果叶子节点不是终止状态，扩展一个或多个子节点
    3. Simulation: 从新节点开始随机模拟到游戏结束
    4. Backpropagation: 将模拟结果反向传播更新路径上的所有节点
    """

    def __init__(self, policy_value_fn, c_puct: float = 5.0, n_playout: int = 400,
                 rollout_limit: int = 1000):
        """
        初始化MCTS

        Args:
            policy_value_fn: 策略价值函数，输入棋盘状态，输出动作概率和状态价值
            c_puct: UCB公式中的探索参数，越大越偏向探索
            n_playout: 模拟次数
            rollout_limit: rollout的最大步数限制
        """
        self._root = TreeNode(parent=None, prior_p=1.0)
        self._policy = policy_value_fn
        self._c_puct = c_puct
        self._n_playout = n_playout
        self._rollout_limit = rollout_limit

    def _playout(self, state) -> None:
        """
        执行一次从根到叶的搜索

        Steps:
        1. Selection: 使用UCB从根节点选择到叶子节点
        2. Expansion: 扩展叶子节点（如果游戏未结束）
        3. Simulation: rollout到游戏结束
        4. Backpropagation: 反向传播结果

        Args:
            state: 游戏状态的副本（会被就地修改）
        """
        node = self._root

        # 1. Selection: 选择阶段
        while not node.is_leaf():
            action, node = node.select(self._c_puct)
            state.do_move(action)

        # 2. Expansion: 扩展阶段
        action_probs, leaf_value = self._policy(state)

        # 检查游戏是否结束
        end, winner = state.game_end()
        if not end:
            # 游戏未结束，扩展节点
            node.expand(action_probs)
            # 3. Simulation: 模拟阶段
            leaf_value = self._evaluate_rollout(state)
        else:
            # 游戏结束，直接使用结果
            current_player = state.get_current_player()
            if winner == -1:  # 平局
                leaf_value = 0
            else:
                leaf_value = 1 if winner == current_player else -1

        # 4. Backpropagation: 反向传播
        node.update_recursive(-leaf_value)

    def _evaluate_rollout(self, state) -> float:
        """
        使用rollout策略模拟到游戏结束

        Args:
            state: 当前游戏状态

        Returns:
            float: +1(当前玩家胜), -1(对手胜), 0(平局)
        """
        player = state.get_current_player()

        for i in range(self._rollout_limit):
            end, winner = state.game_end()
            if end:
                break

            # 使用随机策略选择动作
            action_probs = random_rollout_policy(state)
            if not action_probs:
                break

            # 选择概率最高的动作
            max_action = max(action_probs, key=itemgetter(1))[0]
            state.do_move(max_action)
        else:
            # 达到步数限制，记录警告
            logger.warning("Rollout reached move limit")
            return 0

        # 返回结果
        if winner == -1:  # 平局
            return 0
        else:
            return 1 if winner == player else -1

    def get_move(self, state) -> int:
        """
        运行所有playout并返回访问次数最多的动作

        Args:
            state: 当前游戏状态

        Returns:
            int: 选择的动作
        """
        # 执行指定次数的模拟
        for _ in range(self._n_playout):
            state_copy = copy.deepcopy(state)
            self._playout(state_copy)

        # 返回访问次数最多的动作
        if not self._root._children:
            raise ValueError("No valid moves available")

        return max(self._root._children.items(),
                   key=lambda item: item[1]._n_visits)[0]

    def get_move_probs(self, state, temp: float = 1e-3) -> Tuple[List[int], np.ndarray]:
        """
        获取基于访问次数的动作概率分布

        Args:
            state: 当前游戏状态
            temp: 温度参数，控制概率分布的尖锐程度

        Returns:
            Tuple[List[int], np.ndarray]: (动作列表, 概率分布)
        """
        # 执行MCTS搜索
        for _ in range(self._n_playout):
            state_copy = copy.deepcopy(state)
            self._playout(state_copy)

        # 计算基于访问次数的概率
        act_visits = []
        acts = []

        for act, node in self._root._children.items():
            acts.append(act)
            act_visits.append(node._n_visits)

        if not act_visits:
            return [], np.array([])

        act_probs = np.array(act_visits, dtype=np.float64)  # 使用float64避免溢出

        if temp < 1e-3:
            # 温度接近0，选择贪心策略
            max_indices = np.where(act_probs == np.max(act_probs))[0]
            act_probs = np.zeros_like(act_probs)
            act_probs[max_indices] = 1.0 / len(max_indices)
        else:
            # 使用温度缩放，添加数值稳定性处理
            # 先进行log变换避免溢出
            log_act_probs = np.log(act_probs + 1e-10) / temp  # 加小值避免log(0)
            # 减去最大值提高数值稳定性
            log_act_probs = log_act_probs - np.max(log_act_probs)
            # 转换回概率空间
            act_probs = np.exp(log_act_probs)
            act_probs = act_probs / np.sum(act_probs)

        return acts, act_probs

    def update_with_move(self, last_move: int) -> None:
        """
        根据上一步移动更新树，保留子树

        Args:
            last_move: 上一步的移动
        """
        if last_move in self._root._children:
            # 移动到对应的子节点
            self._root = self._root._children[last_move]
            self._root._parent = None
        else:
            # 创建新的根节点
            self._root = TreeNode(None, 1.0)

    def get_tree_stats(self) -> Dict[str, Any]:
        """获取树的统计信息"""
        return {
            'root_visits': self._root._n_visits,
            'root_Q': self._root._Q,
            'num_children': len(self._root._children),
            'children_stats': self._root.get_children_stats()
        }

    def __str__(self) -> str:
        return f"MCTS(c_puct={self._c_puct}, n_playout={self._n_playout})"


class MCTSPlayer:
    """
    基于MCTS的AI玩家
    """

    def __init__(self, policy_value_fn=None, c_puct: float = 5.0,
                 n_playout: int = 400, is_selfplay: bool = False):
        """
        初始化MCTS玩家

        Args:
            policy_value_fn: 策略价值函数，如果None则使用均匀策略
            c_puct: MCTS探索参数
            n_playout: 模拟次数
            is_selfplay: 是否用于自我对弈
        """
        if policy_value_fn is None:
            policy_value_fn = uniform_policy_value

        self.mcts = MCTS(policy_value_fn, c_puct, n_playout)
        self.player = None
        self.is_selfplay = is_selfplay

    def set_player_ind(self, player_id: int) -> None:
        """设置玩家ID"""
        self.player = player_id

    def reset_player(self) -> None:
        """重置玩家状态"""
        self.mcts.update_with_move(-1)

    def get_action(self, board,is_selfplay, temp: float = 1e-3,
                   return_prob: bool = False, print_probs_value: bool = False) -> Tuple[int, Optional[np.ndarray]]:
        """
        获取动作

        Args:
            board: 游戏棋盘
            temp: 温度参数（自我对弈时使用）
            return_prob: 是否返回概率分布
            print_probs_value: 是否打印统计信息

        Returns:
            Tuple[int, Optional[np.ndarray]]: (动作, 概率分布)
        """
        sensible_moves = board.availables
        move_probs = np.zeros(board.width * board.height)

        if len(sensible_moves) > 0:
            # 更新树（复用之前的搜索结果）
            if hasattr(board, 'last_move') and board.last_move != -1:
                self.mcts.update_with_move(board.last_move)

            if self.is_selfplay:
                # 自我对弈：返回概率分布用于训练
                acts, probs = self.mcts.get_move_probs(board, temp)
                if acts and len(probs) > 0:
                    # 确保索引不会越界
                    valid_acts = [act for act in acts if act < len(move_probs)]
                    if valid_acts:
                        move_probs[valid_acts] = probs[:len(valid_acts)]

                if temp < 1e-3 and acts:
                    # 贪心选择
                    max_prob_idx = np.argmax(probs)
                    move = acts[max_prob_idx]
                elif acts:
                    # 根据概率采样，添加少量噪声
                    try:
                        move = np.random.choice(acts, p=probs)
                    except ValueError:
                        # 如果概率有问题，回退到第一个动作
                        move = acts[0]
                else:
                    move = sensible_moves[0]
            else:
                # 正常对弈：选择最佳动作
                move = self.mcts.get_move(board)
                if return_prob:
                    acts, probs = self.mcts.get_move_probs(board, temp)
                    if acts and len(probs) > 0:
                        valid_acts = [act for act in acts if act < len(move_probs)]
                        if valid_acts:
                            move_probs[valid_acts] = probs[:len(valid_acts)]

            # 更新树
            self.mcts.update_with_move(move)

            # 打印统计信息
            if print_probs_value:
                stats = self.mcts.get_tree_stats()
                print(f"MCTS Stats: {stats}")
        else:
            logger.warning("No available moves on board")
            move = -1

        if self.is_selfplay or return_prob:
            return move, move_probs
        else:
            return move, None

    def __str__(self) -> str:
        return f"MCTS Player {self.player}"


# 使用示例和测试
if __name__ == "__main__":
    # 模拟一个简单的游戏板类进行测试
    class MockBoard:
        def __init__(self):
            self.availables = [0, 1, 2, 3, 4]
            self.last_move = -1
            self.width = 3
            self.height = 3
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


    # 测试MCTS玩家
    print("测试MCTS玩家...")
    player = MCTSPlayer(c_puct=5.0, n_playout=100)
    player.set_player_ind(1)

    board = MockBoard()
    move, probs = player.get_action(board, temp=1.0, return_prob=True, print_probs_value=True)
    print(f"选择的动作: {move}")
    if probs is not None:
        non_zero_indices = np.nonzero(probs)[0]
        print(f"非零概率的位置: {non_zero_indices}")
        print(f"对应概率值: {probs[non_zero_indices]}")
    else:
        print("概率分布: None")