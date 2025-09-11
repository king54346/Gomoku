import torch
import torch.nn.functional as F
import numpy as np
import os
import time
import random
from collections import defaultdict, deque
from typing import List, Tuple, Optional, Deque
import logging

from game_board import Board, Game
from mcts_alphaZero import AlphaZeroPlayer
from mcts_random import MCTSPlayer as MCTS_Pure
from net import PolicyValueNet

# 假设这些模块已经实现（需要根据实际情况调整导入）
# from game_board import Board, Game
# from mcts_pure import MCTSPlayer as MCTS_Pure
# from alphazero_mcts_pytorch import AlphaZeroPlayer
# from pytorch_policy_value_net import PolicyValueNet
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

class AlphaZeroTrainer:
    """
    AlphaZero训练管道

    实现了完整的AlphaZero训练流程：
    1. 自我对弈生成训练数据
    2. 数据增强（旋转、翻转）
    3. 神经网络训练
    4. 模型评估
    """

    def __init__(self, board_width: int = 11, board_height: int = 11, n_in_row: int = 5,
                 init_model_path: Optional[str] = None, use_gpu: bool = True):
        """
        初始化训练器

        Args:
            board_width: 棋盘宽度
            board_height: 棋盘高度
            n_in_row: 获胜所需连子数
            init_model_path: 初始模型路径
            use_gpu: 是否使用GPU
        """
        # 游戏参数
        self.board_width = board_width
        self.board_height = board_height
        self.n_in_row = n_in_row

        # 网络架构参数
        self.resnet_blocks = 19  # ResNet块数量
        # 训练超参数
        self.learning_rate = 1e-3
        self.lr_multiplier = 1.0  # 学习率调整因子
        self.momentum = 0.9
        self.weight_decay = 1e-4

        # MCTS参数
        self.n_playout = 400  # 每步的模拟次数
        self.c_puct = 5.0  # UCB公式中的探索参数

        # 训练数据参数
        self.buffer_size = 500000  # 经验回放缓冲区大小
        self.batch_size = 512  # 批量大小
        self.data_buffer: Deque = deque(maxlen=self.buffer_size)

        # 训练控制参数
        self.play_batch_size = 1  # 每次训练前进行的自我对弈局数
        self.check_freq = 50  # 模型评估频率
        self.game_batch_num = 5000000  # 总训练局数
        self.best_win_ratio = 0.0  # 最佳胜率

        # 评估用纯MCTS的模拟次数
        self.pure_mcts_playout_num = 200

        # 设备配置
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        logger.info(f"使用设备: {self.device}")

        # 初始化网络
        self._init_policy_value_net(init_model_path)

        # 初始化游戏环境（需要根据实际情况实现）
        self.board = Board(width=self.board_width, height=self.board_height, n_in_row=self.n_in_row)
        self.game = Game(self.board)


        # 训练统计
        self.train_stats = {
            'total_games': 0,
            'total_time': 0,
            'collect_time': 0,
            'train_time': 0,
            'eval_time': 0
        }

    def _init_policy_value_net(self, init_model_path: Optional[str] = None):
        """初始化策略价值网络"""
        try:
            if init_model_path and os.path.exists(init_model_path):
                # 从检查点加载模型
                logger.info(f"从 {init_model_path} 加载模型")
                self.policy_value_net = PolicyValueNet.load_from_checkpoint(
                    init_model_path, use_cuda=(self.device.type == 'cuda')
                )
            else:
                # 创建新模型
                logger.info("创建新的策略价值网络")
                self.policy_value_net = PolicyValueNet(
                    board_width=self.board_width,
                    board_height=self.board_height,
                    num_blocks=self.resnet_blocks,
                    use_cuda=(self.device.type == 'cuda'),
                )

            # 设置优化器
            self.optimizer = torch.optim.SGD(
                self.policy_value_net.parameters(),
                lr=self.learning_rate,
                momentum=self.momentum,
                weight_decay=self.weight_decay
            )

            # 创建学习率调度器
            self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=1000, gamma=0.95
            )

            # 初始化MCTS玩家
            self.mcts_player = AlphaZeroPlayer(
                policy_value_net=self.policy_value_net,
                c_puct=self.c_puct,
                n_playout=self.n_playout,
                is_selfplay=True
            )

        except Exception as e:
            logger.error(f"初始化网络失败: {e}")
            raise

    def get_equi_data(self, play_data: List[Tuple]) -> List[Tuple]:
        """
        通过旋转和翻转进行数据增强

        对每个训练样本生成8个等价的变换：
        - 4种旋转（0°, 90°, 180°, 270°）
        - 每种旋转再进行水平翻转

        Args:
            play_data: [(state, mcts_prob, winner), ...]

        Returns:
            List[Tuple]: 增强后的数据
        """
        extend_data = []

        for state, mcts_prob, winner in play_data:
            # 重新整形概率分布为棋盘形状
            prob_matrix = mcts_prob.reshape(self.board_height, self.board_width)

            # 4种旋转变换
            for i in range(4):
                # 旋转状态（逆时针旋转90°的i倍）
                equi_state = np.array([np.rot90(s, i) for s in state])

                # 旋转概率分布
                # 先垂直翻转，再旋转，最后再垂直翻转并展平
                equi_prob = np.rot90(np.flipud(prob_matrix), i)
                equi_prob_flat = np.flipud(equi_prob).flatten()

                extend_data.append((equi_state, equi_prob_flat, winner))

                # 水平翻转
                equi_state_flip = np.array([np.fliplr(s) for s in equi_state])
                equi_prob_flip = np.fliplr(equi_prob)
                equi_prob_flip_flat = np.flipud(equi_prob_flip).flatten()

                extend_data.append((equi_state_flip, equi_prob_flip_flat, winner))

        logger.debug(f"数据增强: {len(play_data)} -> {len(extend_data)}")
        return extend_data

    def collect_selfplay_data(self, n_games: int = 1) -> None:
        """
        收集自我对弈数据

        Args:
            n_games: 对弈局数
        """
        for i in range(n_games):
            try:
                # 执行自我对弈（需要实现Game类）
                winner, play_data = self.game.start_self_play(self.mcts_player, is_shown=False)

                # 记录游戏长度
                play_data = list(play_data)[:]
                self.episode_len = len(play_data)

                # 数据增强
                augmented_data = self.get_equi_data(play_data)

                # 添加到缓冲区
                self.data_buffer.extend(augmented_data)

                logger.debug(f"收集到 {len(augmented_data)} 个训练样本")

            except Exception as e:
                logger.error(f"自我对弈数据收集失败: {e}")
                continue

    def policy_update(self) -> Tuple[float, float]:
        """
        更新策略价值网络

        Returns:
            Tuple[float, float]: (平均损失, 平均熵)
        """
        if len(self.data_buffer) < self.batch_size:
            logger.warning("数据缓冲区样本不足，跳过训练")
            return 0.0, 0.0

        # 转换为列表并随机打乱数据
        buffer_list = list(self.data_buffer)
        random.shuffle(buffer_list)

        steps = len(buffer_list) // self.batch_size
        total_loss = 0.0
        total_entropy = 0.0

        logger.info(f"开始训练: 缓冲区大小 {len(buffer_list)}, 训练步数 {steps}")

        for step in range(steps):
            # 获取小批量数据
            start_idx = step * self.batch_size
            end_idx = (step + 1) * self.batch_size
            mini_batch = buffer_list[start_idx:end_idx]

            # 分离数据 - 分别处理每个组件避免形状不一致
            state_batch = []
            mcts_probs_batch = []
            winner_batch = []

            for sample in mini_batch:
                try:
                    state, mcts_prob, winner = sample
                    state_batch.append(state)
                    mcts_probs_batch.append(mcts_prob)
                    winner_batch.append(winner)
                except (ValueError, IndexError) as e:
                    logger.warning(f"跳过无效样本: {e}")
                    continue

            # 检查批次大小
            if len(state_batch) < self.batch_size // 2:
                logger.warning(f"批次 {step} 有效样本不足，跳过")
                continue

            # 转换为numpy数组
            try:
                state_batch = np.array(state_batch)
                mcts_probs_batch = np.array(mcts_probs_batch)
                winner_batch = np.array(winner_batch)
            except Exception as e:
                logger.error(f"数据转换失败: {e}")
                continue

            # 计算训练前的统计信息
            with torch.no_grad():
                old_probs, old_values = self.policy_value_net.policy_value(state_batch)

            # 训练步骤
            loss, entropy = self.policy_value_net.train_step(
                state_batch, mcts_probs_batch, winner_batch, self.learning_rate
            )

            total_loss += loss
            total_entropy += entropy

            # 计算训练后的统计信息
            with torch.no_grad():
                new_probs, new_values = self.policy_value_net.policy_value(state_batch)

                # KL散度
                kl_div = np.mean(np.sum(old_probs * (
                        np.log(old_probs + 1e-10) - np.log(new_probs + 1e-10)
                ), axis=1))

                # 解释方差
                explained_var_old = self._explained_variance(winner_batch, old_values.flatten())
                explained_var_new = self._explained_variance(winner_batch, new_values.flatten())

            # 打印训练信息
            if steps < 10 or step % max(1, steps // 10) == 0:
                logger.info(
                    f"步骤 {step}/{steps}: "
                    f"损失={loss:.4f}, 熵={entropy:.4f}, "
                    f"KL散度={kl_div:.5f}, "
                    f"解释方差 {explained_var_old:.3f}->{explained_var_new:.3f}"
                )

        # 更新学习率
        self.lr_scheduler.step()

        avg_loss = total_loss / steps if steps > 0 else 0.0
        avg_entropy = total_entropy / steps if steps > 0 else 0.0

        return avg_loss, avg_entropy

    def _explained_variance(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算解释方差"""
        var_y = np.var(y_true)
        return 1 - np.var(y_true - y_pred) / var_y if var_y > 0 else 0.0

    def policy_evaluate(self, n_games: int = 10) -> float:
        """
        评估当前策略

        通过与纯MCTS对弈来评估训练进度

        Args:
            n_games: 评估游戏局数

        Returns:
            float: 胜率
        """
        logger.info(f"开始评估: 对弈 {n_games} 局")

        try:

            # 创建当前策略玩家（评估模式，不是自我对弈）
            current_player = AlphaZeroPlayer(
                policy_value_net=self.policy_value_net,
                c_puct=self.c_puct,
                n_playout=self.n_playout,
                is_selfplay=False
            )

            # 创建纯MCTS对手
            pure_mcts_player = MCTS_Pure(
                c_puct=self.c_puct,
                n_playout=self.pure_mcts_playout_num
            )

            # 创建游戏环境
            board = Board(width=self.board_width, height=self.board_height, n_in_row=self.n_in_row)
            game = Game(board)

            # 统计对弈结果
            win_count = defaultdict(int)

            for i in range(n_games):
                try:
                    # 交替先手，确保公平性
                    start_player = i % 2

                    # 开始对弈
                    winner = game.start_play(
                        player1=current_player,
                        player2=pure_mcts_player,
                        start_player=start_player,
                        is_shown=False,
                        print_prob=False
                    )

                    win_count[winner] += 1

                    # 重置玩家状态，清空搜索树
                    current_player.reset_player()
                    pure_mcts_player.reset_player()

                except Exception as e:
                    logger.warning(f"第 {i + 1} 局对弈失败: {e}")
                    continue

            # 计算胜率（player1的胜率，平局算0.5胜）
            win_ratio = (win_count[1] + 0.5 * win_count[-1]) / n_games

            logger.info(
                f"评估结果 - 纯MCTS模拟次数: {self.pure_mcts_playout_num}, "
                f"胜: {win_count[1]}, 负: {win_count[2]}, 平: {win_count[-1]}, "
                f"胜率: {win_ratio:.3f}"
            )

            return win_ratio

        except ImportError as e:
            logger.error(f"导入模块失败: {e}")
            logger.warning("请确保已实现 game_board, mcts_pure, alphazero_mcts_pytorch 模块")
            return 0.0

    def save_model(self, model_path: str, is_best: bool = False) -> None:
        """保存模型"""
        try:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            self.policy_value_net.save_model(model_path)

            if is_best:
                logger.info(f"🎉 保存最佳模型: {model_path}")
            else:
                logger.info(f"保存当前模型: {model_path}")

        except Exception as e:
            logger.error(f"保存模型失败: {e}")

    def run(self) -> None:
        """运行训练管道"""
        logger.info("开始AlphaZero训练")

        # 创建必要的目录
        os.makedirs('tmp', exist_ok=True)
        os.makedirs('model', exist_ok=True)
        os.makedirs('logs', exist_ok=True)

        # 初始化计时器
        start_time = time.time()
        collect_time = 0
        train_time = 0
        eval_time = 0

        try:
            for iteration in range(self.game_batch_num):
                # 1. 收集自我对弈数据
                collect_start = time.time()
                self.collect_selfplay_data(self.play_batch_size)
                collect_time += time.time() - collect_start

                logger.info(
                    f"迭代 {iteration + 1}: 游戏长度 {self.episode_len}, "
                    f"缓冲区大小 {len(self.data_buffer)}"
                )

                # 2. 训练网络（当有足够数据时）
                if len(self.data_buffer) > self.batch_size * 5:
                    train_start = time.time()
                    loss, entropy = self.policy_update()
                    train_time += time.time() - train_start

                    # 打印训练统计
                    total_time = time.time() - start_time
                    logger.info(
                        f"总时间: {total_time / 3600:.2f}h, "
                        f"收集: {collect_time / 3600:.2f}h, "
                        f"训练: {train_time / 3600:.2f}h, "
                        f"评估: {eval_time / 3600:.2f}h"
                    )

                # 3. 定期评估和保存模型
                if (iteration + 1) % self.check_freq == 0:
                    # 保存当前模型
                    self.save_model('tmp/current_policy.pth')

                    # 详细评估（较少频次）
                    if (iteration + 1) % (self.check_freq * 2) == 0:
                        logger.info(f"🔍 第 {iteration + 1} 轮详细评估")

                        eval_start = time.time()
                        win_ratio = self.policy_evaluate(n_games=10)
                        eval_time += time.time() - eval_start

                        # 检查是否是最佳模型
                        if win_ratio > self.best_win_ratio:
                            self.best_win_ratio = win_ratio
                            self.save_model('model/best_policy.pth', is_best=True)

                            # 自适应调整对手强度
                            if self.best_win_ratio >= 1.0 and self.pure_mcts_playout_num < 5000:
                                self.pure_mcts_playout_num += 100
                                self.best_win_ratio = 0.0
                                logger.info(f"🔥 提升对手强度到 {self.pure_mcts_playout_num} 次模拟")

                            if self.pure_mcts_playout_num >= 5000:
                                self.pure_mcts_playout_num = 1000
                                self.best_win_ratio = 0.0
                                logger.info("🔄 重置对手强度")

                # 更新统计信息
                self.train_stats['total_games'] = iteration + 1
                self.train_stats['total_time'] = time.time() - start_time
                self.train_stats['collect_time'] = collect_time
                self.train_stats['train_time'] = train_time
                self.train_stats['eval_time'] = eval_time

        except KeyboardInterrupt:
            logger.info("⏹️ 训练被用户中断")
            self.save_model('tmp/interrupted_policy.pth')

        except Exception as e:
            logger.error(f"❌ 训练过程中出现错误: {e}")
            raise

        finally:
            total_time = time.time() - start_time
            logger.info(f"🏁 训练结束，总耗时: {total_time / 3600:.2f}小时")


def main():
    """主函数：演示训练流程"""
    logger.info("🚀 启动AlphaZero训练")

    # 配置参数
    config = {
        'board_width': 15,
        'board_height': 15,
        'n_in_row': 5,
        'init_model_path': None,  # 或者指定预训练模型路径
        'use_gpu': True
    }

    try:
        # 创建训练器
        trainer = AlphaZeroTrainer(**config)
        # 示例：加载检查点（如果存在）
        checkpoint_paths = [
            'checkpoints/best_model.pth',
            'model/best_policy.pth',
            'tmp/current_policy.pth'
        ]

        for checkpoint_path in checkpoint_paths:
            if os.path.exists(checkpoint_path):
                logger.info(f"发现检查点文件: {checkpoint_path}")
                if trainer.load_checkpoint(checkpoint_path):
                    break
        # 开始训练
        trainer.run()

    except Exception as e:
        logger.error(f"训练失败: {e}")
        raise


if __name__ == '__main__':
    main()
