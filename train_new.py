import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import time
import random
import multiprocessing as mp
import threading
import queue
from collections import defaultdict, deque
from typing import List, Tuple, Optional, Deque
import logging
import pickle
import json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

from game_board import Board, Game
from mcts_alphaZero import AlphaZeroPlayer
from mcts_random import MCTSPlayer as MCTS_Pure
from net import PolicyValueNet

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class DataCollector:
    """数据采集器 - 专门负责自我对弈数据生成"""

    def __init__(self, config: dict, model_path: str = None):
        self.config = config
        self.board_width = config['board_width']
        self.board_height = config['board_height']
        self.n_in_row = config['n_in_row']
        self.n_playout = config.get('n_playout', 400)
        self.c_puct = config.get('c_puct', 5.0)
        self.device = torch.device('cuda' if config.get('use_gpu', True) and torch.cuda.is_available() else 'cpu')

        # 初始化网络和MCTS玩家
        self._init_policy_value_net(model_path)

        # 初始化游戏环境
        self.board = Board(width=self.board_width, height=self.board_height, n_in_row=self.n_in_row)
        self.game = Game(self.board)

    def _init_policy_value_net(self, model_path: str = None):
        """初始化策略价值网络"""
        if model_path and os.path.exists(model_path):
            logger.info(f"数据采集器加载模型: {model_path}")
            self.policy_value_net = PolicyValueNet.load_from_checkpoint(
                model_path, use_cuda=(self.device.type == 'cuda')
            )
        else:
            logger.info("数据采集器创建新网络")
            self.policy_value_net = PolicyValueNet(
                board_width=self.board_width,
                board_height=self.board_height,
                num_blocks=self.config.get('resnet_blocks', 19),
                use_cuda=(self.device.type == 'cuda')
            )

        self.mcts_player = AlphaZeroPlayer(
            policy_value_net=self.policy_value_net,
            c_puct=self.c_puct,
            n_playout=self.n_playout,
            is_selfplay=True
        )

    def update_model(self, model_path: str):
        """更新模型权重"""
        try:
            if os.path.exists(model_path):
                self.policy_value_net.load_model(model_path)
                logger.info(f"数据采集器更新模型: {model_path}")
                return True
        except Exception as e:
            logger.error(f"更新模型失败: {e}")
        return False

    def collect_game_data(self) -> Tuple[int, List[Tuple]]:
        """采集单局游戏数据"""
        try:
            winner, play_data = self.game.start_self_play(self.mcts_player, is_shown=False)
            play_data = list(play_data)[:]
            return winner, play_data
        except Exception as e:
            logger.error(f"采集游戏数据失败: {e}")
            return None, []

    def get_equi_data(self, play_data: List[Tuple]) -> List[Tuple]:
        """数据增强 - 旋转和翻转"""
        extend_data = []

        for state, mcts_prob, winner in play_data:
            prob_matrix = mcts_prob.reshape(self.board_height, self.board_width)

            # 4种旋转变换
            for i in range(4):
                equi_state = np.array([np.rot90(s, i) for s in state])
                equi_prob = np.rot90(np.flipud(prob_matrix), i)
                equi_prob_flat = np.flipud(equi_prob).flatten()
                extend_data.append((equi_state, equi_prob_flat, winner))

                # 水平翻转
                equi_state_flip = np.array([np.fliplr(s) for s in equi_state])
                equi_prob_flip = np.fliplr(equi_prob)
                equi_prob_flip_flat = np.flipud(equi_prob_flip).flatten()
                extend_data.append((equi_state_flip, equi_prob_flip_flat, winner))

        return extend_data


class NetworkTrainer:
    """网络训练器 - 专门负责神经网络训练"""

    def __init__(self, config: dict, init_model_path: str = None):
        self.config = config
        self.board_width = config['board_width']
        self.board_height = config['board_height']
        self.n_in_row = config['n_in_row']

        # 训练超参数
        self.learning_rate = config.get('learning_rate', 1e-3)
        self.momentum = config.get('momentum', 0.9)
        self.weight_decay = config.get('weight_decay', 1e-4)
        self.batch_size = config.get('batch_size', 512)

        # 设备配置
        self.use_gpu = config.get('use_gpu', True)
        self.device = torch.device('cuda' if self.use_gpu and torch.cuda.is_available() else 'cpu')
        self.gpu_count = torch.cuda.device_count() if self.use_gpu else 0

        logger.info(f"训练器使用设备: {self.device}, GPU数量: {self.gpu_count}")

        # 初始化网络
        self._init_policy_value_net(init_model_path)

    def _init_policy_value_net(self, init_model_path: str = None):
        """初始化策略价值网络"""
        if init_model_path and os.path.exists(init_model_path):
            logger.info(f"训练器加载模型: {init_model_path}")
            self.policy_value_net = PolicyValueNet.load_from_checkpoint(
                init_model_path, use_cuda=(self.device.type == 'cuda')
            )
        else:
            logger.info("训练器创建新网络")
            self.policy_value_net = PolicyValueNet(
                board_width=self.board_width,
                board_height=self.board_height,
                num_blocks=self.config.get('resnet_blocks', 19),
                use_cuda=(self.device.type == 'cuda')
            )

        # 获取实际的神经网络模型（兼容不同的属性名）
        self.actual_network = self._get_actual_network()

        # 使用DataParallel进行多GPU训练
        if self.gpu_count > 1:
            logger.info(f"使用DataParallel，GPU数量: {self.gpu_count}")
            self.actual_network = nn.DataParallel(self.actual_network)
            self._set_actual_network(self.actual_network)

        # 设置优化器
        self.optimizer = torch.optim.SGD(
            self.policy_value_net.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=self.weight_decay
        )

        # 学习率调度器
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=1000, gamma=0.95
        )

    def _get_actual_network(self):
        """获取实际的神经网络模型，兼容不同的属性名"""
        # 尝试常见的属性名
        possible_attrs = ['policy_value_net', 'policy_value_fn', 'net', 'model', 'network']

        for attr in possible_attrs:
            if hasattr(self.policy_value_net, attr):
                network = getattr(self.policy_value_net, attr)
                if isinstance(network, nn.Module):
                    logger.info(f"找到网络模型属性: {attr}")
                    return network

        # 如果PolicyValueNet本身就是nn.Module
        if isinstance(self.policy_value_net, nn.Module):
            logger.info("PolicyValueNet本身是nn.Module")
            return self.policy_value_net

        # 如果都找不到，抛出错误
        available_attrs = [attr for attr in dir(self.policy_value_net) if not attr.startswith('_')]
        raise AttributeError(
            f"无法找到PolicyValueNet的网络模型属性。"
            f"可用属性: {available_attrs}"
        )

    def _set_actual_network(self, network):
        """设置实际的神经网络模型"""
        # 尝试设置回原来的属性
        possible_attrs = ['policy_value_net', 'policy_value_fn', 'net', 'model', 'network']

        for attr in possible_attrs:
            if hasattr(self.policy_value_net, attr):
                setattr(self.policy_value_net, attr, network)
                logger.info(f"设置网络模型属性: {attr}")
                return

        # 如果PolicyValueNet本身是网络，则替换整个对象可能不合适
        # 这种情况下我们需要确保DataParallel包装正确应用
        logger.warning("无法设置网络模型属性，可能需要检查PolicyValueNet的实现")

    def train_step(self, training_data: List[Tuple]) -> Tuple[float, float]:
        """执行一步训练"""
        if len(training_data) < self.batch_size:
            logger.warning("训练数据不足，跳过训练")
            return 0.0, 0.0

        # 随机打乱数据
        random.shuffle(training_data)

        steps = len(training_data) // self.batch_size
        total_loss = 0.0
        total_entropy = 0.0

        logger.info(f"开始训练: 数据量 {len(training_data)}, 训练步数 {steps}")

        for step in range(steps):
            # 获取小批量数据
            start_idx = step * self.batch_size
            end_idx = (step + 1) * self.batch_size
            mini_batch = training_data[start_idx:end_idx]

            # 分离数据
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

            # 训练步骤
            loss, entropy = self.policy_value_net.train_step(
                state_batch, mcts_probs_batch, winner_batch, self.learning_rate
            )

            total_loss += loss
            total_entropy += entropy

            # 打印训练信息
            if steps < 10 or step % max(1, steps // 10) == 0:
                logger.info(
                    f"步骤 {step}/{steps}: 损失={loss:.4f}, 熵={entropy:.4f}"
                )

        # 更新学习率
        self.lr_scheduler.step()

        avg_loss = total_loss / steps if steps > 0 else 0.0
        avg_entropy = total_entropy / steps if steps > 0 else 0.0

        return avg_loss, avg_entropy

    def save_model(self, model_path: str):
        """保存模型"""
        try:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)

            # 如果使用了DataParallel，需要保存module
            if hasattr(self.actual_network, 'module'):
                # 临时替换为原始网络进行保存
                original_net = self.actual_network
                self._set_actual_network(original_net.module)
                self.policy_value_net.save_model(model_path)
                self._set_actual_network(original_net)
            else:
                self.policy_value_net.save_model(model_path)
            logger.info(f"保存模型: {model_path}")
        except Exception as e:
            logger.error(f"保存模型失败: {e}")


class ModelEvaluator:
    """模型评估器 - 专门负责模型性能评估"""

    def __init__(self, config: dict):
        self.config = config
        self.board_width = config['board_width']
        self.board_height = config['board_height']
        self.n_in_row = config['n_in_row']
        self.n_playout = config.get('n_playout', 400)
        self.c_puct = config.get('c_puct', 5.0)
        self.pure_mcts_playout_num = config.get('pure_mcts_playout_num', 200)
        self.device = torch.device('cuda' if config.get('use_gpu', True) and torch.cuda.is_available() else 'cpu')

    def evaluate_model(self, model_path: str, n_games: int = 10) -> float:
        """评估模型性能"""
        try:
            # 加载模型
            policy_value_net = PolicyValueNet.load_from_checkpoint(
                model_path, use_cuda=(self.device.type == 'cuda')
            )

            # 创建玩家
            current_player = AlphaZeroPlayer(
                policy_value_net=policy_value_net,
                c_puct=self.c_puct,
                n_playout=self.n_playout,
                is_selfplay=False
            )

            pure_mcts_player = MCTS_Pure(
                c_puct=self.c_puct,
                n_playout=self.pure_mcts_playout_num
            )

            # 创建游戏环境
            board = Board(width=self.board_width, height=self.board_height, n_in_row=self.n_in_row)
            game = Game(board)

            # 统计结果
            win_count = defaultdict(int)

            for i in range(n_games):
                try:
                    start_player = i % 2
                    winner = game.start_play(
                        player1=current_player,
                        player2=pure_mcts_player,
                        start_player=start_player,
                        is_shown=False,
                        print_prob=False
                    )
                    win_count[winner] += 1

                    # 重置玩家状态
                    current_player.reset_player()
                    pure_mcts_player.reset_player()

                except Exception as e:
                    logger.warning(f"第 {i + 1} 局对弈失败: {e}")
                    continue

            # 计算胜率
            win_ratio = (win_count[1] + 0.5 * win_count[-1]) / n_games

            logger.info(
                f"评估结果 - 胜: {win_count[1]}, 负: {win_count[2]}, 平: {win_count[-1]}, "
                f"胜率: {win_ratio:.3f}"
            )

            return win_ratio

        except Exception as e:
            logger.error(f"模型评估失败: {e}")
            return 0.0


class OptimizedAlphaZeroTrainer:
    """优化的AlphaZero训练器 - 采集和训练分离，支持多GPU"""

    def __init__(self, config: dict):
        self.config = config
        self.board_width = config['board_width']
        self.board_height = config['board_height']
        self.n_in_row = config['n_in_row']

        # 训练参数
        self.buffer_size = config.get('buffer_size', 500000)
        self.batch_size = config.get('batch_size', 512)
        self.check_freq = config.get('check_freq', 50)
        self.game_batch_num = config.get('game_batch_num', 5000000)
        self.play_batch_size = config.get('play_batch_size', 10)  # 增加并行采集量

        # 数据缓冲区
        self.data_buffer = deque(maxlen=self.buffer_size)
        self.data_queue = queue.Queue(maxsize=1000)

        # 初始化组件
        self.data_collector = DataCollector(config)
        self.network_trainer = NetworkTrainer(config)
        self.model_evaluator = ModelEvaluator(config)

        # 多进程/多线程控制
        self.num_collectors = config.get('num_collectors', min(4, mp.cpu_count()))
        self.collect_thread_pool = ThreadPoolExecutor(max_workers=self.num_collectors)

        # 统计信息
        self.best_win_ratio = 0.0
        self.train_stats = {
            'total_games': 0,
            'total_time': 0,
            'collect_time': 0,
            'train_time': 0,
            'eval_time': 0
        }

        logger.info(f"初始化训练器 - 数据采集进程数: {self.num_collectors}")

    def collect_data_batch(self, n_games: int):
        """批量采集数据"""
        futures = []

        # 提交采集任务
        for _ in range(n_games):
            future = self.collect_thread_pool.submit(self._collect_single_game)
            futures.append(future)

        # 收集结果
        collected_data = []
        for future in futures:
            try:
                data = future.result(timeout=300)  # 5分钟超时
                if data:
                    collected_data.extend(data)
            except Exception as e:
                logger.warning(f"数据采集任务失败: {e}")

        # 添加到缓冲区
        self.data_buffer.extend(collected_data)
        logger.info(f"批量采集完成: 新增 {len(collected_data)} 个样本，缓冲区大小 {len(self.data_buffer)}")

    def _collect_single_game(self):
        """采集单局游戏数据"""
        try:
            winner, play_data = self.data_collector.collect_game_data()
            if play_data:
                # 数据增强
                augmented_data = self.data_collector.get_equi_data(play_data)
                return augmented_data
        except Exception as e:
            logger.error(f"单局数据采集失败: {e}")
        return []

    def update_collector_models(self, model_path: str):
        """更新所有数据采集器的模型"""
        try:
            self.data_collector.update_model(model_path)
            logger.info("更新数据采集器模型完成")
        except Exception as e:
            logger.error(f"更新数据采集器模型失败: {e}")

    def run(self):
        """运行优化的训练流程"""
        logger.info("开始优化的AlphaZero训练")

        # 创建必要目录
        os.makedirs('tmp', exist_ok=True)
        os.makedirs('model', exist_ok=True)
        os.makedirs('logs', exist_ok=True)

        start_time = time.time()
        collect_time = 0
        train_time = 0
        eval_time = 0

        try:
            for iteration in range(self.game_batch_num):
                # 1. 并行数据采集
                collect_start = time.time()
                self.collect_data_batch(self.play_batch_size)
                collect_time += time.time() - collect_start

                # 2. 网络训练（当有足够数据时）
                if len(self.data_buffer) > self.batch_size * 10:
                    train_start = time.time()

                    # 准备训练数据
                    training_data = list(self.data_buffer)
                    loss, entropy = self.network_trainer.train_step(training_data)

                    train_time += time.time() - train_start

                    logger.info(
                        f"迭代 {iteration + 1}: 损失={loss:.4f}, 熵={entropy:.4f}, "
                        f"缓冲区大小={len(self.data_buffer)}"
                    )

                # 3. 定期评估和保存
                if (iteration + 1) % self.check_freq == 0:
                    # 保存当前模型
                    current_model_path = 'tmp/current_policy.pth'
                    self.network_trainer.save_model(current_model_path)

                    # 更新数据采集器模型
                    self.update_collector_models(current_model_path)

                    # 详细评估
                    if (iteration + 1) % (self.check_freq * 2) == 0:
                        logger.info(f"🔍 第 {iteration + 1} 轮详细评估")

                        eval_start = time.time()
                        win_ratio = self.model_evaluator.evaluate_model(current_model_path, n_games=10)
                        eval_time += time.time() - eval_start

                        # 保存最佳模型
                        if win_ratio > self.best_win_ratio:
                            self.best_win_ratio = win_ratio
                            best_model_path = 'model/best_policy.pth'
                            self.network_trainer.save_model(best_model_path)
                            logger.info(f"🎉 新的最佳模型: 胜率 {win_ratio:.3f}")

                # 打印统计信息
                if (iteration + 1) % 10 == 0:
                    total_time = time.time() - start_time
                    logger.info(
                        f"总时间: {total_time / 3600:.2f}h, "
                        f"采集: {collect_time / 3600:.2f}h, "
                        f"训练: {train_time / 3600:.2f}h, "
                        f"评估: {eval_time / 3600:.2f}h"
                    )

                # 更新统计
                self.train_stats.update({
                    'total_games': iteration + 1,
                    'total_time': time.time() - start_time,
                    'collect_time': collect_time,
                    'train_time': train_time,
                    'eval_time': eval_time
                })

        except KeyboardInterrupt:
            logger.info("⏹️ 训练被用户中断")
            self.network_trainer.save_model('tmp/interrupted_policy.pth')

        except Exception as e:
            logger.error(f"❌ 训练过程中出现错误: {e}")
            raise

        finally:
            # 关闭线程池
            self.collect_thread_pool.shutdown(wait=True)

            total_time = time.time() - start_time
            logger.info(f"🏁 训练结束，总耗时: {total_time / 3600:.2f}小时")


def main():
    """主函数"""
    logger.info("🚀 启动优化的AlphaZero训练")

    # 配置参数
    config = {
        'board_width': 11,
        'board_height': 11,
        'n_in_row': 5,
        'resnet_blocks': 19,
        'learning_rate': 1e-3,
        'momentum': 0.9,
        'weight_decay': 1e-4,
        'n_playout': 400,
        'c_puct': 5.0,
        'buffer_size': 500000,
        'batch_size': 512,
        'play_batch_size': 20,  # 并行采集局数
        'check_freq': 50,
        'game_batch_num': 5000000,
        'pure_mcts_playout_num': 200,
        'num_collectors': 4,  # 数据采集线程数
        'use_gpu': True
    }

    try:
        # 创建优化的训练器
        trainer = OptimizedAlphaZeroTrainer(config)

        # 开始训练
        trainer.run()

    except Exception as e:
        logger.error(f"训练失败: {e}")
        raise


if __name__ == '__main__':
    main()