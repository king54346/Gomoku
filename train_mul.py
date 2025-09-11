import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
import numpy as np
import os
import time
import random
import pickle
import queue
import threading
from collections import defaultdict, deque
from typing import List, Tuple, Optional, Deque, Dict, Any
import logging
import gc  # 添加垃圾回收
from game_board import Board, Game
from mcts_alphaZero import AlphaZeroPlayer
from mcts_random import MCTSPlayer as MCTS_Pure
from net import PolicyValueNet

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class MultiProcessAlphaZeroTrainer:
    """
    多进程AlphaZero训练器

    架构：
    - 主进程：协调和模型保存
    - 训练进程：单独进行神经网络训练
    - 收集进程：每个GPU上运行多个模型实例进行自我对弈数据收集
    """

    def __init__(self, board_width: int = 11, board_height: int = 11, n_in_row: int = 5,
                 init_model_path: Optional[str] = None,
                 num_gpus: int = 1, models_per_gpu: int = 2,
                 data_queue_size: int = 10000):
        """
        初始化多进程训练器

        Args:
            board_width: 棋盘宽度
            board_height: 棋盘高度
            n_in_row: 获胜所需连子数
            init_model_path: 初始模型路径
            num_gpus: GPU数量
            models_per_gpu: 每个GPU上的模型数量
            data_queue_size: 数据队列大小
        """
        # 游戏参数
        self.board_width = board_width
        self.board_height = board_height
        self.n_in_row = n_in_row

        # 多进程参数
        self.num_gpus = num_gpus
        self.models_per_gpu = models_per_gpu
        self.total_collectors = num_gpus * models_per_gpu

        # 网络架构参数
        self.resnet_blocks = 19

        # 训练超参数
        self.learning_rate = 1e-3
        self.lr_multiplier = 1.0
        self.momentum = 0.9
        self.weight_decay = 1e-4

        # MCTS参数
        self.n_playout = 400
        self.c_puct = 5.0

        # 训练数据参数
        self.buffer_size = 500000
        self.batch_size = 512

        # 训练控制参数
        self.check_freq = 50
        self.game_batch_num = 5000000
        self.best_win_ratio = 0.0
        self.pure_mcts_playout_num = 200

        # 模型路径
        self.init_model_path = init_model_path
        self.current_model_path = 'tmp/current_policy.pth'
        self.best_model_path = 'model/best_policy.pth'

        # 创建必要目录
        os.makedirs('tmp', exist_ok=True)
        os.makedirs('model', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        os.makedirs('checkpoints', exist_ok=True)

        # 进程间通信 - 使用简单的队列，避免复杂对象
        self.data_queue = mp.Queue(maxsize=data_queue_size)
        self.model_update_flag = mp.Value('i', 0)  # 使用简单的整数标志
        self.stop_flag = mp.Value('i', 0)

        # 共享统计信息 - 使用简单类型
        self.total_games_counter = mp.Value('i', 0)
        self.total_episodes_counter = mp.Value('i', 0)

    def _create_policy_value_net(self, device_id: Optional[int] = None) -> PolicyValueNet:
        """创建策略价值网络实例"""
        if device_id is not None:
            device = torch.device(f'cuda:{device_id}')
        else:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if self.init_model_path and os.path.exists(self.init_model_path):
            try:
                net = PolicyValueNet.load_from_checkpoint(
                    self.init_model_path, use_cuda=(device.type == 'cuda'),device=device
                )
                logger.info(f"从 {self.init_model_path} 加载模型")
            except Exception as e:
                logger.warning(f"加载初始模型失败: {e}, 创建新模型")
                net = PolicyValueNet(
                    board_width=self.board_width,
                    board_height=self.board_height,
                    num_blocks=self.resnet_blocks,
                    use_cuda=(device.type == 'cuda')
                    ,device=device
                )
        else:
            net = PolicyValueNet(
                board_width=self.board_width,
                board_height=self.board_height,
                num_blocks=self.resnet_blocks,
                use_cuda=(device.type == 'cuda')
                ,device=device
            )

        return net
    # 关键，可使模型快速收敛
    @staticmethod
    def get_equi_data(play_data: List[Tuple],board_height,board_width) -> List[Tuple]:
        """数据增强：通过旋转和翻转生成等价数据"""
        extend_data = []

        for state, mcts_prob, winner in play_data:
            try:
                prob_matrix = mcts_prob.reshape(board_height, board_width)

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
            except Exception as e:
                logger.warning(f"数据增强失败: {e}")
                continue

        return extend_data

    @staticmethod
    def data_collector_worker(gpu_id: int, model_id: int, process_id: int,
                              board_width: int, board_height: int, n_in_row: int,
                              init_model_path: Optional[str], current_model_path: str,
                              n_playout: int, c_puct: float,
                              data_queue: mp.Queue, model_update_flag: mp.Value, stop_flag: mp.Value,
                              total_games_counter: mp.Value, total_episodes_counter: mp.Value):
        """
        静态方法：数据收集工作进程
        使用静态方法避免序列化整个类实例
        """
        try:
            # 设置进程名称
            mp.current_process().name = f"Collector-GPU{gpu_id}-Model{model_id}"

            # 初始化CUDA设备
            if torch.cuda.is_available():
                device = torch.device(f'cuda:{gpu_id}')
                torch.cuda.set_device(device)
            else:
                device = torch.device('cpu')

            logger.info(f"收集进程 {process_id} 在 {device} 上启动")

            # 创建网络和玩家
            try:
                if init_model_path and os.path.exists(init_model_path):
                    policy_value_net = PolicyValueNet.load_from_checkpoint(
                        init_model_path, use_cuda=(device.type == 'cuda'),device=device
                    )
                else:
                    policy_value_net = PolicyValueNet(
                        board_width=board_width,
                        board_height=board_height,
                        num_blocks=19,
                        use_cuda=(device.type == 'cuda'),
                        device=device
                    )
            except Exception as e:
                logger.error(f"进程 {process_id} 创建网络失败: {e}")
                return

            mcts_player = AlphaZeroPlayer(
                policy_value_net=policy_value_net,
                c_puct=c_puct,
                n_playout=n_playout,
                is_selfplay=True
            )

            # 创建游戏环境
            board = Board(width=board_width, height=board_height, n_in_row=n_in_row)
            game = Game(board)

            # 统计信息
            games_played = 0
            total_episode_length = 0
            last_model_update_flag = 0
            last_update_check = time.time()
            last_gc_time = time.time()  # 记录上次垃圾回收时间
            while stop_flag.value == 0:
                try:
                    current_time = time.time()
                    if games_played % 100 == 0 or (current_time - last_gc_time > 300):
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        last_gc_time = current_time
                    # 检查是否需要更新模型（每10秒检查一次）
                    current_time = time.time()
                    if (current_time - last_update_check > 10 and
                            model_update_flag.value != last_model_update_flag and
                            os.path.exists(current_model_path)):
                        try:
                            logger.debug(f"进程 {process_id} 更新模型")
                            old_net = mcts_player.policy_value_net
                            new_net = PolicyValueNet.load_from_checkpoint(
                                current_model_path, use_cuda=(device.type == 'cuda'),
                                device=device
                            )
                            mcts_player.policy_value_net = new_net
                            if old_net is not None:
                                del old_net
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            # 更新玩家的网络

                            last_model_update_flag = model_update_flag.value
                            last_update_check = current_time
                        except Exception as e:
                            logger.warning(f"进程 {process_id} 更新模型失败: {e}")

                    # 执行自我对弈
                    try:
                        winner, play_data = game.start_self_play(mcts_player, is_shown=False)
                    except Exception as e:
                        logger.warning(f"进程 {process_id} 自我对弈失败: {e}")
                        time.sleep(1)
                        continue

                    # 处理数据
                    try:
                        # 记录游戏长度
                        play_data = list(play_data)[:]
                        episode_length = len(play_data)

                        if episode_length == 0:
                            continue

                        # 数据增强
                        try:
                            augmented_data =  MultiProcessAlphaZeroTrainer.get_equi_data(play_data,board_height,board_width)
                        except Exception as e:
                            logger.warning(f"进程 {process_id} 数据增强失败: {e}")
                            augmented_data = play_data

                        # 发送数据到队列
                        try:
                            data_package = {
                                'data': augmented_data,
                                'episode_length': episode_length,
                                'collector_id': process_id,
                                'timestamp': time.time()
                            }
                            data_queue.put(data_package, timeout=0.5)

                            # 更新统计信息
                            games_played += 1
                            total_episode_length += episode_length

                            with total_games_counter.get_lock():
                                total_games_counter.value += 1
                            with total_episodes_counter.get_lock():
                                total_episodes_counter.value += episode_length

                            if games_played % 10 == 0:
                                avg_length = total_episode_length / games_played
                                logger.debug(
                                    f"进程 {process_id}: 游戏 {games_played}, "
                                    f"平均步数 {avg_length:.1f}, 数据 {len(augmented_data)}"
                                )
                            del play_data, augmented_data  # 显式删除引用
                        except queue.Full:
                            logger.warning(f"进程 {process_id}: 数据队列已满，跳过数据")
                            continue

                    except Exception as e:
                        logger.error(f"进程 {process_id} 数据处理失败: {e}")
                        continue

                except Exception as e:
                    logger.error(f"进程 {process_id} 执行循环失败: {e}")
                    time.sleep(1)
                    continue

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        except Exception as e:
            logger.error(f"收集进程 {process_id} 发生错误: {e}")
        finally:
            logger.info(f"收集进程 {process_id} 退出")

    def training_process_worker(self):
        """训练进程：专门负责神经网络训练"""
        try:
            mp.current_process().name = "Trainer"
            logger.info("训练进程启动")

            # 使用第一个GPU进行训练
            device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
            if torch.cuda.is_available():
                torch.cuda.set_device(device)

            # 创建网络和优化器
            policy_value_net = self._create_policy_value_net(0 if torch.cuda.is_available() else None)

            # 创建数据缓冲区（在训练进程内部）
            data_buffer = deque(maxlen=self.buffer_size)

            optimizer = torch.optim.SGD(
                policy_value_net.parameters(),
                lr=self.learning_rate,
                momentum=self.momentum,
                weight_decay=self.weight_decay
            )
            lr_scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=1000, gamma=0.95
            )

            # 训练循环
            iteration = 0
            last_save_time = time.time()
            last_data_receive_time = time.time()

            while self.stop_flag.value == 0:
                try:
                    # 接收数据
                    data_received = False
                    while not self.data_queue.empty():
                        try:
                            data_package = self.data_queue.get_nowait()
                            augmented_data = data_package['data']
                            data_buffer.extend(augmented_data)
                            data_received = True
                            last_data_receive_time = time.time()
                        except queue.Empty:
                            break
                        except Exception as e:
                            logger.warning(f"接收数据失败: {e}")
                            break

                    # 检查数据接收状态
                    if time.time() - last_data_receive_time > 60:
                        logger.warning("超过60秒未收到新数据")

                    # 等待足够的训练数据
                    if len(data_buffer) < self.batch_size * 5:
                        time.sleep(0.1)
                        continue

                    # 执行训练
                    loss, entropy = self._policy_update(policy_value_net, data_buffer)
                    if loss > 0:  # 只在实际执行了训练时更新
                        lr_scheduler.step()
                        iteration += 1

                        if iteration % 10 == 0:
                            logger.info(
                                f"训练步骤 {iteration}: loss={loss:.4f}, entropy={entropy:.4f}, 缓冲区={len(data_buffer)}")

                    # 定期保存模型并通知收集进程更新
                    current_time = time.time()
                    if current_time - last_save_time > 60:  # 每分钟保存一次
                        try:
                            self._save_model(policy_value_net, self.current_model_path)
                            # 更新标志通知收集进程
                            with self.model_update_flag.get_lock():
                                self.model_update_flag.value += 1
                            last_save_time = current_time
                            logger.info("模型已保存并通知收集进程更新")

                            # 额外保存训练检查点
                            if iteration % 100 == 0 and iteration > 0:
                                checkpoint_path = f'checkpoints/training_checkpoint_{iteration}.pth'
                                self.save_checkpoint(checkpoint_path, policy_value_net)

                        except Exception as e:
                            logger.error(f"保存模型失败: {e}")

                    # 定期评估
                    if iteration > 0 and iteration % self.check_freq == 0:
                        try:
                            self._evaluate_and_save_best(policy_value_net)
                        except Exception as e:
                            logger.error(f"模型评估失败: {e}")

                except Exception as e:
                    logger.error(f"训练步骤失败: {e}")
                    time.sleep(1)
                    continue

        except Exception as e:
            logger.error(f"训练进程发生错误: {e}")
        finally:
            logger.info("训练进程退出")

    def _policy_update(self, policy_value_net: PolicyValueNet, data_buffer: deque) -> Tuple[float, float]:
        """执行策略更新"""
        if len(data_buffer) < self.batch_size:
            return 0.0, 0.0

        try:
            # 随机采样批次数据
            buffer_list = list(data_buffer)
            random.shuffle(buffer_list)

            steps = min(len(buffer_list) // self.batch_size, 3)  # 限制每次更新的步数
            if steps == 0:
                return 0.0, 0.0

            total_loss = 0.0
            total_entropy = 0.0
            successful_steps = 0

            for step in range(steps):
                try:
                    start_idx = step * self.batch_size
                    end_idx = (step + 1) * self.batch_size
                    mini_batch = buffer_list[start_idx:end_idx]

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
                        except Exception:
                            continue

                    if len(state_batch) < self.batch_size // 2:
                        continue

                    # 转换为numpy数组
                    try:
                        state_batch = np.array(state_batch)
                        mcts_probs_batch = np.array(mcts_probs_batch)
                        winner_batch = np.array(winner_batch)
                    except Exception as e:
                        logger.warning(f"数据转换失败: {e}")
                        continue

                    # 执行训练步骤
                    loss, entropy = policy_value_net.train_step(
                        state_batch, mcts_probs_batch, winner_batch, self.learning_rate
                    )

                    total_loss += loss
                    total_entropy += entropy
                    successful_steps += 1

                except Exception as e:
                    logger.warning(f"训练步骤 {step} 失败: {e}")
                    continue

            if successful_steps > 0:
                avg_loss = total_loss / successful_steps
                avg_entropy = total_entropy / successful_steps
                return avg_loss, avg_entropy
            else:
                return 0.0, 0.0

        except Exception as e:
            logger.error(f"策略更新失败: {e}")
            return 0.0, 0.0

    def _evaluate_and_save_best(self, policy_value_net: PolicyValueNet):
        """评估当前模型并保存最佳模型"""
        try:
            logger.info("开始模型评估")

            # 创建评估玩家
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

            # 进行评估对弈
            win_count = defaultdict(int)
            n_games = 10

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
                    current_player.reset_player()
                    pure_mcts_player.reset_player()
                except Exception as e:
                    logger.warning(f"评估对弈失败: {e}")
                    continue

            # 计算胜率
            total_valid_games = sum(win_count.values())
            if total_valid_games > 0:
                win_ratio = (win_count[1] + 0.5 * win_count[-1]) / total_valid_games
            else:
                win_ratio = 0.0

            logger.info(
                f"评估结果 - 胜: {win_count[1]}, 负: {win_count[2]}, 平: {win_count[-1]}, "
                f"胜率: {win_ratio:.3f}"
            )

            # 保存最佳模型
            if win_ratio > self.best_win_ratio:
                self.best_win_ratio = win_ratio
                self._save_model(policy_value_net, self.best_model_path)
                logger.info(f"🎉 发现更好的模型，胜率: {win_ratio:.3f}")

                # 自适应调整对手强度
                if win_ratio >= 1.0:
                    self.pure_mcts_playout_num = min(5000, self.pure_mcts_playout_num + 200)
                    self.best_win_ratio = 0.0
                    logger.info(f"提升对手强度到 {self.pure_mcts_playout_num}")

        except Exception as e:
            logger.error(f"模型评估失败: {e}")

    def _save_model(self, policy_value_net: PolicyValueNet, model_path: str):
        """保存模型"""
        try:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            policy_value_net.save_model(model_path)
            logger.debug(f"模型已保存到: {model_path}")
        except Exception as e:
            logger.error(f"保存模型失败: {e}")

    def load_checkpoint(self, checkpoint_path: str) -> bool:
        """加载训练检查点"""
        try:
            if not os.path.exists(checkpoint_path):
                logger.warning(f"检查点文件不存在: {checkpoint_path}")
                return False

            logger.info(f"正在加载检查点: {checkpoint_path}")
            self.init_model_path = checkpoint_path
            self.current_model_path = checkpoint_path
            logger.info("✅ 检查点路径已设置")
            return True

        except Exception as e:
            logger.error(f"加载检查点失败: {e}")
            return False

    def save_checkpoint(self, checkpoint_path: str, policy_value_net: Optional[PolicyValueNet] = None) -> bool:
        """保存训练检查点"""
        try:
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

            if policy_value_net is not None:
                policy_value_net.save_model(checkpoint_path)
            elif os.path.exists(self.current_model_path):
                import shutil
                shutil.copy2(self.current_model_path, checkpoint_path)
            else:
                logger.error("没有可用的模型进行保存")
                return False

            logger.info(f"✅ 检查点已保存到: {checkpoint_path}")
            return True

        except Exception as e:
            logger.error(f"保存检查点失败: {e}")
            return False

    def run(self):
        """运行多进程训练"""
        logger.info("🚀 启动多进程AlphaZero训练")
        logger.info(f"配置: {self.num_gpus} GPUs, {self.models_per_gpu} 模型/GPU, 总收集进程: {self.total_collectors}")

        processes = []

        try:
            # 启动数据收集进程
            process_id = 0
            for gpu_id in range(self.num_gpus):
                for model_id in range(self.models_per_gpu):
                    p = mp.Process(
                        target=self.data_collector_worker,
                        args=(
                            gpu_id, model_id, process_id,
                            self.board_width, self.board_height, self.n_in_row,
                            self.init_model_path, self.current_model_path,
                            self.n_playout, self.c_puct,
                            self.data_queue, self.model_update_flag, self.stop_flag,
                            self.total_games_counter, self.total_episodes_counter
                        )
                    )
                    p.start()
                    processes.append(p)
                    process_id += 1

            # 启动训练进程
            trainer_process = mp.Process(target=self.training_process_worker)
            trainer_process.start()
            processes.append(trainer_process)

            logger.info(f"已启动 {len(processes)} 个进程")

            # 监控进程状态
            start_time = time.time()
            last_stats_time = 0

            while True:
                try:
                    current_time = time.time()

                    # 检查进程状态
                    alive_processes = [p for p in processes if p.is_alive()]
                    if len(alive_processes) < len(processes):
                        dead_processes = [p for p in processes if not p.is_alive()]
                        logger.warning(f"有进程退出，存活进程: {len(alive_processes)}/{len(processes)}")
                        for p in dead_processes:
                            logger.warning(f"进程 {p.name} (PID: {p.pid}) 已退出，退出码: {p.exitcode}")

                    # 打印统计信息（每5分钟）
                    if current_time - last_stats_time > 300:
                        runtime = current_time - start_time
                        with self.total_games_counter.get_lock():
                            total_games = self.total_games_counter.value
                        with self.total_episodes_counter.get_lock():
                            total_episodes = self.total_episodes_counter.value

                        avg_episode_length = total_episodes / max(total_games, 1)

                        logger.info(
                            f"运行时间: {runtime / 3600:.2f}h, "
                            f"总游戏: {total_games}, "
                            f"平均步数: {avg_episode_length:.1f}, "
                            f"存活进程: {len(alive_processes)}, "
                            f"队列大小: {self.data_queue.qsize()}"
                        )
                        last_stats_time = current_time

                    time.sleep(5)

                except KeyboardInterrupt:
                    logger.info("⏹️ 接收到中断信号，正在停止训练...")
                    break

        except Exception as e:
            logger.error(f"训练过程发生错误: {e}")
        finally:
            # 停止所有进程
            logger.info("正在停止所有进程...")
            self.stop_flag.value = 1

            # 等待进程结束
            for p in processes:
                p.join(timeout=15)
                if p.is_alive():
                    logger.warning(f"强制终止进程 {p.name}")
                    p.terminate()
                    p.join(timeout=5)
                    if p.is_alive():
                        logger.warning(f"强制杀死进程 {p.name}")
                        p.kill()

            logger.info("🏁 多进程训练结束")


def main():
    """主函数"""
    # 设置多进程启动方法
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        # 如果已经设置过，忽略错误
        pass

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('logs/training.log')
        ]
    )

    # 检查CUDA可用性
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        logger.info(f"检测到 {num_gpus} 个GPU")
        for i in range(num_gpus):
            gpu_name = torch.cuda.get_device_name(i)
            logger.info(f"GPU {i}: {gpu_name}")
    else:
        num_gpus = 1
        logger.info("未检测到GPU，使用CPU训练")

    # 配置参数
    config = {
        'board_width': 15,
        'board_height': 15,
        'n_in_row': 5,
        'init_model_path': None,
        'num_gpus': min(num_gpus, 4),  # 限制最大GPU数量
        'models_per_gpu': 2,
        'data_queue_size': 5000
    }

    try:
        # 创建训练器
        trainer = MultiProcessAlphaZeroTrainer(**config)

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
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()