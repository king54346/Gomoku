#!/usr/bin/env python3
"""
快速修复脚本 - 专门解决你的模型加载问题
使用方法: python quick_fix_script.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# 复制你的模型定义
class ResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out


class PolicyValueNet(nn.Module):
    def __init__(self, board_width, board_height, num_blocks=5, use_cuda=True):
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


def fix_and_convert():
    """修复并转换你的模型"""

    print("🔧 修复并转换 PolicyValueNet 模型")
    print("=" * 50)

    # 加载并分析你的检查点
    checkpoint_path = "best_policy.pth"

    print(f"📂 加载检查点: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        print("✅ 检查点加载成功")

        # 检查结构
        if isinstance(checkpoint, dict):
            print(f"📋 检查点键: {list(checkpoint.keys())}")

            # 提取配置信息
            if 'board_width' in checkpoint and 'board_height' in checkpoint:
                board_width = checkpoint['board_width']
                board_height = checkpoint['board_height']
                num_blocks = checkpoint.get('num_blocks', 19)  # 从错误信息看是19
                print(f"📐 从检查点获取配置: {board_width}x{board_height}, {num_blocks}块")
            else:
                # 手动设置配置（根据错误信息）
                board_width = 11
                board_height = 11
                num_blocks = 19  # 从错误信息推断
                print(f"📐 使用推断配置: {board_width}x{board_height}, {num_blocks}块")

            # 创建正确配置的模型
            print(f"🏗️ 创建模型...")
            model = PolicyValueNet(board_width, board_height, num_blocks, use_cuda=False)

            # 加载权重
            try:
                if 'model_state_dict' in checkpoint:
                    print("🔄 从 model_state_dict 加载权重...")
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    print("🔄 直接加载权重...")
                    model.load_state_dict(checkpoint)

                print("✅ 模型权重加载成功!")

            except RuntimeError as e:
                print(f"❌ 权重加载失败: {e}")
                print("\n🔍 让我们检查权重键...")

                state_dict = checkpoint.get('model_state_dict', checkpoint)

                # 打印前几个权重键
                print("前10个权重键:")
                for i, key in enumerate(list(state_dict.keys())[:10]):
                    print(f"  {i + 1}. {key}")

                if len(list(state_dict.keys())) > 10:
                    print(f"  ... 还有 {len(list(state_dict.keys())) - 10} 个键")

                return False

            # 设置评估模式
            model.eval()

            # 测试前向传播
            print(f"🧪 测试模型...")
            dummy_input = torch.randn(1, 9, board_height, board_width)

            with torch.no_grad():
                try:
                    policy, value = model(dummy_input)
                    print(f"✅ 前向传播成功!")
                    print(f"   输入形状: {dummy_input.shape}")
                    print(f"   策略输出: {policy.shape}")
                    print(f"   价值输出: {value.shape}")
                except Exception as e:
                    print(f"❌ 前向传播失败: {e}")
                    return False

            # 转换为ONNX
            print(f"📦 转换为ONNX...")
            onnx_path = "gomoku_policy_value_net.onnx"

            try:
                torch.onnx.export(
                    model,
                    dummy_input,
                    onnx_path,
                    export_params=True,
                    opset_version=11,
                    do_constant_folding=True,
                    input_names=['board_state'],
                    output_names=['policy', 'value'],
                    dynamic_axes={
                        'board_state': {0: 'batch_size'},
                        'policy': {0: 'batch_size'},
                        'value': {0: 'batch_size'}
                    }
                )

                print(f"✅ ONNX转换成功: {onnx_path}")

                # 验证ONNX模型
                try:
                    import onnx
                    import onnxruntime as ort

                    onnx_model = onnx.load(onnx_path)
                    onnx.checker.check_model(onnx_model)

                    session = ort.InferenceSession(onnx_path)
                    ort_inputs = {'board_state': dummy_input.numpy()}
                    ort_outputs = session.run(None, ort_inputs)

                    print("✅ ONNX模型验证通过")
                    print(f"   ONNX策略输出: {ort_outputs[0].shape}")
                    print(f"   ONNX价值输出: {ort_outputs[1].shape}")

                    # 精度检查
                    policy_diff = np.max(np.abs(policy.numpy() - ort_outputs[0]))
                    value_diff = np.max(np.abs(value.numpy() - ort_outputs[1]))

                    print(f"   输出差异: 策略={policy_diff:.2e}, 价值={value_diff:.2e}")

                except ImportError:
                    print("⚠️ 跳过ONNX验证 (缺少相关库)")
                except Exception as e:
                    print(f"⚠️ ONNX验证失败: {e}")

                # 输出前端配置
                print(f"\n📝 前端配置信息:")
                print(f"   棋盘大小: {board_width}x{board_height}")
                print(f"   JavaScript初始化: const gomokuAI = new GomokuAI({board_width});")
                print(f"   HTML游戏初始化: window.game = new GomokuGame({board_width});")

                return True

            except Exception as e:
                print(f"❌ ONNX转换失败: {e}")
                return False

        else:
            print("❌ 检查点不是字典格式")
            return False

    except Exception as e:
        print(f"❌ 检查点加载失败: {e}")
        return False


if __name__ == "__main__":
    success = fix_and_convert()

    if success:
        print(f"\n🎉 转换完成！")
        print(f"现在你可以:")
        print(f"1. 将 gomoku_policy_value_net.onnx 放到Web项目中")
        print(f"2. 在HTML中设置正确的棋盘大小")
        print(f"3. 启动Web服务器测试")
    else:
        print(f"\n💥 转换失败!")
        print(f"请检查:")
        print(f"1. best_policy.pth 文件是否存在")
        print(f"2. 模型定义是否与保存时一致")
        print(f"3. 是否安装了所需的库")