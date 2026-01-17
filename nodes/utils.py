import numpy as np
import torch
from PIL import Image


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """
    将PIL图像转换为ComfyUI格式的张量
    输出: 形状为[1, H, W, C]的张量，值范围[0, 1]
    兼容ComfyUI的IMAGE数据类型格式(B, H, W, C)
    """
    # 转换为numpy数组并归一化
    numpy_image = np.array(image).astype(np.float32) / 255.0

    # 添加批次维度并返回
    tensor = torch.from_numpy(numpy_image)
    if tensor.dim() == 2:  # 灰度图像 (H,W)
        tensor = tensor.unsqueeze(-1)  # -> (H,W,1)
    return tensor.unsqueeze(0)


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    """
    张量转换为PIL图像
    输入：范围在[0,1]之间的张量，形状为(B,C,H,W)或(C,H,W)   
    输出：PIL图像（H,W,C）
    """

    arr = 255. * image.cpu().numpy()
    arr = np.clip(arr, 0, 255).astype(np.uint8)

    # if arr.ndim == 4:
    #     arr = arr[0]
        
    if arr.ndim == 3 and arr.shape[0] in [1, 3, 4]:  # (C,H,W)
        arr = arr.transpose(1, 2, 0)  # (H,W,C)
        
    # 处理单通道图像：(H,W,1) -> (H,W)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr.squeeze(2)  # 移除最后一个维度
    return Image.fromarray(arr)
