import torch
import numpy as np
from PIL import Image, ImageFilter

class TextureInpaintingPrep:
    """
    纹理修复预处理节点
    简化版，仅保留核心边缘扩展功能
    """

    DESCRIPTION = """
    纹理修复预处理节点
     -裁剪边缘至扩展区域
     -创建用于重绘的修复蒙版
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "expand_pixels": ("INT", {"default": 64, "min": 0, "max": 512, "step": 8}),
                "inpainting_pixels": ("INT", {"default": 16, "min": 0, "max": 256, "step": 2}),
                "feather_amount": ("INT", {"default": 8, "min": 0, "max": 128, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK","INT")
    RETURN_NAMES = ("expanded_image", "repair_mask", "expand_pixels")
    FUNCTION = "process"
    CATEGORY = "LeeNodes/Texture"

    def process(self, image, expand_pixels, inpainting_pixels, feather_amount):
        # 处理图像扩展
        expanded_image = self._expand_image(image, expand_pixels)
        
        # 创建修复蒙版
        repair_mask = self._create_mask(expanded_image.shape, expand_pixels, inpainting_pixels, feather_amount)
        
        return (expanded_image, repair_mask, expand_pixels)
    
    def _expand_image(self, image_tensor, expand_pixels):
        """扩展图像边缘"""
        # 转换为numpy并取第一张图
        image_np = image_tensor[0].cpu().numpy() * 255.0
        h, w = image_np.shape[0], image_np.shape[1]
        
        # 转换为PIL图像（假设RGB）
        pil_image = Image.fromarray(image_np.astype(np.uint8))
        
        # 创建扩展图像并粘贴
        new_w, new_h = w + expand_pixels, h + expand_pixels
        expanded_pil = Image.new('RGB', (new_w, new_h))
        expanded_pil.paste(pil_image, (0, 0))
        
        # 复制边缘像素
        left_edge = pil_image.crop((0, 0, expand_pixels, h))
        top_edge = pil_image.crop((0, 0, w, expand_pixels))
        corner = pil_image.crop((0, 0, expand_pixels, expand_pixels))
        
        expanded_pil.paste(left_edge, (w, 0))
        expanded_pil.paste(top_edge, (0, h))
        expanded_pil.paste(corner, (w, h))
        
        # 转回tensor
        expanded_np = np.array(expanded_pil).astype(np.float32) / 255.0
        return torch.from_numpy(expanded_np).unsqueeze(0)
    
    def _create_mask(self, img_shape, expand_pixels, inpainting_pixels, feather_amount):
        """创建修复区域蒙版"""
        _, h, w = img_shape[:3]
        orig_w, orig_h = w - expand_pixels, h - expand_pixels
        
        # 创建基础蒙版
        mask_array = np.zeros((h, w), dtype=np.uint8)
        
        if inpainting_pixels > 0:
            # 垂直方向
            center_x = orig_w
            start_x = max(0, center_x - inpainting_pixels)
            end_x = min(w, center_x + inpainting_pixels)
            mask_array[:, start_x:end_x] = 255
            
            # 水平方向
            center_y = orig_h
            start_y = max(0, center_y - inpainting_pixels)
            end_y = min(h, center_y + inpainting_pixels)
            mask_array[start_y:end_y, :] = 255
        
        # 羽化处理
        if feather_amount > 0:
            mask_img = Image.fromarray(mask_array, mode='L')
            mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=feather_amount))
            mask_array = np.array(mask_img)
        
        # 转回tensor
        mask_tensor = torch.from_numpy(mask_array.astype(np.float32) / 255.0).unsqueeze(0)
        return mask_tensor


class TextureInpaintingRestore:
    """
    纹理修复还原
     -将经过修复的扩展图像裁剪并还原至原始尺寸，TextureInpaintingPrep 的逆操作
    """

    DESCRIPTION =     """
    纹理修复还原
    -将经过修复的扩展图像裁剪并还原至原始尺寸，这是 TextureInpaintingPrep 的逆操作
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "expanded_image": ("IMAGE",),
                "expand_pixels": ("INT", {"default": 64, "min": 0, "max": 512, "step": 8}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("restored_image",)
    FUNCTION = "restore"
    CATEGORY = "LeeNodes/Texture"

    def restore(self, expanded_image, expand_pixels):
        """将扩展图像还原至原始尺寸"""
        expanded_np = expanded_image[0].cpu().numpy() * 255.0
        exp_h, exp_w = expanded_np.shape[0], expanded_np.shape[1]
        
        orig_w = exp_w - expand_pixels
        orig_h = exp_h - expand_pixels

        expanded_pil = Image.fromarray(expanded_np.astype(np.uint8))
        output_pil = Image.new('RGB', (orig_w, orig_h))
        
        center_area = expanded_pil.crop((0, 0, orig_w, orig_h))
        output_pil.paste(center_area, (0, 0))      
        repaired_right_edge = expanded_pil.crop((orig_w, 0, exp_w, orig_h))
        output_pil.paste(repaired_right_edge, (0, 0))
        repaired_bottom_edge = expanded_pil.crop((0, orig_h, orig_w, exp_h))
        output_pil.paste(repaired_bottom_edge, (0, 0))
        repaired_corner = expanded_pil.crop((orig_w, orig_h, exp_w, exp_h))
        output_pil.paste(repaired_corner, (0, 0))

        output_np = np.array(output_pil).astype(np.float32) / 255.0
        output_tensor = torch.from_numpy(output_np).unsqueeze(0)
        
        return (output_tensor,)


class CombineGrayscaleMRH:
    """
    合并单通道灰度图metalness、roughness和height为RGB纹理
    - 通道映射：
      * metalness (金属度) -> R通道 (红色)
      * roughness (粗糙度) -> G通道 (绿色)
      * height (高度) -> B通道 (蓝色)
    """

    DESCRIPTION =     """
    合并单通道灰度图metalness、roughness和height为RGB纹理
    - 通道映射：
      * metalness (金属度) -> R通道 (红色)
      * roughness (粗糙度) -> G通道 (绿色)
      * height (高度) -> B通道 (蓝色)
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "metalness": ("IMAGE",),
                "roughness": ("IMAGE",),
                "height": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("pbrMRH",)
    FUNCTION = "combine"
    CATEGORY = "LeeNodes/Texture"

    def combine(self, metalness, roughness, height):
            return (torch.stack([
        metalness.squeeze(-1),
        roughness.squeeze(-1), 
        height.squeeze(-1)
    ], dim=-1),)