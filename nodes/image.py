from PIL import Image
import torch
import comfy.utils
from .utils import pil_to_tensor, tensor_to_pil


class ImageOverlaySimple:
    """
    图像叠加处理类，用于将一个图像叠加到另一个基础图像上
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_image": ("IMAGE",),
                "overlay_image": ("IMAGE",),
                "rescale_factor": ("FLOAT", {"default": 1, "min": 0.01, "max": 16.0, "step": 0.01}),
                "x_offset": ("INT", {"default": 0, "min": -4096, "max": 4096, "step": 1}),
                "y_offset": ("INT", {"default": 0, "min": -4096, "max": 4096, "step": 1}),
                "opacity": ("FLOAT", {"default": 0.5, "min": 0, "max": 1, "step": 0.1}),
            },
            "optional": {"optional_mask": ("MASK",)}
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "process"
    CATEGORY = "LeeNodes/Image"

    def process(self, base_image, overlay_image, rescale_factor,
                            x_offset, y_offset, opacity, optional_mask=None):
        
        B1, H1, W1, C1 = overlay_image.shape  
        new_W = max(1, int(W1 * rescale_factor))
        new_H = max(1, int(H1 * rescale_factor))
        
        if new_W != W1 or new_H != H1:
            samples = overlay_image.movedim(-1, 1)  # [B, C, H, W]
            scaled = comfy.utils.common_upscale(samples, new_W, new_H, "bicubic", False)
            overlay_image = scaled.movedim(1, -1)  # [B, H, W, C]
        
        if overlay_image.shape[0] > 1:
            overlay_image = overlay_image[0:1]
        
        overlay_pil = tensor_to_pil(overlay_image[0])
        overlay_pil = overlay_pil.convert('RGBA')
        
        # 处理遮罩和透明度
        if optional_mask is not None:
            mask_pil = tensor_to_pil(optional_mask)
            mask_pil = mask_pil.resize(overlay_pil.size, Image.Resampling.BICUBIC)
            alpha = mask_pil                      
        else:
            alpha = Image.new("L", overlay_pil.size, 255)

        if opacity < 1:
            alpha = alpha.point(lambda x: int(x * opacity))
    
        overlay_pil.putalpha(alpha)

        # 叠加到基础图像
        base_images = []
        for i in range(base_image.shape[0]):
            base_pil = tensor_to_pil(base_image[i])
            if base_pil.mode != 'RGBA':
                base_pil = base_pil.convert('RGBA')
            
            combined = Image.new('RGBA', base_pil.size)
            combined.paste(base_pil, (0, 0))            
            combined.alpha_composite(overlay_pil, (x_offset, y_offset))           
            result = combined.convert('RGB')
            base_images.append(pil_to_tensor(result))
        
        # 合并批次
        result_tensor = torch.cat(base_images, dim=0)
        return (result_tensor,)