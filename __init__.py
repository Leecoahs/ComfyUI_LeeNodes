from .nodes.image import *
from .nodes.texture import *

#节点类映射
NODE_CLASS_MAPPINGS = {
    "ImageOverlaySimple": ImageOverlaySimple,
    "TextureInpaintingPrep": TextureInpaintingPrep,
    "TextureInpaintingRestore": TextureInpaintingRestore,
    "CombineGrayscaleMRH": CombineGrayscaleMRH,
}
# 节点显示名称映射（可选）
NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageOverlaySimple": "Image Overlay Simple",
    "TextureInpaintingPrep": "Texture Inpainting Prep",
    "TextureInpaintingRestore": "Texture Inpainting Restore",
    "CombineGrayscaleMRH": "Combine Grayscale MRH",
}
# 导出映射
__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]