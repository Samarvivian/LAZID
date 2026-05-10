from torchvision.transforms import Compose, Resize, InterpolationMode

img_resize = Compose([
    Resize((224, 224), interpolation=InterpolationMode.BICUBIC, antialias=True),
])
