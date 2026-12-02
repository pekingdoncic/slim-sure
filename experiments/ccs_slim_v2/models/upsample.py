"""Native fine upsampling with batch sizes supported by the CUDA backward kernel."""
import torch
from torch.nn import functional as F
from src.utils.misc import Upsample


class BatchSafeUpsample(Upsample):
    # PyTorch 2.7 uses signed int products for N*C*out_h*out_w and requires < INT_MAX in NHWC.
    max_output_elements = (1 << 31) - 2

    def forward(self, x0, x1):
        channels, height, width = x0.shape[1:]
        per_image = channels * int(height * self.scale) * int(width * self.scale)
        if (len(x0) + len(x1)) * per_image <= self.max_output_elements:
            return super().forward(x0, x1)

        max_images = self.max_output_elements // per_image
        if max_images < 1:
            raise ValueError("one fine feature map exceeds the CUDA bilinear indexing limit")

        def upsample_view(x):
            chunks = [F.interpolate(part, scale_factor=self.scale, mode="bilinear", align_corners=False)
                      for part in x.split(max_images, dim=0)]
            return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

        return upsample_view(x0), upsample_view(x1)
