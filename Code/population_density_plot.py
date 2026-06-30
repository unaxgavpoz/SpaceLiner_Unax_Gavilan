import os
import numpy as np
import rasterio
from rasterio.enums import Resampling
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

script_dir = os.path.dirname(os.path.abspath(__file__))
tif_path = os.path.join(script_dir, '..', 'Database', 'GHS_POP_E2030_GLOBE_R2023A_4326_30ss_V1_0.tif')
img_dir = os.path.join(script_dir, '..', 'Images')
img_path = os.path.join(img_dir, 'population_density.png')

os.makedirs(img_dir, exist_ok=True)

scale_factor = 0.1

with rasterio.open(tif_path) as dataset:
    pop_data = dataset.read(
        1,
        out_shape=(
            int(dataset.height * scale_factor),
            int(dataset.width * scale_factor)
        ),
        resampling=Resampling.bilinear
    )

pop_data = np.where(pop_data <= 0, np.nan, pop_data)

plt.figure(figsize=(16, 8))
plt.imshow(pop_data, cmap='magma', norm=LogNorm(vmin=1, vmax=np.nanmax(pop_data)))
cbar = plt.colorbar(shrink=0.7)
cbar.set_label('Population')
plt.axis('off')
plt.tight_layout()
plt.savefig(img_path, dpi=300, bbox_inches='tight', transparent=True)
plt.close()