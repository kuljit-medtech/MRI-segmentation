# MRI Brain Segmentation - Professional Version
# Stage 3 - Kuljit Singh

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans
from nilearn import datasets

# Step 1 - Load MRI scan
print("Loading MRI scan...")
dataset = datasets.fetch_icbm152_2009()
img = nib.load(dataset.t1)
data = img.get_fdata()
print(f"MRI scan loaded! Shape: {data.shape}")

# Step 2 - Choose 3 slices (top, middle, bottom of brain)
total_slices = data.shape[2]
slice_indices = [
    int(total_slices * 0.35),
    int(total_slices * 0.50),
    int(total_slices * 0.65)
]
slice_names = ['Lower Brain', 'Middle Brain', 'Upper Brain']

# Step 3 - Segment each slice
def segment_slice(brain_slice):
    """Segment a single MRI slice into 3 tissue types using K-means"""
    pixels = brain_slice.flatten().reshape(-1, 1)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(pixels)
    labels = kmeans.labels_.reshape(brain_slice.shape)
    
    # Sort clusters by brightness so colours are consistent
    centers = kmeans.cluster_centers_.flatten()
    order = np.argsort(centers)
    sorted_labels = np.zeros_like(labels)
    for new_label, old_label in enumerate(order):
        sorted_labels[labels == old_label] = new_label
    return sorted_labels

# Step 4 - Create professional colour map
colors_map = ['#1a1aff', '#ff4444', '#ffff00']  # Blue, Red, Yellow
region_names = ['Background', 'Grey Matter', 'White Matter']

from matplotlib.colors import ListedColormap
cmap = ListedColormap(colors_map)

# Step 5 - Plot everything
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.patch.set_facecolor('#0a0a0a')

for i, (slice_idx, slice_name) in enumerate(zip(slice_indices, slice_names)):
    brain_slice = data[:, :, slice_idx]
    segmented = segment_slice(brain_slice)
    
    # Original slice (top row)
    axes[0, i].imshow(brain_slice.T, cmap='gray', origin='lower')
    axes[0, i].set_title(f'Original - {slice_name}', 
                          color='white', fontsize=12, fontweight='bold')
    axes[0, i].axis('off')
    
    # Segmented slice (bottom row)
    axes[1, i].imshow(segmented.T, cmap=cmap, origin='lower', 
                       vmin=0, vmax=2)
    axes[1, i].set_title(f'Segmented - {slice_name}', 
                          color='white', fontsize=12, fontweight='bold')
    axes[1, i].axis('off')

# Add legend
patches = [mpatches.Patch(color=colors_map[i], label=region_names[i]) 
           for i in range(3)]
fig.legend(handles=patches, loc='lower center', ncol=3, 
           fontsize=13, facecolor='#1a1a1a', 
           labelcolor='white', framealpha=0.9,
           bbox_to_anchor=(0.5, 0.01))

plt.suptitle('MRI Brain Tissue Segmentation — Kuljit Singh', 
             fontsize=18, fontweight='bold', color='white', y=1.01)

plt.tight_layout()
plt.savefig('segmentation_output.png', dpi=150, bbox_inches='tight',
            facecolor='#0a0a0a')
plt.show()
print("Done! Saved as segmentation_output.png")