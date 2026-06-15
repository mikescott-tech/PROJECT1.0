import numpy as np
import pydicom
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

dicom_path = "D0001.dcm"
ds = pydicom.dcmread(dicom_path)
print(ds)

image = ds.pixel_array.astype(np.float32)
print("Image: " , image.shape)

image_min = np.min(image)
image_max = np.max(image)

normalized = (image - image_min)/(image_max - image_min)

smoothed = gaussian_filter(normalized, sigma = 1)

if hasattr(ds,"PixelSpacing"):
    spacing_y, spacing_x = map(float, ds.PixelSpacing)
else:
    spacing_x = spacing_y = 1.0

print(f"Spacing x = {spacing_x}  &  Spacing y = {spacing_y}")

height, width = smoothed.shape

point_cloud = []
threshold = 0.2

for y in range(height):
    for x in range(width):
        intensity = smoothed[y,x]

        if intensity > threshold :
            physical_x = x * spacing_x
            physical_y = y * spacing_y

            point_cloud.append([
                physical_x, 
                physical_y,
                intensity])

point_cloud = np.array(point_cloud)
print(" Point Cloud: ", point_cloud.shape)

plt.figure(figsize = (8,8))
plt.scatter(
    point_cloud[:,0],
    point_cloud[:,1],
    c = point_cloud[:,2],
    s=1)

plt.gca().invert_yaxis()

plt.title("TITLE PAPA")
plt.xlabel("X LABELS")
plt.ylabel("Y LABEL")
plt.colorbar(label="Normalized Intensity")

plt.show()