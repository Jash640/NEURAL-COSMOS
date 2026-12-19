import torch 
from torchvision import datasets, transforms
transform = transforms.ToTensor()
training_data=datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
print("Number of images:", len(training_data))
print("Image shape:", training_data[0][0].shape)
print("First image label:", training_data[0][1])

import matplotlib.pyplot as plt
image,label=training_data[0]

plt.imshow(image.squeeze(),cmap="gray")
plt.title(f"Actual digit: {label}")
plt.axis("off")
plt.show()
print("Pixel values:")
print(image[0])

print("Minimum pixel value:", image.min().item())
print("Maximum pixel value:", image.max().item())