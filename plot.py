import matplotlib.pyplot as plt

image_sizes = [256, 512, 1024, 2048]

data = {
    "NoFlash Forward":    [1433.446552, 00, 60, None],
    "NoFlash Backward":   [1881.454483, 35, 80, None],
    "Flash Forward":  [1239.933353, 30, 75, 150],
    "Flash Backward": [22, 45, 100, 200],
    "MiniTorch Forward":[20, 40, 90, None],
    "MiniTorch Backward":[28, 55, 120, None],
}

def filter_valid(xs, ys):
    xs_f, ys_f = [], []
    for x, y in zip(xs, ys):
        if y is not None:
            xs_f.append(x)
            ys_f.append(y)
    return xs_f, ys_f

plt.figure(figsize=(8, 6))

for label, y_values in data.items():
    xs, ys = filter_valid(image_sizes, y_values)
    plt.plot(xs, ys, marker='o', label=label)


plt.xlabel("Image Size")
plt.ylabel("Time (ms)")
plt.title("ViT Benchmark: Flash vs No Flash vs MiniTorch")
plt.legend()
plt.grid(True)

plt.show()