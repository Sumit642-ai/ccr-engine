import numpy as np
import matplotlib.pyplot as plt

# 5 random "future paths" of a price that starts at 100
np.random.seed(42)
for i in range(5):
    shocks = np.random.normal(0, 1, 100)
    path = 100 + np.cumsum(shocks)
    plt.plot(path)

plt.title("My first 5 simulated paths")
plt.xlabel("Time step")
plt.ylabel("Price")
plt.show()