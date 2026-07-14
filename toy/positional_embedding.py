import numpy as np 
import matplotlib.pyplot as plt 


N = 30 
d = 16

def pos_enc(i, j, d):
    if j % 2 == 0:
        return np.sin(1/10000**(2*j//2/d) * i)
    else:
        return np.cos(1/10000**(2*j//2/d) * i)

cmap = plt.cm.get_cmap("tab20")   # 10 discrete colors
for j in range(d):

    x_data = np.arange(N)
    y_data = []
    for i in range(N):
        y_data.append(pos_enc(i,j,d))
    
    color = cmap(j)
    plt.plot(x_data, y_data, color=color, label=f"j {j}")

    plt.legend()

    plt.xlabel("Position (i)")
    plt.ylabel("Positional Encoding Value")

plt.savefig("plot/pos_encoding_toy.png")
plt.close()
