import numpy as np
def Mutate(x,V,xl,xu):
    # 多项式变异
    x_num = V
    off_1 = x
    x_max = xu
    x_min = xl
    yita2 = 40
    u2 = np.zeros(x_num)
    delta = np.zeros(x_num)
    for j in range(x_num):
        u2[j] = np.random.rand()
        if u2[j] < 0.5:
            delta[j] = (2 * u2[j]) ** (1 / (yita2 + 1)) - 1
        else:
            delta[j] = 1 - (2 * (1 - u2[j])) ** (1 / (yita2 + 1))

        off_1[j] = off_1[j] + delta[j]

        # 使子代在定义域内
        if off_1[j] > x_max[j]:
            off_1[j] = x_max[j]  # + r1 * (off_1[j] - x_max[j])
        elif off_1[j] < x_min[j]:
            off_1[j] = x_min[j]  # + r

    return off_1.tolist()