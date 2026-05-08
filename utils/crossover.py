import numpy as np
def Crossover(x1, x2, V, xl, xu):
    # SBX交叉
    x_num = V
    chromo_parent_1 = x1
    chromo_parent_2 = x2
    x_max = xu
    x_min = xl
    yita1 = 5
    u1 = np.zeros(x_num)
    gama = np.zeros(x_num)
    off_1 = np.zeros(x_num)
    off_2 = np.zeros(x_num)
    for j in range(x_num):
        u1[j] = np.random.rand()
        if u1[j] < 0.5:
            gama[j] = (2 * u1[j]) ** (1 / (yita1 + 1))
        else:
            gama[j] = (1 / (2 * (1 - u1[j]))) ** (1 / (yita1 + 1))
        off_1[j] = 0.5 * ((1 + gama[j]) * chromo_parent_1[j] + (1 - gama[j]) * chromo_parent_2[j])
        off_2[j] = 0.5 * ((1 - gama[j]) * chromo_parent_1[j] + (1 + gama[j]) * chromo_parent_2[j])
        if off_1[j] > x_max[j]:
            off_1[j] = x_max[j]  # + r * (off_1[j] - x_max[j])
        elif off_1[j] < x_min[j]:
            off_1[j] = x_min[j]  # + r * (off_1[j] - x_min[j])

        if off_2[j] > x_max[j]:
            off_2[j] = x_max[j]  # + r * (off_2[j] - x_max[j])
        elif off_2[j] < x_min[j]:
            off_2[j] = x_min[j]
    return off_1.tolist(), off_2.tolist()
