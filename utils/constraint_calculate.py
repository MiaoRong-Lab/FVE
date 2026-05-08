import numpy as np
import copy

def constraint_DCP2_c1(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    G = np.sin(0.5 * np.pi * t)    #计算G
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = 1 + np.sum((x[1:] - G) ** 2 + np.sin(0.5 * np.pi * (x[1:] - G) ** 2))
        f1 = g * (x[0] + 0.25 * G * np.sin(np.pi * x[0]))
        f2 = g * (1 - x[0] + 0.25 * G * np.sin(np.pi * x[0]))
        #计算约束
        c1 = (4 * f1 + f2 - 1) * (0.3 * f1 + f2 - 0.3) >= 0
        #c2 = (1.85 - f1 - f2 - (0.3 * np.sin(3 * np.pi * (f2 - f1))) ** 2) * (f1 + f2 - 1.3) <= 0
        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        #violation_c2 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 #+ violation_c2

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCP2_c1c2(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    G = np.sin(0.5 * np.pi * t)    #计算G
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = 1 + np.sum((x[1:] - G) ** 2 + np.sin(0.5 * np.pi * (x[1:] - G) ** 2))
        f1 = g * (x[0] + 0.25 * G * np.sin(np.pi * x[0]))
        f2 = g * (1 - x[0] + 0.25 * G * np.sin(np.pi * x[0]))
        #计算约束
        c1 = (4 * f1 + f2 - 1) * (0.3 * f1 + f2 - 0.3) >= 0
        c2 = (1.85 - f1 - f2 - (0.3 * np.sin(3 * np.pi * (f2 - f1))) ** 2) * (f1 + f2 - 1.3) <= 0
        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCP3_c1(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    G = np.abs(np.sin(0.5 * np.pi * t))  # Compute G based on t
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        # 计算目标函数 f1 和 f2
        g = 1 + np.sum(np.sqrt(np.abs(x[1:] - G)))
        f1 = g * x[0] + G ** 2
        f2 = g * (1 - x[0]) + G ** 2

        # 计算约束 C1, C2, C3
        c1 = ((f1 - 1) ** 2 + (f2 - 0.2) ** 2 - 0.3 ** 2) * ((f1 - 0.2) ** 2 + (f2 - 1) ** 2 - 0.3 ** 2) >= 0
        #c2 = (f1 ** 2 + f2 ** 2 - 4 ** 2) <= 0
        #c3 = ((f1 ** 2 + f2 ** 2 - (3.1 + 0.2 * np.sin(4 * np.arctan(f2 / f1+np.finfo(float).eps)) ** 2) ** 2) * (f1 ** 2 + f2 ** 2 - 2.3 ** 2)) >= 0   #np.finfo(float).eps是 NumPy 库中的一个常量，它表示最小的正数，使得 .这被称为机器 epsilon，用于避免除以零等问题或执行稳定的数值

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        #violation_c2 = 0 if c2 else 1
        #violation_c3 = 0 if c3 else 1

        # 总违反度
        total_violation = violation_c1 #+ violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCP3_c1c2(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    G = np.abs(np.sin(0.5 * np.pi * t))  # Compute G based on t
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        # 计算目标函数 f1 和 f2
        g = 1 + np.sum(np.sqrt(np.abs(x[1:] - G)))
        f1 = g * x[0] + G ** 2
        f2 = g * (1 - x[0]) + G ** 2

        # 计算约束 C1, C2, C3
        c1 = ((f1 - 1) ** 2 + (f2 - 0.2) ** 2 - 0.3 ** 2) * ((f1 - 0.2) ** 2 + (f2 - 1) ** 2 - 0.3 ** 2) >= 0
        c2 = (f1 ** 2 + f2 ** 2 - 4 ** 2) <= 0
        #c3 = ((f1 ** 2 + f2 ** 2 - (3.1 + 0.2 * np.sin(4 * np.arctan(f2 / f1+np.finfo(float).eps)) ** 2) ** 2) * (f1 ** 2 + f2 ** 2 - 2.3 ** 2)) >= 0   #np.finfo(float).eps是 NumPy 库中的一个常量，它表示最小的正数，使得 .这被称为机器 epsilon，用于避免除以零等问题或执行稳定的数值

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        #violation_c3 = 0 if c3 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2 #+ violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCP3_c1c2c3(sample, V, min_val, max_val, number, t):
    sample = sample.tolist()
    X_cons = []
    G = np.abs(np.sin(0.5 * np.pi * t))  # Compute G based on t
    actual_number = min(number, len(sample))  # 关键修复：防止越界
    for i in range(actual_number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        # 计算目标函数 f1 和 f2
        g = 1 + np.sum(np.sqrt(np.abs(x[1:] - G)))
        f1 = g * x[0] + G ** 2
        f2 = g * (1 - x[0]) + G ** 2

        # 计算约束 C1, C2, C3
        c1 = ((f1 - 1) ** 2 + (f2 - 0.2) ** 2 - 0.3 ** 2) * ((f1 - 0.2) ** 2 + (f2 - 1) ** 2 - 0.3 ** 2) >= 0
        c2 = (f1 ** 2 + f2 ** 2 - 4 ** 2) <= 0
        c3 = ((f1 ** 2 + f2 ** 2 - (3.1 + 0.2 * np.sin(4 * np.arctan(f2 / f1+np.finfo(float).eps)) ** 2) ** 2) * (f1 ** 2 + f2 ** 2 - 2.3 ** 2)) >= 0   #np.finfo(float).eps是 NumPy 库中的一个常量，它表示最小的正数，使得 .这被称为机器 epsilon，用于避免除以零等问题或执行稳定的数值

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        violation_c3 = 0 if c3 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCP6_c1(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    G = np.sqrt(np.abs(np.sin(0.5 * np.pi * t)))    #计算G
    actual_number = min(number, len(sample))  # 关键修复：防止越界
    for i in range(actual_number):
        x = sample[i]
        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]
        x = np.array(x)  # 将x转换为NumPy数组
        g = 1 + 6 * np.sum(x[1:] ** 2)
        f1 = g * x[0]
        f2 = g * (1 - x[0])
        c1 = f1 + f2 - (4.5 + 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.6))) <= 0
        c2 = (f1 * np.cos(- np.pi / 4) - f2 * np.sin(- np.pi / 4)) ** 2 / 1.1 ** 2 + (f1 * np.sin(- np.pi / 4) + f2 * np.cos(- np.pi / 4)) ** 2 / (0.1 + G) ** 2 >= (0.1 + G) ** 2
        c3 = (f1 + f2 - (3.2 - G - 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.5)))) * (f1 + f2 - (2 - 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.5)))) >= 0
        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        #violation_c2 = 0 if c2 else 1
        #violation_c3 = 0 if c3 else 1

        # 总违反度
        total_violation = violation_c1 #+ violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons


def constraint_DCP6_c1c2(sample, V, min_val, max_val, number, t):
    sample = sample.tolist()
    X_cons = []
    G = np.sqrt(np.abs(np.sin(0.5 * np.pi * t)))  # 计算G
    actual_number = min(number, len(sample))  # 关键修复：防止越界
    for i in range(actual_number):
        x = sample[i]
        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]
        x = np.array(x)  # 将x转换为NumPy数组
        g = 1 + 6 * np.sum(x[1:] ** 2)
        f1 = g * x[0]
        f2 = g * (1 - x[0])
        c1 = f1 + f2 - (4.5 + 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.6))) <= 0
        c2 = (f1 * np.cos(- np.pi / 4) - f2 * np.sin(- np.pi / 4)) ** 2 / 1.1 ** 2 + (
                    f1 * np.sin(- np.pi / 4) + f2 * np.cos(- np.pi / 4)) ** 2 / (0.1 + G) ** 2 >= (0.1 + G) ** 2
        c3 = (f1 + f2 - (3.2 - G - 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.5)))) * (
                    f1 + f2 - (2 - 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.5)))) >= 0
        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        # violation_c3 = 0 if c3 else 1

        # 总违反度
        total_violation = violation_c1  + violation_c2 #+ violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons


def constraint_DCP6_c1c2c3(sample, V, min_val, max_val, number, t):
    sample = sample.tolist()
    X_cons = []
    G = np.sqrt(np.abs(np.sin(0.5 * np.pi * t)))  # 计算G
    actual_number = min(number, len(sample))  # 关键修复：防止越界
    for i in range(actual_number):
        x = sample[i]
        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]
        x = np.array(x)  # 将x转换为NumPy数组
        g = 1 + 6 * np.sum(x[1:] ** 2)
        f1 = g * x[0]
        f2 = g * (1 - x[0])
        c1 = f1 + f2 - (4.5 + 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.6))) <= 0
        c2 = (f1 * np.cos(- np.pi / 4) - f2 * np.sin(- np.pi / 4)) ** 2 / 1.1 ** 2 + (f1 * np.sin(- np.pi / 4) + f2 * np.cos(- np.pi / 4)) ** 2 / (0.1 + G) ** 2 >= (0.1 + G) ** 2
        c3 = (f1 + f2 - (3.2 - G - 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.5)))) * (f1 + f2 - (2 - 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.5)))) >= 0
        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        violation_c3 = 0 if c3 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCP8_c1(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    G = np.sin(0.5 * np.pi * t)    #计算G
    actual_number = min(number, len(sample))  # 关键修复：防止越界
    for i in range(actual_number):
        x = sample[i]
        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]
        x = np.array(x)  # 将x转换为NumPy数组
        g = 1 + np.sum(np.abs(x[1:] - G) ** 2 - np.cos(np.pi * (x[1:] - G)) + 1) ** 2
        f1 = g * x[0]
        f2 = g * (1 - x[0])
        c1 = (np.sqrt(f1) + np.sqrt(f2) - 0.95 - 0.5 * np.abs(G)) * (f1 ** 1.5 + f2 ** 1.5 - 1.3 ** 1.5) >= 0
        # c2 = (0.8 * f1 + f2 - (2.5 + 0.08 * np.sin(2 * np.pi * (f2 - f1)))) * ((0.93 + np.abs(G) / 3) * f1 + f2 - (2.7 + 0.5 * np.abs(G) + 0.08 * np.sin(2 * np.pi * (f2 - f1)))) >= 0
        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        #violation_c2 = 0 if c2 else 1
        #violation_c3 = 0 if c3 else 1

        # 总违反度
        total_violation = violation_c1 #+ violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons


def constraint_DCP8_c1c2(sample, V, min_val, max_val, number, t):
    sample = sample.tolist()
    X_cons = []
    G = np.sin(0.5 * np.pi * t)  # 计算G
    for i in range(number):
        x = sample[i]
        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]
        x = np.array(x)  # 将x转换为NumPy数组
        g = 1 + np.sum(np.abs(x[1:] - G) ** 2 - np.cos(np.pi * (x[1:] - G)) + 1) ** 2
        f1 = g * x[0]
        f2 = g * (1 - x[0])
        c1 = (np.sqrt(f1) + np.sqrt(f2) - 0.95 - 0.5 * np.abs(G)) * (f1 ** 1.5 + f2 ** 1.5 - 1.3 ** 1.5) >= 0
        c2 = (0.8 * f1 + f2 - (2.5 + 0.08 * np.sin(2 * np.pi * (f2 - f1)))) * ((0.93 + np.abs(G) / 3) * f1 + f2 - (2.7 + 0.5 * np.abs(G) + 0.08 * np.sin(2 * np.pi * (f2 - f1)))) >= 0
        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        # violation_c3 = 0 if c3 else 1

        # 总违反度
        total_violation = violation_c1  + violation_c2 #+ violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP1_c1(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.max([3.5 - 0.14 * t, 0.7 + 0.14 * t])
    m = np.max([1.43 - 0.05 * t, 0.43 + 0.05 * t])
    w = 2
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        #c2 = f1 + f2 - 6 < 0
        #c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        #violation_c2 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 #+ violation_c2

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP1_c1c2(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.max([3.5 - 0.14 * t, 0.7 + 0.14 * t])
    m = np.max([1.43 - 0.05 * t, 0.43 + 0.05 * t])
    w = 2
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        #c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP1_c1c2c3(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.max([3.5 - 0.14 * t, 0.7 + 0.14 * t])
    m = np.max([1.43 - 0.05 * t, 0.43 + 0.05 * t])
    w = 2
    actual_number = min(number, len(sample))  # 关键修复：防止越界
    for i in range(actual_number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        violation_c3 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP2_c1(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.max([2.5 - 0.05 * t, 1.5 + 0.05 * t])
    m = np.max([1.16 - 0.075 * t, -0.34 + 0.075 * t])
    w = 2
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        #c2 = f1 + f2 - 6 < 0
        #c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        #violation_c2 = 0 if c2 else 1
        #violation_c3 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 #+ violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP2_c1c2(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.max([2.5 - 0.05 * t, 1.5 + 0.05 * t])
    m = np.max([1.16 - 0.075 * t, -0.34 + 0.075 * t])
    w = 2
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        #c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        #violation_c3 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2 #+ violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP2_c1c2c3(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.max([2.5 - 0.05 * t, 1.5 + 0.05 * t])
    m = np.max([1.16 - 0.075 * t, -0.34 + 0.075 * t])
    w = 2
    actual_number = min(number, len(sample))  # 关键修复：防止越界
    for i in range(actual_number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        violation_c3 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP7_c1(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.min([2.1 + 0.14 * t, 4.9 - 0.14 * t])
    m = np.min([0.93 + 0.05 * t, 1.93 - 0.05 * t])
    w = 6 * np.sin(0.2 * np.pi * (t + 1))
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        #c2 = f1 + f2 - 6 < 0
        #c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        #violation_c2 = 0 if c2 else 1
        #violation_c3 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 #+ violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP7_c1c2(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.min([2.1 + 0.14 * t, 4.9 - 0.14 * t])
    m = np.min([0.93 + 0.05 * t, 1.93 - 0.05 * t])
    w = 6 * np.sin(0.2 * np.pi * (t + 1))
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        #c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        #violation_c3 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2 #+ violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP7_c1c2c3(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.min([2.1 + 0.14 * t, 4.9 - 0.14 * t])
    m = np.min([0.93 + 0.05 * t, 1.93 - 0.05 * t])
    w = 6 * np.sin(0.2 * np.pi * (t + 1))
    actual_number = min(number, len(sample))  # 关键修复：防止越界
    for i in range(actual_number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        violation_c3 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons
def constraint_DCMOP8_c1(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.max([2 + 0.05 * t, 3 - 0.05 * t])
    m = np.max([0.41 + 0.075 * t, 1.91 - 0.075 * t])
    w = 6 * np.sin(0.2 * np.pi * (t + 1))
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        #c2 = f1 + f2 - 6 < 0
        #c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        #violation_c2 = 0 if c2 else 1
        #violation_c3 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 #+ violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP8_c1c2(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.max([2 + 0.05 * t, 3 - 0.05 * t])
    m = np.max([0.41 + 0.075 * t, 1.91 - 0.075 * t])
    w = 6 * np.sin(0.2 * np.pi * (t + 1))
    for i in range(number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        #c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        #violation_c3 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2 #+ violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons

def constraint_DCMOP8_c1c2c3(sample, V, min_val, max_val, number,t):
    sample = sample.tolist()
    X_cons = []
    s = np.max([2 + 0.05 * t, 3 - 0.05 * t])
    m = np.max([0.41 + 0.075 * t, 1.91 - 0.075 * t])
    w = 6 * np.sin(0.2 * np.pi * (t + 1))
    actual_number = min(number, len(sample))  # 关键修复：防止越界
    for i in range(actual_number):
        x = sample[i]

        # 修正样本的范围
        for j in range(V):
            if x[j] > max_val[j]:
                x[j] = max_val[j]
            elif x[j] < min_val[j]:
                x[j] = min_val[j]

        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        c3 = m < 6

        # 计算违反度，满足约束记为0，不满足记为1
        violation_c1 = 0 if c1 else 1
        violation_c2 = 0 if c2 else 1
        violation_c3 = 0 if c2 else 1

        # 总违反度
        total_violation = violation_c1 + violation_c2 + violation_c3

        # 向列表中添加单个元素
        x = np.append(x, total_violation)
        x_copy = copy.deepcopy(x)
        X_cons.append(x_copy)  # 变量+约束值

    # 列表转换为 array
    X_cons = np.array(X_cons)  # V+1维度
    return X_cons
