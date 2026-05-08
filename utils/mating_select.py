import numpy as np
def tournamentsel(pop,V):
    pop = pop.tolist()       # 直接选择索引小的即可，如果均为可行解，则选择拥挤距离大的，如果均为不可行，则选择约束违反小的，否则选择可行的
    n = len(pop)
    s = np.random.choice(n, 2, replace=False)  # 随机选择两个个体
    if s[0]<s[1]:
        p=pop[s[0]]   # 变量+目标值+rank+拥挤距离
    else:
        p=pop[s[1]]
    return p[:V]
