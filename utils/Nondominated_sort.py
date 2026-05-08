import copy
import numpy as np
def fast_non_dominated_sort(population, fitness_values):
    # population: 种群，每个个体表示为一个列表
    # fitness_values: 对应于种群中个体的适应度列表

    # 初始化非支配级别和每个个体的支配计数、被支配解集合
    levels = {}
    dominated_count = {}
    dominated_set = {}

    for i in range(len(population)):
        levels[i] = 0
        dominated_count[i] = 0
        dominated_set[i] = set()

    # 计算非支配关系
    for i in range(len(population)):
        for j in range(len(population)):
            if i != j:
                if all(fitness_values[i][k] <= fitness_values[j][k] for k in range(len(fitness_values[i])-1)):   # 只比较两个目标值
                    dominated_set[i].add(j)     # 支配的个体
                elif all(fitness_values[i][k] >= fitness_values[j][k] for k in range(len(fitness_values[i])-1)):
                    dominated_count[i] += 1  # 被dominated_count个个体支配

        if dominated_count[i] == 0:
            levels[i] = 1

    fronts = []
    current_front = [i for i in range(len(population)) if levels[i] == 1]

    while current_front:
        next_front = []
        for i in current_front:
            for j in dominated_set[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0:
                    levels[j] = levels[i] + 1
                    next_front.append(j)

        fronts.append(current_front)
        current_front = next_front
    Distances = []
    for front in fronts:  # fronts包含多个前沿，每个前沿都是非支配集合
        # 计算拥挤距离
        distances = [0.0] * len(front)
        if len(distances) == 1:
            distances[0] = float('inf')
        else:

            for obj_index in range(len(fitness_values[0])-1):
                # 使用排序后的顺序更新distances列表
                sorted_front = sorted(front, key=lambda x: fitness_values[x][obj_index])

                # 计算拥挤距离
                # 排序前是[0,2],排序后是[2,0],将排序后的首末的元素的排序前对应的位置的dis设置为inf，目的：输出的是未排序的个体对应的距离
                distances[front.index(sorted_front[0])] = distances[front.index(sorted_front[-1])] = float( 'inf')  # 两个边界个体的拥挤距离设为无穷大
                for i in range(1, len(sorted_front) - 1):
                    distances[front.index(sorted_front[i])] += fitness_values[sorted_front[i + 1]][obj_index] - fitness_values[sorted_front[i - 1]][obj_index]
        distance_copy = copy.deepcopy(distances)
        Distances.append(distance_copy)

    for i in range(len(fronts)):   # 将rank保留至obj后，dis保存至rank后
        sub_list1 = fronts[i]
        sub_list2 = Distances[i]
        for k in range(len(sub_list1)):
            fitness_values[sub_list1[k]].append(i + 1)
            fitness_values[sub_list1[k]].append(sub_list2[k])
    population = np.array(population)
    fitness_values = np.array(fitness_values)
    # 使用 np.hstack() 函数横向连接矩阵
    result_sort = np.hstack((population, fitness_values))

    # 排序
    # 根据rank【排序，升序，最小rank=1
    result_sort = result_sort[result_sort[:, -2].argsort()]  # array
    # 在同一rank内根据拥挤距离排序
    rank_sum = 0
    for i in range(len(fronts)):
        rank_i_num = len(fronts[i])
        result_sort1 = result_sort[rank_sum:rank_sum+rank_i_num,:]
        result_sort1= result_sort1[result_sort1[:, -1].argsort()[::-1]]  # array
        result_sort[rank_sum:rank_sum + rank_i_num] = result_sort1
        rank_sum= rank_sum+rank_i_num


    return result_sort    # 变量+目标值+rank+拥挤距离


# pop=[[1,2,3],[4,2.5,3],[4,5,6],[8,4,2],[8,52,4]]
# obj = [[1,1,1],[1,2.5,3],[0.5,2,6],[4,5,6],[0.5,0.1,0.6]]
# fitness_values = fast_non_dominated_sort(pop,obj)
# print(fitness_values)






