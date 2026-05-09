#!/usr/bin/ python
# -*- coding: utf-8 -*-
# Python version: 3.6

import copy
import numpy as np
import matplotlib.pyplot as plt
import os
import random
import scipy.io
import tensorflow as tf
from tensorflow.keras import layers
from utils.sampling import consdata_deal, Generate_Data  # 分样本
from utils.sample import DCP3_population, DCP2_population, DCP6_population, DCMOP1_population, DCMOP2_population, \
    DCMOP8_population, generateDATA_DCP2, generateDATA_DCP3, generateDATA_DCP6, generateDATA_DCMOP1, \
    generateDATA_DCMOP2, generateDATA_DCMOP8, generateDATA_DCP8, generateDATA_DCMOP7
from models.VAE import VAEGenerator, VAEDiscriminator, train
from utils.options import args_parser
from models.Fed import FedAvg1, FedAvg2, FedAvg3
from utils.constraint_calculate import constraint_DCP3_c1, constraint_DCP2_c1, constraint_DCP6_c1, constraint_DCP2_c1c2, \
    constraint_DCP3_c1c2, constraint_DCP6_c1c2, constraint_DCP6_c1c2c3, constraint_DCMOP1_c1, constraint_DCMOP8_c1c2, \
    constraint_DCMOP2_c1, constraint_DCMOP8_c1, constraint_DCMOP1_c1c2, constraint_DCMOP2_c1c2, \
    constraint_DCMOP1_c1c2c3, constraint_DCMOP2_c1c2c3, constraint_DCMOP8_c1c2c3, constraint_DCP3_c1c2c3, \
    constraint_DCP8_c1, constraint_DCP8_c1c2, constraint_DCMOP7_c1, constraint_DCMOP7_c1c2, constraint_DCMOP7_c1c2c3
from utils.objective_value import objective_calculate
from utils.object import objective_DCP2_c1, objective_DCP3_c1, objective_DCP6_c1, objective_DCP2_c1c2, \
    objective_DCP3_c1c2, objective_DCP6_c1c2, objective_DCP3_c1c2c3, objective_DCP6_c1c2c3, objective_DCMOP1_c1, \
    objective_DCMOP2_c1, objective_DCMOP1_c1c2, objective_DCMOP8_c1c2, objective_DCMOP8_c1, objective_DCMOP2_c1c2, \
    objective_DCMOP1_c1c2c3, objective_DCMOP8_c1c2c3, objective_DCMOP2_c1c2c3, objective_DCP8_c1, objective_DCP8_c1c2, \
    objective_DCMOP7_c1, objective_DCMOP7_c1c2, objective_DCMOP7_c1c2c3
from utils.Nondominated_sort import fast_non_dominated_sort
from utils.mating_select import tournamentsel
from utils.crossover import Crossover
from utils.mutate import Mutate

if __name__ == '__main__':
    # ============ 参数设置 ============
    InputLength = 10
    M = 3  # 总目标数（注：后续折衷解选择中只绘制前 M-1 个目标）
    V = 10
    popu_size = 200  # 种群规模（同时也是子问题数量）
    sample_number = 200
    gen = 1  # 进化代数
    pCrossover = 0.8  # 交叉率
    nCrossover = 2 * round(pCrossover * popu_size / 2)  # 子代个数（原代码中用于生成种群时的数量，DMOEA/D中使用邻域更新，不采用整体并集更新）
    pMutation = 0.05  # 变异率
    nMutation = round(pMutation * popu_size)  # 变异个数
    mu = 0.02  # 突变概率

    # ============ 决策变量范围 ============
    """###guoyinan决策变量范围###"""
    # DCP3决策变量取值[0,1]^n
    # min_val = np.zeros(V)  # 决策变量最小值
    # max_val = np.ones(V)  # 决策变量最大值
    # DCP2,DCP6,DCP8决策变量取值
    min_val = [0] + [-1] * (V - 1)  # 第一个变量的最小值为0，其他变量的最小值为-1
    max_val = [1] + [1] * (V - 1)  # 第一个变量的最大值为1，其他变量的最大值为1
    """###chenqingda决策变量范围###"""
    # min_val = [0] + [0] * (V - 1)  # 第一个变量的最小值为0，其他变量的最小值为0
    # max_val = [1] + [2] * (V - 1)  # 第一个变量的最大值为1，其他变量的最大值为2

    # ============ 文件保存路径 ============
    checkpoint_dir1 = 'outputs/DMOEA/initialization_pop'
    checkpoint_dir2 = 'outputs/DMOEA/front_solu'
    checkpoint_dir3 = 'outputs/DMOEA/compromise_solu'
    save_path = 'outputs/DMOEA/PF_picture'
    for _path in (checkpoint_dir1, checkpoint_dir2, checkpoint_dir3, save_path):
        os.makedirs(_path, exist_ok=True)

    # ============ 外层循环：调度周期 ============
    for t in [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]:  # 调度周期
    #for t in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]:
        # 生成数据
        #DCP2_pop_c1, DCP2_pop_c2 = generateDATA_DCP2(sample_number, V, min_val, max_val, t)
        #DCP3_pop_c1, DCP3_pop_c2, DCP3_pop_c3 = generateDATA_DCP3(sample_number, V, min_val, max_val, t)
        #DCP6_pop_c1, DCP6_pop_c2, DCP6_pop_c3 = generateDATA_DCP6(popu_size, V, min_val, max_val, t)
        DCP8_pop_c1, DCP8_pop_c2 = generateDATA_DCP8(sample_number, V, min_val, max_val, t)
        #DCMOP1_pop_c1, DCMOP1_pop_c2, DCMOP1_pop_c3 = generateDATA_DCMOP1(sample_number, V, min_val, max_val, t)
        #DCMOP2_pop_c1, DCMOP2_pop_c2, DCMOP2_pop_c3 = generateDATA_DCMOP2(sample_number, V, min_val, max_val, t)
        #DCMOP7_pop_c1, DCMOP7_pop_c2, DCMOP7_pop_c3 = generateDATA_DCMOP7(sample_number, V, min_val, max_val, t)
        #DCMOP8_pop_c1, DCMOP8_pop_c2, DCMOP8_pop_c3 = generateDATA_DCMOP8(sample_number, V, min_val, max_val, t)

        # ====== 约束流动设置 ======
        for epoch in range(1):
            #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            #if t in [0, 0.05, 0.45]:
            if t in [0, 0.05, 0.2, 0.45]:
                # 加载约束1 c1
                test_data = DCP8_pop_c1
            #elif t in [3, 4, 5, 12]:
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                # 加载约束1 c1和约束2 c2
                array_data_c1 = np.array(DCP8_pop_c1)
                array_data_c2 = np.array(DCP8_pop_c2)
                half_length = len(array_data_c1) // 2
                indices_c1 = np.random.choice(len(array_data_c1), half_length, replace=False)
                indices_c2 = np.random.choice(len(array_data_c2), half_length, replace=False)
                selected_c1 = array_data_c1[indices_c1]
                selected_c2 = array_data_c2[indices_c2]
                test_data = np.concatenate((selected_c1, selected_c2))
                np.random.shuffle(test_data)
            elif t in [10, 11, 13, 14, 15]:
            #elif t in [0.2, 0.25, 0.3]:
                # 加载约束1、约束2、约束3
                array_data_c1 = np.array(DCP6_pop_c1)
                array_data_c2 = np.array(DCP6_pop_c2)
                array_data_c3 = np.array(DCP6_pop_c3)
                length = len(array_data_c1) // 3
                indices_c1 = np.random.choice(len(array_data_c1), length, replace=False)
                indices_c2 = np.random.choice(len(array_data_c2), length, replace=False)
                indices_c3 = np.random.choice(len(array_data_c3), length, replace=False)
                selected_c1 = array_data_c1[indices_c1]
                selected_c2 = array_data_c2[indices_c2]
                selected_c3 = array_data_c3[indices_c3]
                test_data = np.concatenate((selected_c1, selected_c2, selected_c3))
                np.random.shuffle(test_data)

        # ====== 样本约束计算，生成初始种群 ======
        #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
        #if t in [0, 0.05, 0.45]:
        if t in [0, 0.05, 0.2, 0.45]:
            sample_cons = constraint_DCP8_c1(test_data, V, min_val, max_val, sample_number, t)
        #elif t in [3, 4, 5, 12]:
        #elif t in [0.1, 0.15, 0.35, 0.4]:
        elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
            sample_cons = constraint_DCP8_c1c2(test_data, V, min_val, max_val, sample_number, t)
        elif t in [10, 11, 13, 14, 15]:
        #elif t in [0.2, 0.25, 0.3]:
            sample_cons = constraint_DCP6_c1c2c3(test_data, V, min_val, max_val, sample_number, t)
        # 按约束违反值升序排列
        sorted_sample_cons = sample_cons[sample_cons[:, -1].argsort()]

        # 选择前popu_size个个体作为初始种群（决策变量部分）
        ini_fea_num = np.count_nonzero(sorted_sample_cons[:, -1] == 0)
        if ini_fea_num >= popu_size:
            pop_dec = sorted_sample_cons[:popu_size, :V]
        else:
            pop_dec = sorted_sample_cons[:popu_size, :V]

        # ====== 根据不同调度周期选择目标函数 ======
        #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
        #if t in [0, 0.05, 0.45]:
        if t in [0, 0.05, 0.2, 0.45]:
            obj_func = objective_DCP8_c1
            pop_obj = obj_func(pop_dec, t, M, V, popu_size)
        #elif t in [3, 4, 5, 12]:
        #elif t in [0.1, 0.15, 0.35, 0.4]:
        elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
            obj_func = objective_DCP8_c1c2
            pop_obj = obj_func(pop_dec, t, M, V, popu_size)
        elif t in [10, 11, 13, 14, 15]:
        #elif t in [0.2, 0.25, 0.3]:
            obj_func = objective_DCP6_c1c2c3
            pop_obj = obj_func(pop_dec, t, M, V, popu_size)
        # 同时保存每个个体的约束违反（假设约束值在sorted_sample_cons中最后一列）
        pop_cons = sorted_sample_cons[:popu_size, -1]

        # ====== 保存初始种群 ======
        ini_pop_path = os.path.join(checkpoint_dir1, f't={t}.npy')
        np.save(ini_pop_path, np.hstack((pop_dec, pop_obj, pop_cons.reshape(-1, 1))))

        # ====== DMOEA/D部分 ======
        # 1. 生成权重向量并构建邻域结构
        # 此处目标维数按obj_func计算结果的列数确定
        pop_obj = np.array(pop_obj)
        num_obj = pop_obj.shape[1]
        # 随机生成权重向量并归一化（也可采用系统化生成方式）
        weights = np.random.rand(popu_size, num_obj)
        weights = weights / np.sum(weights, axis=1, keepdims=True)
        # 设定邻域规模T（常取20）
        T_neighbor = 20
        neighbors = np.zeros((popu_size, T_neighbor), dtype=int)
        for i in range(popu_size):
            distances = np.linalg.norm(weights - weights[i], axis=1)
            neighbors[i] = np.argsort(distances)[:T_neighbor]

        # 2. 初始化理想点z（优先采用可行解更新）
        feasible_idx = np.where(pop_cons == 0)[0]
        if len(feasible_idx) > 0:
            z = np.min(pop_obj[feasible_idx, :], axis=0)
        else:
            z = np.min(pop_obj, axis=0)

        # 3. 进化迭代（DMOEA/D的邻域更新方式）
        delta = 0.9  # 邻域选择概率
        for iteration in range(gen):
            # 对每个子问题（即种群中每个个体）进行更新
            for i in range(popu_size):
                # 选择配对父代：以概率delta从邻域中选，否则从整个种群中选
                if random.random() < delta:
                    mating_pool = neighbors[i]
                else:
                    mating_pool = np.arange(popu_size)
                # 随机选择两个父代（不重复）
                if len(mating_pool) >= 2:
                    idx1, idx2 = random.sample(list(mating_pool), 2)
                else:
                    idx1, idx2 = random.sample(range(popu_size), 2)
                idx1 = np.random.randint(0, len(pop_dec))  # 取值范围在0到len(pop_dec)-1
                idx2 = np.random.randint(0, len(pop_dec))  # 取值范围在0到len(pop_dec)-1
                parent1 = pop_dec[idx1]
                parent2 = pop_dec[idx2]
                # 交叉生成两个子代
                child1, child2 = Crossover(parent1, parent2, V, min_val, max_val)
                # 对两个子代进行变异
                child1 = Mutate(np.array(child1), V, min_val, max_val)
                child2 = Mutate(np.array(child2), V, min_val, max_val)
                # 分别对两个子代进行处理
                for child in [child1, child2]:
                    # 计算子代约束违反及目标值（注意目标函数与约束函数的选择与t相关）
                    child_arr = np.array(child).reshape(1, V)
                    #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
                    #if t in [0, 0.05, 0.45]:
                    if t in [0, 0.05, 0.2, 0.45]:
                        child_cons = constraint_DCP8_c1(child_arr, V, min_val, max_val, 1, t)
                    #elif t in [3, 4, 5, 12]:
                    #elif t in [0.1, 0.15, 0.35, 0.4]:
                    elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                        child_cons = constraint_DCP8_c1c2(child_arr, V, min_val, max_val, 1, t)
                    elif t in [10, 11, 13, 14, 15]:
                    #elif t in [0.2, 0.25, 0.3]:
                        child_cons = constraint_DCP6_c1c2c3(child_arr, V, min_val, max_val, 1, t)
                    child_obj = obj_func(child_arr, t, M, V, 1)[0]  # 取第一行结果
                    child_violation = child_cons[0, -1]
                    # 更新理想点（仅对可行解更新）
                    if child_violation == 0:
                        z = np.minimum(z, child_obj)
                    # 对当前子问题i的邻域内的每个子问题进行更新
                    #for j in neighbors[i]:
                    for j in range(min(len(pop_cons), len(pop_dec))):
                        # 计算当前个体j的标量化函数值
                        if pop_cons[j] > 0:
                            f_scalar_current = 1e6
                        else:
                            f_scalar_current = np.max(weights[j] * np.abs(pop_obj[j] - z))
                        # 计算子代的标量化函数值
                        if child_violation > 0:
                            f_scalar_child = 1e6
                        else:
                            f_scalar_child = np.max(weights[j] * np.abs(child_obj - z))
                        # 若子代在标量化意义下更优，则替换个体j
                        if f_scalar_child < f_scalar_current:
                            pop_dec[j] = child_arr.flatten()
                            pop_obj[j] = child_obj
                            pop_cons[j] = child_violation
            print("迭代次数：{} 完成".format(iteration + 1))

        # ====== 最终提取非支配解及优良解选择 ======
        feasible_idx = np.where(pop_cons == 0)[0]
        if len(feasible_idx) > 0:
            # 构造包含决策变量、目标值和约束违反的矩阵
            final_pop = np.hstack(
                (pop_dec[feasible_idx], pop_obj[feasible_idx], pop_cons[feasible_idx].reshape(-1, 1)))
            # 非支配排序（fast_non_dominated_sort要求传入列表，因此都转换为列表）
            sorted_result = fast_non_dominated_sort(pop_dec[feasible_idx].tolist(), pop_obj[feasible_idx].tolist())
            non_solus = np.array(sorted_result)
            # 选择Rank为1的非支配解（假设倒数第二列存放rank）
            fea_non_solus = non_solus[non_solus[:, -2] == 1]
            if len(fea_non_solus) > 0:
                # 若非支配解数量太多，则从中挑选代表性较好的若干解
                desired_num = 35  # 期望保留的优秀解数量，可自行调整
                if fea_non_solus.shape[0] > desired_num:
                    # 按拥挤距离（最后一列）降序排序：拥挤距离越大，说明该解所在区域较稀疏，更具代表性
                    sorted_rank1 = fea_non_solus[np.argsort(-fea_non_solus[:, -1])]
                    good_solutions = sorted_rank1[:desired_num, :]
                else:
                    good_solutions = fea_non_solus

                # 计算折衷解选择（以前M-1个目标为依据，这里以F1和F2为例）
                two_obj = good_solutions[:, V:V + M - 1]  # 前 M-1 个目标值
                min_cost = np.min(two_obj[:, 0])
                max_cost = np.max(two_obj[:, 0])
                min_co = np.min(two_obj[:, 1])
                max_co = np.max(two_obj[:, 1])
                satisfied_degree = []
                for k in range(two_obj.shape[0]):
                    cost = two_obj[k, 0]
                    co = two_obj[k, 1]
                    if cost <= min_cost:
                        degree_1 = 1
                    elif cost >= max_cost:
                        degree_1 = 0
                    else:
                        degree_1 = (max_cost - cost) / (max_cost - min_cost)
                    if co <= min_co:
                        degree_2 = 1
                    elif co >= max_co:
                        degree_2 = 0
                    else:
                        degree_2 = (max_co - co) / (max_co - min_co)
                    satisfied_degree.append(degree_1 + degree_2)
                satisfied_degree = np.array(satisfied_degree)
                satisfied_degree = satisfied_degree / np.sum(satisfied_degree)
                max_index = np.argmax(satisfied_degree)
                compromise_solution = good_solutions[max_index, :V]
                compromise_solution_obj = two_obj[max_index, :]
                x_best = compromise_solution

                # 保存非支配解与折衷解
                front_pop_path = os.path.join(checkpoint_dir2, f't={t}.npy')
                np.save(front_pop_path, fea_non_solus)
                compromise_indi_path = os.path.join(checkpoint_dir3, f't={t}.npy')
                np.save(compromise_indi_path, fea_non_solus[max_index, :])

                # 绘图保存
                plt.scatter(two_obj[:, 0].tolist(), two_obj[:, 1].tolist(), marker='o', color='blue',
                            label='optimal solutions')
                plt.scatter(compromise_solution_obj[0], compromise_solution_obj[1], marker='o', color='red',
                            label='compromise solution')
                plt.xlabel('F1')
                plt.ylabel('F2')
                plt.title('DCP8')
                plt.legend()
                filename = os.path.join(save_path, f't={t}.png')
                plt.savefig(filename)
                plt.clf()
        print("t={}下进化完成，最终可行解个体数：{}".format(t, len(two_obj)))
        #print("t={}下进化完成，最终可行解个体数：{}".format(t, np.count_nonzero(pop_cons == 0)))
