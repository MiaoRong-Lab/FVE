#!/usr/bin/ python
# -*- coding: utf-8 -*-
# Python version: 3.6

# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
import copy
import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.io
import tensorflow as tf
from tensorflow.keras import layers
import random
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

def tribe_classfication(population, V, M):
    """部落分类操作"""
    feasible_tribe = []
    infeasible_tribe = []  # 这个列表的元素应该是(ind, tribe_flag)格式
    for ind in population:
        if ind[-3] == 0:
            feasible_tribe.append(ind)
        else:
            obj_values = ind[V:V+M]
            avg_obj = np.mean(obj_values)
            # 计算整个种群不可行个体的目标值中位数
            all_infeasible_objs = [np.mean(x[V:V+M]) for x in population if x[-3] != 0]
            if len(all_infeasible_objs) > 0:
                median_val = np.percentile(all_infeasible_objs, 50)
                tribe_flag = 0 if avg_obj < median_val else 1
                infeasible_tribe.append((ind, tribe_flag))
    return feasible_tribe, infeasible_tribe
def dynamic_response(previous_pop, t, previous_t, V, M):
    """动态响应策略"""
    delta_t = t - previous_t
    response_pop = []
    for ind in previous_pop:
        new_ind = ind.copy()
        # 对距离变量进行调整（示例调整前50%变量）
        adjustment = 0.1 * np.random.randn(V//2)
        new_ind[:V//2] += adjustment * delta_t

        # 边界处理
        new_ind = np.clip(new_ind, min_val, max_val)
        response_pop.append(new_ind)
    return response_pop

if __name__ == '__main__':
    # build model
    InputLength = 10
    M = 3
    V = 10
    popu_size = 200
    sample_number = 200
    gen = 20  # 进化迭代次数
    pCrossover = 0.8  # 交叉率
    nCrossover = 2 * round(pCrossover * popu_size / 2)  # 子代个数
    pMutation = 0.05  # 变异率
    nMutation = round(pMutation * popu_size)  # 变异数量
    mu = 0.02  # 突变概率
    previous_t = 0
    previous_pop = None

    """###guoyinan决策变量范围###"""
    # DCP3决策变量取值[0,1]^n
    # min_val = np.zeros(V)  # 决策变量最小值
    # max_val = np.ones(V)  # 决策变量最大值
    # DCP2,DCP6,DCP8决策变量取值
    # min_val = [0] + [-1] * (V - 1)  # 第一个变量的最小值为0，其他变量的最小值为-1
    # max_val = [1] + [1] * (V - 1)  # 第一个变量的最大值为1，其他变量的最大值为1
    """###chenqingda决策变量范围###"""
    min_val = [0] + [0] * (V - 1)  # 第一个变量的最小值为0，其他变量的最小值为0
    max_val = [1] + [2] * (V - 1)  # 第一个变量的最大值为1，其他变量的最大值为2
    # 模拟训练并保存权重
    checkpoint_dir1 = 'outputs/mEDCMOA/initialization_pop'  # 保存初始种群
    checkpoint_dir2 = 'outputs/mEDCMOA/front_solu'  # 保存非支配解集
    checkpoint_dir3 = 'outputs/mEDCMOA/compromise_solu'  # 保存折衷解
    for _path in (checkpoint_dir1, checkpoint_dir2, checkpoint_dir3):
        os.makedirs(_path, exist_ok=True)
    #for t in [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]:  # 调度周期
    #for t in [0.2, 0.25, 0.3]:
    for t in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]:  # chenqingda调度周期
        # if previous_pop is not None and previous_t is not None:
        #     # 计算时间变化量
        #     delta_t = t - previous_t
        #     # 应用动态响应策略生成初始种群
        #     popu_sort = dynamic_response(previous_pop, t, previous_t, V, M)
        # else:
        #DCP2_pop_c1, DCP2_pop_c2 = generateDATA_DCP2(sample_number, V, min_val, max_val, t)
        #DCP3_pop_c1, DCP3_pop_c2, DCP3_pop_c3 = generateDATA_DCP3(sample_number, V, min_val, max_val, t)
        #DCP6_pop_c1, DCP6_pop_c2, DCP6_pop_c3 = generateDATA_DCP6(popu_size, V, min_val, max_val, t)
        #DCP8_pop_c1, DCP8_pop_c2 = generateDATA_DCP8(sample_number, V, min_val, max_val, t)
        #DCMOP1_pop_c1, DCMOP1_pop_c2, DCMOP1_pop_c3 = generateDATA_DCMOP1(sample_number, V, min_val, max_val, t)
        #DCMOP2_pop_c1, DCMOP2_pop_c2, DCMOP2_pop_c3 = generateDATA_DCMOP2(sample_number, V, min_val, max_val, t)
        #DCMOP7_pop_c1, DCMOP7_pop_c2, DCMOP7_pop_c3 = generateDATA_DCMOP7(sample_number, V, min_val, max_val, t)
        DCMOP8_pop_c1, DCMOP8_pop_c2, DCMOP8_pop_c3 = generateDATA_DCMOP8(sample_number, V, min_val, max_val, t)
        """###约束流动设置###"""
        for epoch in range(1):
            #if t in [0, 0.05, 0.45]:
            if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            #if t in [0, 0.05, 0.2, 0.45]:
                # 加载约束1 c1
                array_data_c1 = DCMOP8_pop_c1
                test_data = array_data_c1
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            elif t in [3, 4, 5, 12]:
            #elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                # 加载约束1 c1
                array_data_c1 = np.array(DCMOP8_pop_c1)
                # 加载约束2 c2
                array_data_c2 = np.array(DCMOP8_pop_c2)
                assert len(array_data_c1) == len(array_data_c2)
                half_length = len(array_data_c1) // 2
                indices_c1 = np.random.choice(len(array_data_c1), half_length, replace=False)
                indices_c2 = np.random.choice(len(array_data_c2), half_length, replace=False)
                selected_c1 = array_data_c1[indices_c1]
                selected_c2 = array_data_c2[indices_c2]
                test_data = np.concatenate((selected_c1, selected_c2))
                np.random.shuffle(test_data)
            #elif t in [0.2, 0.25, 0.3]:
            elif t in [10, 11, 13, 14, 15]:
                # 加载约束1 c1
                array_data_c1 = np.array(DCMOP8_pop_c1)
                # 加载约束2 c2
                array_data_c2 = np.array(DCMOP8_pop_c2)
                # 加载约束3 c3
                array_data_c3 = np.array(DCMOP8_pop_c3)
                length = len(array_data_c1) // 3
                indices_c1 = np.random.choice(len(array_data_c1), length, replace=False)
                indices_c2 = np.random.choice(len(array_data_c2), length, replace=False)
                indices_c3 = np.random.choice(len(array_data_c3), length, replace=False)
                selected_c1 = array_data_c1[indices_c1]
                selected_c2 = array_data_c2[indices_c2]
                selected_c3 = array_data_c3[indices_c3]
                test_data = np.concatenate((selected_c1, selected_c2, selected_c3))
                np.random.shuffle(test_data)
        """###计算样本约束违反，生成初始种群###"""
        #if t in [0, 0.05, 0.45]:
        if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
        #if t in [0, 0.05, 0.2, 0.45]:
            sample_cons = constraint_DCMOP8_c1(test_data, V, min_val, max_val, sample_number, t)  # array   变量+cons
        #elif t in [0.1, 0.15, 0.35, 0.4]:
        #elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
        elif t in [3, 4, 5, 12]:
            # 根据约束值排序整体排序,根据最后一列的值进行升序排列
            sample_cons = constraint_DCMOP8_c1c2(test_data, V, min_val, max_val, sample_number, t)  # array   变量+cons
        #elif t in [0.2, 0.25, 0.3]:
        elif t in [10, 11, 13, 14, 15]:
            sample_cons = constraint_DCMOP8_c1c2c3(test_data, V, min_val, max_val, sample_number, t)  # array   变量+cons
        sorted_sample_cons = sample_cons[sample_cons[:, -1].argsort()]  # array
        # 使用 np.count_nonzero 计算可行解的数量
        ini_fea_num = np.count_nonzero(sorted_sample_cons[:, -1] == 0)
        if ini_fea_num >= popu_size:  # 可行解数量太多
            ini_fea_pop = sorted_sample_cons[:ini_fea_num, :V]  # 可行解提取出来
            """###计算目标函数值###"""
            #if t in [0, 0.05, 0.45]:
            if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            #if t in [0, 0.05, 0.2, 0.45]:
                popul_objec = objective_DCMOP8_c1(ini_fea_pop, t, M, V, ini_fea_num)
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            elif t in [3, 4, 5, 12]:
            #elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                popul_objec = objective_DCMOP8_c1c2(ini_fea_pop, t, M, V, ini_fea_num)
            #elif t in [0.2, 0.25, 0.3]:
            elif t in [10, 11, 13, 14, 15]:
                popul_objec = objective_DCMOP8_c1c2c3(ini_fea_pop, t, M, V, ini_fea_num)
            # 非支配排序
            popu_sort = fast_non_dominated_sort(ini_fea_pop.tolist(), popul_objec)  # array # 变量+目标值+rank+拥挤距离，排好序的
            popu_sort = popu_sort[:popu_size, :]  # array# 变量+目标值+cons+rank+拥挤距离，排好序的
        else:  # 可行解数量不足
            ini_population = sorted_sample_cons[:popu_size, :V]
            """###计算目标函数值###"""
            #if t in [0, 0.05, 0.45]:
            if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            #if t in [0, 0.05, 0.2, 0.45]:
                popul_objec = objective_DCMOP8_c1(ini_population, t, M, V, popu_size)
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            #elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
            elif t in [3, 4, 5, 12]:
                popul_objec = objective_DCMOP8_c1c2(ini_population, t, M, V, popu_size)
            #elif t in [0.2, 0.25, 0.3]:
            elif t in [10, 11, 13, 14, 15]:
                popul_objec = objective_DCMOP8_c1c2c3(ini_population, t, M, V, popu_size)
            if ini_fea_num > 0:
                # 可行解非支配排序
                fea_pop = fast_non_dominated_sort(ini_population[:ini_fea_num, :].tolist(),popul_objec[:ini_fea_num])  # array # 变量+目标值+rank+拥挤距离
                max_rank = fea_pop[-1, -2]
                # 使用 np.hstack() 函数横向连接不可行种群和其目标值
                infea_pop = np.hstack((ini_population[ini_fea_num:, :], np.array(popul_objec[ini_fea_num:])))
                # 不可行解的rank=max_rank+1
                # 在infea_pop的最后一列添加一列max_rank+1
                infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                # 在infea_pop的最后一列添加一列0当拥挤距离
                infea_pop = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
                popu_sort = np.vstack((fea_pop, infea_pop))
            else:
                max_rank = 0
                # 使用 np.hstack() 函数横向连接不可行种群和其目标值
                infea_pop = np.hstack((ini_population[ini_fea_num:, :], np.array(popul_objec[ini_fea_num:])))
                # 不可行解的rank=max_rank+1
                # 在infea_pop的最后一列添加一列max_rank+1
                infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                # 在infea_pop的最后一列添加一列0当拥挤距离
                popu_sort = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
        # 生成完整的文件路径
        ini_pop_path = os.path.join(checkpoint_dir1, f't={t}.npy')
        np.save(ini_pop_path, popu_sort)

        # 部落分类
        feasible_tribe, infeasible_tribe = tribe_classfication(popu_sort, V, M)

        for iter in range(gen):  # 迭代进化
            # 部落进化
            offspring = []
            # 对可行部落和不可行部落分别处理
            infeasible_tribe_group0 = [ind for ind, flag in infeasible_tribe if flag == 0]
            infeasible_tribe_group1 = [ind for ind, flag in infeasible_tribe if flag == 1]
            for tribe in [feasible_tribe, infeasible_tribe_group0, infeasible_tribe_group1]:
                tribe_size = len(tribe)
                if tribe_size < 2:
                    continue
                # 部落内交叉
                for k in range(int(tribe_size * pCrossover)):
                    p1, p2 = random.sample(list(tribe), 2)
                    off1, off2 = Crossover(p1[:V], p2[:V], V, min_val, max_val)
                    offspring.extend([off1, off2])
                # 部落内变异
                for k in range(int(tribe_size * pMutation)):
                    p = random.choice(tribe)[:V]
                    offspring.append(Mutate(p, V, min_val, max_val))
            # 部落选择策略
            if len(infeasible_tribe) == 0:
                parent_off = np.vstack([
                    np.array(feasible_tribe)[:, :V],  # 可行部落（仅取决策变量部分）
                    np.array(offspring)  # 子代个体
                ])
            else:
                parent_off = np.vstack([
                    np.array(feasible_tribe)[:, :V],  # 可行部落（仅取决策变量部分）
                    #np.array([ind[:V] for ind, tribe_flag in infeasible_tribe if tribe_flag == 0]),  # 非支配不可行部落
                    np.array(offspring)  # 子代个体
                ])

            # for k in range(int(nCrossover / 2)):  # 生成父代
            #     p1 = tournamentsel(combined_pop, V)  # 列表
            #     p2 = tournamentsel(combined_pop, V)
            #     while p1 == p2:
            #         p2 = tournamentsel(combined_pop, V)
            #     # 交叉
            #     off1, off2 = Crossover(p1, p2, V, min_val, max_val)  # list
            #     off1_copy = copy.deepcopy(off1)
            #     off2_copy = copy.deepcopy(off2)
            #     offspring.append(off1_copy)
            #     offspring.append(off2_copy)
            # for k in range(int(nMutation)):  # 变异
            #     i = random.randint(1, popu_size)  # 1到nPop之间生成一个随机整数
            #     p = combined_pop[i - 1, :V]  # 抽取变异个体，注意Python中的索引从0开始
            #     off = Mutate(p, V, min_val, max_val)
            #     off_copy = copy.deepcopy(off)
            #     offspring.append(off_copy)
            # ### 环境选择
            # # 使用 vstack 将父代和子代纵向拼接
            # parent_off = np.vstack((popu_sort[:, :V], np.array(offspring)))
            """###计算样本约束违反###"""
            #if t in [0, 0.05, 0.45]:
            if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            #if t in [0, 0.05, 0.2, 0.45]:
                parent_off_cons = constraint_DCMOP8_c1(parent_off, V, min_val, max_val, len(parent_off), t)  # array   变量+cons
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            elif t in [3, 4, 5, 12]:
            #elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                # 根据约束值排序整体排序,根据最后一列的值进行升序排列
                parent_off_cons = constraint_DCMOP8_c1c2(parent_off, V, min_val, max_val, len(parent_off), t)  # array   变量+cons
            #elif t in [0.2, 0.25, 0.3]:
            elif t in [10, 11, 13, 14, 15]:
                parent_off_cons = constraint_DCMOP8_c1c2c3(parent_off, V, min_val, max_val, len(parent_off), t)  # array   变量+cons
            # 根据约束值排序整体排序
            # 根据最后一列的值进行升序排列
            sorted_parent_off_cons = parent_off_cons[parent_off_cons[:, -1].argsort()]  # array
            # 使用 np.count_nonzero 计算可行解的数量
            iter_fea_num = np.count_nonzero(sorted_parent_off_cons[:, -1] == 0)
            if iter_fea_num >= popu_size:  # 可行解数量太多
                iter_fea_pop = sorted_parent_off_cons[:iter_fea_num, :V]  # 可行解提取出来
                """###生成目标函数值###"""
                #if t in [0, 0.05, 0.45]:
                if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
                #if t in [0, 0.05, 0.2, 0.45]:
                    popul_objec = objective_DCMOP8_c1(iter_fea_pop, t, M, V, iter_fea_num)
                #elif t in [0.1, 0.15, 0.35, 0.4]:
                elif t in [3, 4, 5, 12]:
                #elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                    popul_objec = objective_DCMOP8_c1c2(iter_fea_pop, t, M, V, iter_fea_num)
                #elif t in [0.2, 0.25, 0.3]:
                elif t in [10, 11, 13, 14, 15]:
                    popul_objec = objective_DCMOP8_c1c2c3(iter_fea_pop, t, M, V, iter_fea_num)
                # 非支配排序
                popu_sort = fast_non_dominated_sort(iter_fea_pop.tolist(), popul_objec)  # array # 变量+目标值+rank+拥挤距离，排好序的
                popu_sort = popu_sort[:popu_size, :]  # array# 变量+目标值+cons+rank+拥挤距离，排好序的,200个
            else:
                iter_population = sorted_parent_off_cons[:popu_size, :V]
                # 计算初始种群目标函数值 可行+不可行
                """###生成目标函数值###"""
                #if t in [0, 0.05, 0.45]:
                if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
                #if t in [0, 0.05, 0.2, 0.45]:
                    popul_objec = objective_DCMOP8_c1(iter_population, t, M, V, popu_size)
                #elif t in [0.1, 0.15, 0.35, 0.4]:
                elif t in [3, 4, 5, 12]:
                #elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                    popul_objec = objective_DCMOP8_c1c2(iter_population, t, M, V, popu_size)
                #elif t in [0.2, 0.25, 0.3]:
                elif t in [10, 11, 13, 14, 15]:
                    popul_objec = objective_DCMOP8_c1c2c3(iter_population, t, M, V, popu_size)
                if iter_fea_num > 0:
                    # 可行解非支配排序
                    fea_pop = fast_non_dominated_sort(iter_population[:iter_fea_num, :].tolist(),popul_objec[:iter_fea_num])  # array # 变量+目标值+rank+拥挤距离
                    max_rank = fea_pop[-1, -2]
                    # 使用 np.hstack() 函数横向连接不可行种群和其目标值
                    infea_pop = np.hstack((iter_population[iter_fea_num:, :], np.array(popul_objec[iter_fea_num:])))
                    # 不可行解的rank=max_rank+1
                    # 在infea_pop的最后一列添加一列max_rank+1
                    infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                    # 在infea_pop的最后一列添加一列0当拥挤距离
                    infea_pop = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
                    popu_sort = np.vstack((fea_pop, infea_pop))
                else:
                    max_rank = 0
                    # 使用 np.hstack() 函数横向连接不可行种群和其目标值
                    infea_pop = np.hstack((iter_population[iter_fea_num:, :], np.array(popul_objec[iter_fea_num:])))
                    # 不可行解的rank=max_rank+1
                    # 在infea_pop的最后一列添加一列max_rank+1
                    infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                    # 在infea_pop的最后一列添加一列0当拥挤距离
                    popu_sort = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
            feasible_tribe, infeasible_tribe = tribe_classfication(popu_sort, V, M)
            # 更新参数
            previous_t = t
            previous_pop = popu_sort.copy()

            if iter == gen - 1:  # 最后一代，输出迭代的方案
                # 想要搜索rank=1的非支配集
                min_rank = 1
                non_solus = popu_sort[popu_sort[:, -2] == min_rank]
                # 想要搜索约束为0的可行非支配集
                fea_non_solus = non_solus[non_solus[:, -3] == 0]  # array

                if len(fea_non_solus) > 0:  # 证明存在可行非支配解， 搜不到解就结束代码，证明算法在后面无法搜到
                    # 计算t时刻下的折衷解
                    satisfied_degree = []
                    two_obj = fea_non_solus[:, V:V + M - 1]  # 两列目标值，f1和f2
                    min_cost = np.min(two_obj[:, 0])
                    max_cost = np.max(two_obj[:, 0])
                    min_co = np.min(two_obj[:, 1])
                    max_co = np.max(two_obj[:, 1])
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
                        degree = degree_1 + degree_2
                        degree_copy = copy.deepcopy(degree)
                        satisfied_degree.append(degree_copy)  # list
                    satisfied_degree = np.array(satisfied_degree)
                    satisfied_degree = satisfied_degree / np.sum(satisfied_degree)
                    max_index = np.argmax(satisfied_degree)
                    compromise_solution = fea_non_solus[max_index, :V]  # 折衷解
                    compromise_solution_obj = two_obj[max_index, :]  # 折衷解目标值
                    x_best = compromise_solution  # 进化结束

                    # 只有存在可行非支配解才保存，使用 np.save 保存 NumPy 数组到文件
                    front_pop_path = os.path.join(checkpoint_dir2, f't={t}.npy')  # 保存非支配解
                    np.save(front_pop_path, fea_non_solus)
                    compromise_indi_path = os.path.join(checkpoint_dir3, f't={t}.npy')  # 保存非支配解
                    np.save(compromise_indi_path, fea_non_solus[max_index, :])

                    # 绘图，保存数据
                    # 创建新的图形或子图
                    #      plt.figure()
                    # 绘制散点图
                    plt.scatter(two_obj[:, 0].tolist(), two_obj[:, 1].tolist(), marker='o', color='blue',label='optimal solutions')
                    plt.scatter(compromise_solution_obj[0], compromise_solution_obj[1], marker='o', color='red',label='compromise_solution')

                    # 添加标签和标题
                    plt.xlabel('F1')
                    plt.ylabel('F2')
                    plt.title('DCMOP8')

                    # 添加图例
                    plt.legend()
                    # 指定保存的路径和文件名
                    save_path = 'outputs/mEDCMOA/PF_picture'  # 修改为你希望保存的路径
                    os.makedirs(save_path, exist_ok=True)
                    filename = os.path.join(save_path, f't={t}.png')

                    # 将每张图片保存为指定的路径和文件名
                    plt.savefig(filename)
                    plt.clf()  # 清除当前的图形
                    # 显示所有图形
                    # plt.show()
            print('迭代次数：{}，Rank=1的个体数：{}'.format(iter+1, np.count_nonzero(popu_sort[:, -2] == 1)))




