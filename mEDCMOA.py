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
from utils.sampling import consdata_deal, Generate_Data  # 鍒嗘牱鏈?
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
    """閮ㄨ惤鍒嗙被鎿嶄綔"""
    feasible_tribe = []
    infeasible_tribe = []  # 杩欎釜鍒楄〃鐨勫厓绱犲簲璇ユ槸(ind, tribe_flag)鏍煎紡
    for ind in population:
        if ind[-3] == 0:
            feasible_tribe.append(ind)
        else:
            obj_values = ind[V:V+M]
            avg_obj = np.mean(obj_values)
            # 璁＄畻鏁翠釜绉嶇兢涓嶅彲琛屼釜浣撶殑鐩爣鍊间腑浣嶆暟
            all_infeasible_objs = [np.mean(x[V:V+M]) for x in population if x[-3] != 0]
            if len(all_infeasible_objs) > 0:
                median_val = np.percentile(all_infeasible_objs, 50)
                tribe_flag = 0 if avg_obj < median_val else 1
                infeasible_tribe.append((ind, tribe_flag))
    return feasible_tribe, infeasible_tribe
def dynamic_response(previous_pop, t, previous_t, V, M):
    """鍔ㄦ€佸搷搴旂瓥鐣?""
    delta_t = t - previous_t
    response_pop = []
    for ind in previous_pop:
        new_ind = ind.copy()
        # 瀵硅窛绂诲彉閲忚繘琛岃皟鏁达紙绀轰緥璋冩暣鍓?0%鍙橀噺锛?
        adjustment = 0.1 * np.random.randn(V//2)
        new_ind[:V//2] += adjustment * delta_t

        # 杈圭晫澶勭悊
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
    gen = 20  # 杩涘寲杩唬娆℃暟
    pCrossover = 0.8  # 浜ゅ弶鐜?
    nCrossover = 2 * round(pCrossover * popu_size / 2)  # 瀛愪唬涓暟
    pMutation = 0.05  # 鍙樺紓鐜?
    nMutation = round(pMutation * popu_size)  # 鍙樺紓鏁伴噺
    mu = 0.02  # 绐佸彉姒傜巼
    previous_t = 0
    previous_pop = None

    """###guoyinan鍐崇瓥鍙橀噺鑼冨洿###"""
    # DCP3鍐崇瓥鍙橀噺鍙栧€糩0,1]^n
    # min_val = np.zeros(V)  # 鍐崇瓥鍙橀噺鏈€灏忓€?
    # max_val = np.ones(V)  # 鍐崇瓥鍙橀噺鏈€澶у€?
    # DCP2,DCP6,DCP8鍐崇瓥鍙橀噺鍙栧€?
    # min_val = [0] + [-1] * (V - 1)  # 绗竴涓彉閲忕殑鏈€灏忓€间负0锛屽叾浠栧彉閲忕殑鏈€灏忓€间负-1
    # max_val = [1] + [1] * (V - 1)  # 绗竴涓彉閲忕殑鏈€澶у€间负1锛屽叾浠栧彉閲忕殑鏈€澶у€间负1
    """###chenqingda鍐崇瓥鍙橀噺鑼冨洿###"""
    min_val = [0] + [0] * (V - 1)  # 绗竴涓彉閲忕殑鏈€灏忓€间负0锛屽叾浠栧彉閲忕殑鏈€灏忓€间负0
    max_val = [1] + [2] * (V - 1)  # 绗竴涓彉閲忕殑鏈€澶у€间负1锛屽叾浠栧彉閲忕殑鏈€澶у€间负2
    # 妯℃嫙璁粌骞朵繚瀛樻潈閲?
    checkpoint_dir1 = 'outputs/mEDCMOA/initialization_pop'  # 淇濆瓨鍒濆绉嶇兢
    checkpoint_dir2 = 'outputs/mEDCMOA/front_solu'  # 淇濆瓨闈炴敮閰嶈В闆?
    checkpoint_dir3 = 'outputs/mEDCMOA/compromise_solu'  # 淇濆瓨鎶樿》瑙?
    for _path in (checkpoint_dir1, checkpoint_dir2, checkpoint_dir3):
        os.makedirs(_path, exist_ok=True)
    #for t in [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]:  # 璋冨害鍛ㄦ湡
    #for t in [0.2, 0.25, 0.3]:
    for t in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]:  # chenqingda璋冨害鍛ㄦ湡
        # if previous_pop is not None and previous_t is not None:
        #     # 璁＄畻鏃堕棿鍙樺寲閲?
        #     delta_t = t - previous_t
        #     # 搴旂敤鍔ㄦ€佸搷搴旂瓥鐣ョ敓鎴愬垵濮嬬缇?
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
        """###绾︽潫娴佸姩璁剧疆###"""
        for epoch in range(1):
            #if t in [0, 0.05, 0.45]:
            if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            #if t in [0, 0.05, 0.2, 0.45]:
                # 鍔犺浇绾︽潫1 c1
                array_data_c1 = DCMOP8_pop_c1
                test_data = array_data_c1
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            elif t in [3, 4, 5, 12]:
            #elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                # 鍔犺浇绾︽潫1 c1
                array_data_c1 = np.array(DCMOP8_pop_c1)
                # 鍔犺浇绾︽潫2 c2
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
                # 鍔犺浇绾︽潫1 c1
                array_data_c1 = np.array(DCMOP8_pop_c1)
                # 鍔犺浇绾︽潫2 c2
                array_data_c2 = np.array(DCMOP8_pop_c2)
                # 鍔犺浇绾︽潫3 c3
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
        """###璁＄畻鏍锋湰绾︽潫杩濆弽锛岀敓鎴愬垵濮嬬缇?##"""
        #if t in [0, 0.05, 0.45]:
        if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
        #if t in [0, 0.05, 0.2, 0.45]:
            sample_cons = constraint_DCMOP8_c1(test_data, V, min_val, max_val, sample_number, t)  # array   鍙橀噺+cons
        #elif t in [0.1, 0.15, 0.35, 0.4]:
        #elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
        elif t in [3, 4, 5, 12]:
            # 鏍规嵁绾︽潫鍊兼帓搴忔暣浣撴帓搴?鏍规嵁鏈€鍚庝竴鍒楃殑鍊艰繘琛屽崌搴忔帓鍒?
            sample_cons = constraint_DCMOP8_c1c2(test_data, V, min_val, max_val, sample_number, t)  # array   鍙橀噺+cons
        #elif t in [0.2, 0.25, 0.3]:
        elif t in [10, 11, 13, 14, 15]:
            sample_cons = constraint_DCMOP8_c1c2c3(test_data, V, min_val, max_val, sample_number, t)  # array   鍙橀噺+cons
        sorted_sample_cons = sample_cons[sample_cons[:, -1].argsort()]  # array
        # 浣跨敤 np.count_nonzero 璁＄畻鍙瑙ｇ殑鏁伴噺
        ini_fea_num = np.count_nonzero(sorted_sample_cons[:, -1] == 0)
        if ini_fea_num >= popu_size:  # 鍙瑙ｆ暟閲忓お澶?
            ini_fea_pop = sorted_sample_cons[:ini_fea_num, :V]  # 鍙瑙ｆ彁鍙栧嚭鏉?
            """###璁＄畻鐩爣鍑芥暟鍊?##"""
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
            # 闈炴敮閰嶆帓搴?
            popu_sort = fast_non_dominated_sort(ini_fea_pop.tolist(), popul_objec)  # array # 鍙橀噺+鐩爣鍊?rank+鎷ユ尋璺濈锛屾帓濂藉簭鐨?
            popu_sort = popu_sort[:popu_size, :]  # array# 鍙橀噺+鐩爣鍊?cons+rank+鎷ユ尋璺濈锛屾帓濂藉簭鐨?
        else:  # 鍙瑙ｆ暟閲忎笉瓒?
            ini_population = sorted_sample_cons[:popu_size, :V]
            """###璁＄畻鐩爣鍑芥暟鍊?##"""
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
                # 鍙瑙ｉ潪鏀厤鎺掑簭
                fea_pop = fast_non_dominated_sort(ini_population[:ini_fea_num, :].tolist(),popul_objec[:ini_fea_num])  # array # 鍙橀噺+鐩爣鍊?rank+鎷ユ尋璺濈
                max_rank = fea_pop[-1, -2]
                # 浣跨敤 np.hstack() 鍑芥暟妯悜杩炴帴涓嶅彲琛岀缇ゅ拰鍏剁洰鏍囧€?
                infea_pop = np.hstack((ini_population[ini_fea_num:, :], np.array(popul_objec[ini_fea_num:])))
                # 涓嶅彲琛岃В鐨剅ank=max_rank+1
                # 鍦╥nfea_pop鐨勬渶鍚庝竴鍒楁坊鍔犱竴鍒梞ax_rank+1
                infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                # 鍦╥nfea_pop鐨勬渶鍚庝竴鍒楁坊鍔犱竴鍒?褰撴嫢鎸よ窛绂?
                infea_pop = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
                popu_sort = np.vstack((fea_pop, infea_pop))
            else:
                max_rank = 0
                # 浣跨敤 np.hstack() 鍑芥暟妯悜杩炴帴涓嶅彲琛岀缇ゅ拰鍏剁洰鏍囧€?
                infea_pop = np.hstack((ini_population[ini_fea_num:, :], np.array(popul_objec[ini_fea_num:])))
                # 涓嶅彲琛岃В鐨剅ank=max_rank+1
                # 鍦╥nfea_pop鐨勬渶鍚庝竴鍒楁坊鍔犱竴鍒梞ax_rank+1
                infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                # 鍦╥nfea_pop鐨勬渶鍚庝竴鍒楁坊鍔犱竴鍒?褰撴嫢鎸よ窛绂?
                popu_sort = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
        # 鐢熸垚瀹屾暣鐨勬枃浠惰矾寰?
        ini_pop_path = os.path.join(checkpoint_dir1, f't={t}.npy')
        np.save(ini_pop_path, popu_sort)

        # 閮ㄨ惤鍒嗙被
        feasible_tribe, infeasible_tribe = tribe_classfication(popu_sort, V, M)

        for iter in range(gen):  # 杩唬杩涘寲
            # 閮ㄨ惤杩涘寲
            offspring = []
            # 瀵瑰彲琛岄儴钀藉拰涓嶅彲琛岄儴钀藉垎鍒鐞?
            infeasible_tribe_group0 = [ind for ind, flag in infeasible_tribe if flag == 0]
            infeasible_tribe_group1 = [ind for ind, flag in infeasible_tribe if flag == 1]
            for tribe in [feasible_tribe, infeasible_tribe_group0, infeasible_tribe_group1]:
                tribe_size = len(tribe)
                if tribe_size < 2:
                    continue
                # 閮ㄨ惤鍐呬氦鍙?
                for k in range(int(tribe_size * pCrossover)):
                    p1, p2 = random.sample(list(tribe), 2)
                    off1, off2 = Crossover(p1[:V], p2[:V], V, min_val, max_val)
                    offspring.extend([off1, off2])
                # 閮ㄨ惤鍐呭彉寮?
                for k in range(int(tribe_size * pMutation)):
                    p = random.choice(tribe)[:V]
                    offspring.append(Mutate(p, V, min_val, max_val))
            # 閮ㄨ惤閫夋嫨绛栫暐
            if len(infeasible_tribe) == 0:
                parent_off = np.vstack([
                    np.array(feasible_tribe)[:, :V],  # 鍙閮ㄨ惤锛堜粎鍙栧喅绛栧彉閲忛儴鍒嗭級
                    np.array(offspring)  # 瀛愪唬涓綋
                ])
            else:
                parent_off = np.vstack([
                    np.array(feasible_tribe)[:, :V],  # 鍙閮ㄨ惤锛堜粎鍙栧喅绛栧彉閲忛儴鍒嗭級
                    #np.array([ind[:V] for ind, tribe_flag in infeasible_tribe if tribe_flag == 0]),  # 闈炴敮閰嶄笉鍙閮ㄨ惤
                    np.array(offspring)  # 瀛愪唬涓綋
                ])

            # for k in range(int(nCrossover / 2)):  # 鐢熸垚鐖朵唬
            #     p1 = tournamentsel(combined_pop, V)  # 鍒楄〃
            #     p2 = tournamentsel(combined_pop, V)
            #     while p1 == p2:
            #         p2 = tournamentsel(combined_pop, V)
            #     # 浜ゅ弶
            #     off1, off2 = Crossover(p1, p2, V, min_val, max_val)  # list
            #     off1_copy = copy.deepcopy(off1)
            #     off2_copy = copy.deepcopy(off2)
            #     offspring.append(off1_copy)
            #     offspring.append(off2_copy)
            # for k in range(int(nMutation)):  # 鍙樺紓
            #     i = random.randint(1, popu_size)  # 1鍒皀Pop涔嬮棿鐢熸垚涓€涓殢鏈烘暣鏁?
            #     p = combined_pop[i - 1, :V]  # 鎶藉彇鍙樺紓涓綋锛屾敞鎰廝ython涓殑绱㈠紩浠?寮€濮?
            #     off = Mutate(p, V, min_val, max_val)
            #     off_copy = copy.deepcopy(off)
            #     offspring.append(off_copy)
            # ### 鐜閫夋嫨
            # # 浣跨敤 vstack 灏嗙埗浠ｅ拰瀛愪唬绾靛悜鎷兼帴
            # parent_off = np.vstack((popu_sort[:, :V], np.array(offspring)))
            """###璁＄畻鏍锋湰绾︽潫杩濆弽###"""
            #if t in [0, 0.05, 0.45]:
            if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            #if t in [0, 0.05, 0.2, 0.45]:
                parent_off_cons = constraint_DCMOP8_c1(parent_off, V, min_val, max_val, len(parent_off), t)  # array   鍙橀噺+cons
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            elif t in [3, 4, 5, 12]:
            #elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                # 鏍规嵁绾︽潫鍊兼帓搴忔暣浣撴帓搴?鏍规嵁鏈€鍚庝竴鍒楃殑鍊艰繘琛屽崌搴忔帓鍒?
                parent_off_cons = constraint_DCMOP8_c1c2(parent_off, V, min_val, max_val, len(parent_off), t)  # array   鍙橀噺+cons
            #elif t in [0.2, 0.25, 0.3]:
            elif t in [10, 11, 13, 14, 15]:
                parent_off_cons = constraint_DCMOP8_c1c2c3(parent_off, V, min_val, max_val, len(parent_off), t)  # array   鍙橀噺+cons
            # 鏍规嵁绾︽潫鍊兼帓搴忔暣浣撴帓搴?
            # 鏍规嵁鏈€鍚庝竴鍒楃殑鍊艰繘琛屽崌搴忔帓鍒?
            sorted_parent_off_cons = parent_off_cons[parent_off_cons[:, -1].argsort()]  # array
            # 浣跨敤 np.count_nonzero 璁＄畻鍙瑙ｇ殑鏁伴噺
            iter_fea_num = np.count_nonzero(sorted_parent_off_cons[:, -1] == 0)
            if iter_fea_num >= popu_size:  # 鍙瑙ｆ暟閲忓お澶?
                iter_fea_pop = sorted_parent_off_cons[:iter_fea_num, :V]  # 鍙瑙ｆ彁鍙栧嚭鏉?
                """###鐢熸垚鐩爣鍑芥暟鍊?##"""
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
                # 闈炴敮閰嶆帓搴?
                popu_sort = fast_non_dominated_sort(iter_fea_pop.tolist(), popul_objec)  # array # 鍙橀噺+鐩爣鍊?rank+鎷ユ尋璺濈锛屾帓濂藉簭鐨?
                popu_sort = popu_sort[:popu_size, :]  # array# 鍙橀噺+鐩爣鍊?cons+rank+鎷ユ尋璺濈锛屾帓濂藉簭鐨?200涓?
            else:
                iter_population = sorted_parent_off_cons[:popu_size, :V]
                # 璁＄畻鍒濆绉嶇兢鐩爣鍑芥暟鍊?鍙+涓嶅彲琛?
                """###鐢熸垚鐩爣鍑芥暟鍊?##"""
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
                    # 鍙瑙ｉ潪鏀厤鎺掑簭
                    fea_pop = fast_non_dominated_sort(iter_population[:iter_fea_num, :].tolist(),popul_objec[:iter_fea_num])  # array # 鍙橀噺+鐩爣鍊?rank+鎷ユ尋璺濈
                    max_rank = fea_pop[-1, -2]
                    # 浣跨敤 np.hstack() 鍑芥暟妯悜杩炴帴涓嶅彲琛岀缇ゅ拰鍏剁洰鏍囧€?
                    infea_pop = np.hstack((iter_population[iter_fea_num:, :], np.array(popul_objec[iter_fea_num:])))
                    # 涓嶅彲琛岃В鐨剅ank=max_rank+1
                    # 鍦╥nfea_pop鐨勬渶鍚庝竴鍒楁坊鍔犱竴鍒梞ax_rank+1
                    infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                    # 鍦╥nfea_pop鐨勬渶鍚庝竴鍒楁坊鍔犱竴鍒?褰撴嫢鎸よ窛绂?
                    infea_pop = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
                    popu_sort = np.vstack((fea_pop, infea_pop))
                else:
                    max_rank = 0
                    # 浣跨敤 np.hstack() 鍑芥暟妯悜杩炴帴涓嶅彲琛岀缇ゅ拰鍏剁洰鏍囧€?
                    infea_pop = np.hstack((iter_population[iter_fea_num:, :], np.array(popul_objec[iter_fea_num:])))
                    # 涓嶅彲琛岃В鐨剅ank=max_rank+1
                    # 鍦╥nfea_pop鐨勬渶鍚庝竴鍒楁坊鍔犱竴鍒梞ax_rank+1
                    infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                    # 鍦╥nfea_pop鐨勬渶鍚庝竴鍒楁坊鍔犱竴鍒?褰撴嫢鎸よ窛绂?
                    popu_sort = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
            feasible_tribe, infeasible_tribe = tribe_classfication(popu_sort, V, M)
            # 鏇存柊鍙傛暟
            previous_t = t
            previous_pop = popu_sort.copy()

            if iter == gen - 1:  # 鏈€鍚庝竴浠ｏ紝杈撳嚭杩唬鐨勬柟妗?
                # 鎯宠鎼滅储rank=1鐨勯潪鏀厤闆?
                min_rank = 1
                non_solus = popu_sort[popu_sort[:, -2] == min_rank]
                # 鎯宠鎼滅储绾︽潫涓?鐨勫彲琛岄潪鏀厤闆?
                fea_non_solus = non_solus[non_solus[:, -3] == 0]  # array

                if len(fea_non_solus) > 0:  # 璇佹槑瀛樺湪鍙闈炴敮閰嶈В锛?鎼滀笉鍒拌В灏辩粨鏉熶唬鐮侊紝璇佹槑绠楁硶鍦ㄥ悗闈㈡棤娉曟悳鍒?
                    # 璁＄畻t鏃跺埢涓嬬殑鎶樿》瑙?
                    satisfied_degree = []
                    two_obj = fea_non_solus[:, V:V + M - 1]  # 涓ゅ垪鐩爣鍊硷紝f1鍜宖2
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
                    compromise_solution = fea_non_solus[max_index, :V]  # 鎶樿》瑙?
                    compromise_solution_obj = two_obj[max_index, :]  # 鎶樿》瑙ｇ洰鏍囧€?
                    x_best = compromise_solution  # 杩涘寲缁撴潫

                    # 鍙湁瀛樺湪鍙闈炴敮閰嶈В鎵嶄繚瀛橈紝浣跨敤 np.save 淇濆瓨 NumPy 鏁扮粍鍒版枃浠?
                    front_pop_path = os.path.join(checkpoint_dir2, f't={t}.npy')  # 淇濆瓨闈炴敮閰嶈В
                    np.save(front_pop_path, fea_non_solus)
                    compromise_indi_path = os.path.join(checkpoint_dir3, f't={t}.npy')  # 淇濆瓨闈炴敮閰嶈В
                    np.save(compromise_indi_path, fea_non_solus[max_index, :])

                    # 缁樺浘锛屼繚瀛樻暟鎹?
                    # 鍒涘缓鏂扮殑鍥惧舰鎴栧瓙鍥?
                    #      plt.figure()
                    # 缁樺埗鏁ｇ偣鍥?
                    plt.scatter(two_obj[:, 0].tolist(), two_obj[:, 1].tolist(), marker='o', color='blue',label='optimal solutions')
                    plt.scatter(compromise_solution_obj[0], compromise_solution_obj[1], marker='o', color='red',label='compromise_solution')

                    # 娣诲姞鏍囩鍜屾爣棰?
                    plt.xlabel('F1')
                    plt.ylabel('F2')
                    plt.title('DCMOP8')

                    # 娣诲姞鍥句緥
                    plt.legend()
                    # 鎸囧畾淇濆瓨鐨勮矾寰勫拰鏂囦欢鍚?
                    save_path = 'outputs/mEDCMOA/PF_picture'
                    os.makedirs(save_path, exist_ok=True)  # 淇敼涓轰綘甯屾湜淇濆瓨鐨勮矾寰?
                    filename = os.path.join(save_path, f't={t}.png')

                    # 灏嗘瘡寮犲浘鐗囦繚瀛樹负鎸囧畾鐨勮矾寰勫拰鏂囦欢鍚?
                    plt.savefig(filename)
                    plt.clf()  # 娓呴櫎褰撳墠鐨勫浘褰?
                    # 鏄剧ず鎵€鏈夊浘褰?
                    # plt.show()
            print('杩唬娆℃暟锛歿}锛孯ank=1鐨勪釜浣撴暟锛歿}'.format(iter+1, np.count_nonzero(popu_sort[:, -2] == 1)))




