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

if __name__ == '__main__':
    # ============ 鍙傛暟璁剧疆 ============
    InputLength = 10
    M = 3  # 鎬荤洰鏍囨暟锛堟敞锛氬悗缁姌琛疯В閫夋嫨涓彧缁樺埗鍓?M-1 涓洰鏍囷級
    V = 10
    popu_size = 200  # 绉嶇兢瑙勬ā锛堝悓鏃朵篃鏄瓙闂鏁伴噺锛?
    sample_number = 200
    gen = 1  # 杩涘寲浠ｆ暟
    pCrossover = 0.8  # 浜ゅ弶鐜?
    nCrossover = 2 * round(pCrossover * popu_size / 2)  # 瀛愪唬涓暟锛堝師浠ｇ爜涓敤浜庣敓鎴愮缇ゆ椂鐨勬暟閲忥紝DMOEA/D涓娇鐢ㄩ偦鍩熸洿鏂帮紝涓嶉噰鐢ㄦ暣浣撳苟闆嗘洿鏂帮級
    pMutation = 0.05  # 鍙樺紓鐜?
    nMutation = round(pMutation * popu_size)  # 鍙樺紓涓暟
    mu = 0.02  # 绐佸彉姒傜巼

    # ============ 鍐崇瓥鍙橀噺鑼冨洿 ============
    """###guoyinan鍐崇瓥鍙橀噺鑼冨洿###"""
    # DCP3鍐崇瓥鍙橀噺鍙栧€糩0,1]^n
    # min_val = np.zeros(V)  # 鍐崇瓥鍙橀噺鏈€灏忓€?
    # max_val = np.ones(V)  # 鍐崇瓥鍙橀噺鏈€澶у€?
    # DCP2,DCP6,DCP8鍐崇瓥鍙橀噺鍙栧€?
    min_val = [0] + [-1] * (V - 1)  # 绗竴涓彉閲忕殑鏈€灏忓€间负0锛屽叾浠栧彉閲忕殑鏈€灏忓€间负-1
    max_val = [1] + [1] * (V - 1)  # 绗竴涓彉閲忕殑鏈€澶у€间负1锛屽叾浠栧彉閲忕殑鏈€澶у€间负1
    """###chenqingda鍐崇瓥鍙橀噺鑼冨洿###"""
    # min_val = [0] + [0] * (V - 1)  # 绗竴涓彉閲忕殑鏈€灏忓€间负0锛屽叾浠栧彉閲忕殑鏈€灏忓€间负0
    # max_val = [1] + [2] * (V - 1)  # 绗竴涓彉閲忕殑鏈€澶у€间负1锛屽叾浠栧彉閲忕殑鏈€澶у€间负2

    # ============ 鏂囦欢淇濆瓨璺緞 ============
    checkpoint_dir1 = 'outputs/DMOEA/initialization_pop'
    checkpoint_dir2 = 'outputs/DMOEA/front_solu'
    checkpoint_dir3 = 'outputs/DMOEA/compromise_solu'
    save_path = 'outputs/DMOEA/PF_picture'
    for _path in (checkpoint_dir1, checkpoint_dir2, checkpoint_dir3, save_path):
        os.makedirs(_path, exist_ok=True)

    # ============ 澶栧眰寰幆锛氳皟搴﹀懆鏈?============
    for t in [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]:  # 璋冨害鍛ㄦ湡
    #for t in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]:
        # 鐢熸垚鏁版嵁
        #DCP2_pop_c1, DCP2_pop_c2 = generateDATA_DCP2(sample_number, V, min_val, max_val, t)
        #DCP3_pop_c1, DCP3_pop_c2, DCP3_pop_c3 = generateDATA_DCP3(sample_number, V, min_val, max_val, t)
        #DCP6_pop_c1, DCP6_pop_c2, DCP6_pop_c3 = generateDATA_DCP6(popu_size, V, min_val, max_val, t)
        DCP8_pop_c1, DCP8_pop_c2 = generateDATA_DCP8(sample_number, V, min_val, max_val, t)
        #DCMOP1_pop_c1, DCMOP1_pop_c2, DCMOP1_pop_c3 = generateDATA_DCMOP1(sample_number, V, min_val, max_val, t)
        #DCMOP2_pop_c1, DCMOP2_pop_c2, DCMOP2_pop_c3 = generateDATA_DCMOP2(sample_number, V, min_val, max_val, t)
        #DCMOP7_pop_c1, DCMOP7_pop_c2, DCMOP7_pop_c3 = generateDATA_DCMOP7(sample_number, V, min_val, max_val, t)
        #DCMOP8_pop_c1, DCMOP8_pop_c2, DCMOP8_pop_c3 = generateDATA_DCMOP8(sample_number, V, min_val, max_val, t)

        # ====== 绾︽潫娴佸姩璁剧疆 ======
        for epoch in range(1):
            #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            #if t in [0, 0.05, 0.45]:
            if t in [0, 0.05, 0.2, 0.45]:
                # 鍔犺浇绾︽潫1 c1
                test_data = DCP8_pop_c1
            #elif t in [3, 4, 5, 12]:
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                # 鍔犺浇绾︽潫1 c1鍜岀害鏉? c2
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
                # 鍔犺浇绾︽潫1銆佺害鏉?銆佺害鏉?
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

        # ====== 鏍锋湰绾︽潫璁＄畻锛岀敓鎴愬垵濮嬬缇?======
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
        # 鎸夌害鏉熻繚鍙嶅€煎崌搴忔帓鍒?
        sorted_sample_cons = sample_cons[sample_cons[:, -1].argsort()]

        # 閫夋嫨鍓峱opu_size涓釜浣撲綔涓哄垵濮嬬缇わ紙鍐崇瓥鍙橀噺閮ㄥ垎锛?
        ini_fea_num = np.count_nonzero(sorted_sample_cons[:, -1] == 0)
        if ini_fea_num >= popu_size:
            pop_dec = sorted_sample_cons[:popu_size, :V]
        else:
            pop_dec = sorted_sample_cons[:popu_size, :V]

        # ====== 鏍规嵁涓嶅悓璋冨害鍛ㄦ湡閫夋嫨鐩爣鍑芥暟 ======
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
        # 鍚屾椂淇濆瓨姣忎釜涓綋鐨勭害鏉熻繚鍙嶏紙鍋囪绾︽潫鍊煎湪sorted_sample_cons涓渶鍚庝竴鍒楋級
        pop_cons = sorted_sample_cons[:popu_size, -1]

        # ====== 淇濆瓨鍒濆绉嶇兢 ======
        ini_pop_path = os.path.join(checkpoint_dir1, f't={t}.npy')
        np.save(ini_pop_path, np.hstack((pop_dec, pop_obj, pop_cons.reshape(-1, 1))))

        # ====== DMOEA/D閮ㄥ垎 ======
        # 1. 鐢熸垚鏉冮噸鍚戦噺骞舵瀯寤洪偦鍩熺粨鏋?
        # 姝ゅ鐩爣缁存暟鎸塷bj_func璁＄畻缁撴灉鐨勫垪鏁扮‘瀹?
        pop_obj = np.array(pop_obj)
        num_obj = pop_obj.shape[1]
        # 闅忔満鐢熸垚鏉冮噸鍚戦噺骞跺綊涓€鍖栵紙涔熷彲閲囩敤绯荤粺鍖栫敓鎴愭柟寮忥級
        weights = np.random.rand(popu_size, num_obj)
        weights = weights / np.sum(weights, axis=1, keepdims=True)
        # 璁惧畾閭诲煙瑙勬āT锛堝父鍙?0锛?
        T_neighbor = 20
        neighbors = np.zeros((popu_size, T_neighbor), dtype=int)
        for i in range(popu_size):
            distances = np.linalg.norm(weights - weights[i], axis=1)
            neighbors[i] = np.argsort(distances)[:T_neighbor]

        # 2. 鍒濆鍖栫悊鎯崇偣z锛堜紭鍏堥噰鐢ㄥ彲琛岃В鏇存柊锛?
        feasible_idx = np.where(pop_cons == 0)[0]
        if len(feasible_idx) > 0:
            z = np.min(pop_obj[feasible_idx, :], axis=0)
        else:
            z = np.min(pop_obj, axis=0)

        # 3. 杩涘寲杩唬锛圖MOEA/D鐨勯偦鍩熸洿鏂版柟寮忥級
        delta = 0.9  # 閭诲煙閫夋嫨姒傜巼
        for iteration in range(gen):
            # 瀵规瘡涓瓙闂锛堝嵆绉嶇兢涓瘡涓釜浣擄級杩涜鏇存柊
            for i in range(popu_size):
                # 閫夋嫨閰嶅鐖朵唬锛氫互姒傜巼delta浠庨偦鍩熶腑閫夛紝鍚﹀垯浠庢暣涓缇や腑閫?
                if random.random() < delta:
                    mating_pool = neighbors[i]
                else:
                    mating_pool = np.arange(popu_size)
                # 闅忔満閫夋嫨涓や釜鐖朵唬锛堜笉閲嶅锛?
                if len(mating_pool) >= 2:
                    idx1, idx2 = random.sample(list(mating_pool), 2)
                else:
                    idx1, idx2 = random.sample(range(popu_size), 2)
                idx1 = np.random.randint(0, len(pop_dec))  # 鍙栧€艰寖鍥村湪0鍒發en(pop_dec)-1
                idx2 = np.random.randint(0, len(pop_dec))  # 鍙栧€艰寖鍥村湪0鍒發en(pop_dec)-1
                parent1 = pop_dec[idx1]
                parent2 = pop_dec[idx2]
                # 浜ゅ弶鐢熸垚涓や釜瀛愪唬
                child1, child2 = Crossover(parent1, parent2, V, min_val, max_val)
                # 瀵逛袱涓瓙浠ｈ繘琛屽彉寮?
                child1 = Mutate(np.array(child1), V, min_val, max_val)
                child2 = Mutate(np.array(child2), V, min_val, max_val)
                # 鍒嗗埆瀵逛袱涓瓙浠ｈ繘琛屽鐞?
                for child in [child1, child2]:
                    # 璁＄畻瀛愪唬绾︽潫杩濆弽鍙婄洰鏍囧€硷紙娉ㄦ剰鐩爣鍑芥暟涓庣害鏉熷嚱鏁扮殑閫夋嫨涓巘鐩稿叧锛?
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
                    child_obj = obj_func(child_arr, t, M, V, 1)[0]  # 鍙栫涓€琛岀粨鏋?
                    child_violation = child_cons[0, -1]
                    # 鏇存柊鐞嗘兂鐐癸紙浠呭鍙瑙ｆ洿鏂帮級
                    if child_violation == 0:
                        z = np.minimum(z, child_obj)
                    # 瀵瑰綋鍓嶅瓙闂i鐨勯偦鍩熷唴鐨勬瘡涓瓙闂杩涜鏇存柊
                    #for j in neighbors[i]:
                    for j in range(min(len(pop_cons), len(pop_dec))):
                        # 璁＄畻褰撳墠涓綋j鐨勬爣閲忓寲鍑芥暟鍊?
                        if pop_cons[j] > 0:
                            f_scalar_current = 1e6
                        else:
                            f_scalar_current = np.max(weights[j] * np.abs(pop_obj[j] - z))
                        # 璁＄畻瀛愪唬鐨勬爣閲忓寲鍑芥暟鍊?
                        if child_violation > 0:
                            f_scalar_child = 1e6
                        else:
                            f_scalar_child = np.max(weights[j] * np.abs(child_obj - z))
                        # 鑻ュ瓙浠ｅ湪鏍囬噺鍖栨剰涔変笅鏇翠紭锛屽垯鏇挎崲涓綋j
                        if f_scalar_child < f_scalar_current:
                            pop_dec[j] = child_arr.flatten()
                            pop_obj[j] = child_obj
                            pop_cons[j] = child_violation
            print("杩唬娆℃暟锛歿} 瀹屾垚".format(iteration + 1))

        # ====== 鏈€缁堟彁鍙栭潪鏀厤瑙ｅ強浼樿壇瑙ｉ€夋嫨 ======
        feasible_idx = np.where(pop_cons == 0)[0]
        if len(feasible_idx) > 0:
            # 鏋勯€犲寘鍚喅绛栧彉閲忋€佺洰鏍囧€煎拰绾︽潫杩濆弽鐨勭煩闃?
            final_pop = np.hstack(
                (pop_dec[feasible_idx], pop_obj[feasible_idx], pop_cons[feasible_idx].reshape(-1, 1)))
            # 闈炴敮閰嶆帓搴忥紙fast_non_dominated_sort瑕佹眰浼犲叆鍒楄〃锛屽洜姝ら兘杞崲涓哄垪琛級
            sorted_result = fast_non_dominated_sort(pop_dec[feasible_idx].tolist(), pop_obj[feasible_idx].tolist())
            non_solus = np.array(sorted_result)
            # 閫夋嫨Rank涓?鐨勯潪鏀厤瑙ｏ紙鍋囪鍊掓暟绗簩鍒楀瓨鏀緍ank锛?
            fea_non_solus = non_solus[non_solus[:, -2] == 1]
            if len(fea_non_solus) > 0:
                # 鑻ラ潪鏀厤瑙ｆ暟閲忓お澶氾紝鍒欎粠涓寫閫変唬琛ㄦ€ц緝濂界殑鑻ュ共瑙?
                desired_num = 35  # 鏈熸湜淇濈暀鐨勪紭绉€瑙ｆ暟閲忥紝鍙嚜琛岃皟鏁?
                if fea_non_solus.shape[0] > desired_num:
                    # 鎸夋嫢鎸よ窛绂伙紙鏈€鍚庝竴鍒楋級闄嶅簭鎺掑簭锛氭嫢鎸よ窛绂昏秺澶э紝璇存槑璇ヨВ鎵€鍦ㄥ尯鍩熻緝绋€鐤忥紝鏇村叿浠ｈ〃鎬?
                    sorted_rank1 = fea_non_solus[np.argsort(-fea_non_solus[:, -1])]
                    good_solutions = sorted_rank1[:desired_num, :]
                else:
                    good_solutions = fea_non_solus

                # 璁＄畻鎶樿》瑙ｉ€夋嫨锛堜互鍓峂-1涓洰鏍囦负渚濇嵁锛岃繖閲屼互F1鍜孎2涓轰緥锛?
                two_obj = good_solutions[:, V:V + M - 1]  # 鍓?M-1 涓洰鏍囧€?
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

                # 淇濆瓨闈炴敮閰嶈В涓庢姌琛疯В
                front_pop_path = os.path.join(checkpoint_dir2, f't={t}.npy')
                np.save(front_pop_path, fea_non_solus)
                compromise_indi_path = os.path.join(checkpoint_dir3, f't={t}.npy')
                np.save(compromise_indi_path, fea_non_solus[max_index, :])

                # 缁樺浘淇濆瓨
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
        print("t={}涓嬭繘鍖栧畬鎴愶紝鏈€缁堝彲琛岃В涓綋鏁帮細{}".format(t, len(two_obj)))
        #print("t={}涓嬭繘鍖栧畬鎴愶紝鏈€缁堝彲琛岃В涓綋鏁帮細{}".format(t, np.count_nonzero(pop_cons == 0)))
