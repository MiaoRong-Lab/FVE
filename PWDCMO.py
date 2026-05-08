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
from utils.sampling import consdata_deal, Generate_Data  # 闁告帒妫欓悧閬嶅嫉?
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

def predict_population(previous_pop, current_t, noise_scale=0.1):
    """Predict a population by perturbing previous decisions."""
    if len(previous_pop) == 0:
        return previous_pop
    noise = np.random.normal(0, noise_scale, previous_pop.shape)
    return np.clip(previous_pop + noise, min_val, max_val)

def dynamic_adaptive_noise(previous_pop, change_intensity):
    """Scale prediction noise from population diversity and change intensity."""
    # 閻犱緤绱曢悾鑽ょ矓瀹ュ洤鍙冨鑸电閻楅亶骞€?
    std_dev = np.std(previous_pop, axis=0)
    diversity = np.mean(std_dev)

    # 闁煎浜埀鍊哥花鏌ュ闯椤忓嫸绱ｉ柛蹇ｅ墮缁?
    base_noise = 0.1 * (1 + change_intensity)
    adaptive_noise = base_noise / (1 + np.exp(-diversity))

    return np.random.normal(0, adaptive_noise, previous_pop.shape)

# 闁革负鍔戦。鈺伱圭€ｆ瘣闁轰線閼垫垹鎷崘鏆?
def enhanced_predict(previous_pop, t_history, change_intensity):
    """Predict the next population with a simple trend plus adaptive noise."""
    # 閻庡湱鍋熼獮鍥╃棯閹稿簶鍋撹椤ｂ晛霉鐎ｄ線宕?
    if len(t_history) >= 2:
        delta = previous_pop[-1] - previous_pop[-2]
        predicted = previous_pop[-1] + delta
    else:
        predicted = previous_pop

    # 婵烇綀婵偤鎳涢鍫氬亾閸屾氨瀹夐柛锝庝簻閿?
    noise = dynamic_adaptive_noise(predicted, change_intensity)
    return np.clip(predicted + noise, min_val, max_val)

if __name__ == '__main__':
    # build model
    InputLength = 10
    M = 3
    V = 10
    popu_size = 200
    sample_number = 210
    gen = 20  # 閺夆晜绋戠€靛弶娼婚婵嗘暕婵炲棌鍓濋弳?
    pCrossover = 0.8  # 濞存嚎鍊曞鍫曟偝?
    nCrossover = 2 * round(pCrossover * popu_size / 2)  # 閻庢稒鍔掗崬绋夐鍛
    pMutation = 0.05  # 闁告瑦锚缁辨捇鎮?
    nMutation = round(pMutation * popu_size)  # 闁告瑦锚缁辨捇寮导鏉戞
    mu = 0.02  # 缂佹劒绀佽ぐ澶婇崒婊冭姵
    """###guoyinan闁告劕纾悺銉╁矗濮椻偓閸ｆ椽鎳犻崘銊︾函###"""
    # DCP3闁告劕纾悺銉╁矗濮椻偓閸ｆ椽宕ｉ弽褉鍋撶化?,1]^n
    # min_val = np.zeros(V)  # 闁告劕纾悺銉╁矗濮椻偓閸ｆ椽寮甸埀浜歌箛鎾亾?
    # max_val = np.ones(V)  # 闁告劕纾悺銉╁矗濮椻偓閸ｆ椽寮甸埀寰勮閳?
    # DCP2,DCP6,DCP8闁告劕纾悺銉╁矗濮椻偓閸ｆ椽宕ｉ弽褉鍋?
    min_val = [0] + [-1] * (V - 1)  # 缂佹鍏涚粩瀛樼▔椤忓嫬缍侀梺鎻掔箳濞堟垿寮甸埀浜歌箛鎾亾闂傜绀?闁挎稑鑻崣鐐閺嵮冪秮闂佹彃绻掑▓鎴﹀嫉閳т焊韫囨挴鍋撻梻纾嬬-1
    max_val = [1] + [1] * (V - 1)  # 缂佹鍏涚粩瀛樼▔椤忓嫬缍侀梺鎻掔箳濞堟垿寮甸埀寰勮閳ф？鐠?闁挎稑鑻崣鐐閺嵮冪秮闂佹彃绻掑▓鎴﹀嫉閳у緞瑜嶉埀妫跨拹?
    """###chenqingda闁告劕纾悺銉╁矗濮椻偓閸ｆ椽鎳犻崘銊︾函###"""
    # min_val = [0] + [0] * (V - 1)  # 缂佹鍏涚粩瀛樼▔椤忓嫬缍侀梺鎻掔箳濞堟垿寮甸埀浜歌箛鎾亾闂傜绀?闁挎稑鑻崣鐐閺嵮冪秮闂佹彃绻掑▓鎴﹀嫉閳т焊韫囨挴鍋撻梻纾嬬0
    # max_val = [1] + [2] * (V - 1)  # 缂佹鍏涚粩瀛樼▔椤忓嫬缍侀梺鎻掔箳濞堟垿寮甸埀寰勮閳ф？鐠?闁挎稑鑻崣鐐閺嵮冪秮闂佹彃绻掑▓鎴﹀嫉閳у緞瑜嶉埀妫跨拹?
    # 婵″墲鐎氭瑧鎷嬮鐘电煀妤犵偞婀圭换姘扁偓娑櫳戝鍫ユ煂?
    checkpoint_dir1 = 'outputs/PWDCMO/initialization_pop'  # 濞ｅ洦绻傞悺銊╁礆濠靛棭娼楃紒澶婄Ф閸?
    checkpoint_dir2 = 'outputs/PWDCMO/front_solu'  # 濞ｅ洦绻傞悺銊╂閻愬瓨鏆滈梺鏉跨Х琚欓梻?
    checkpoint_dir3 = 'outputs/PWDCMO/compromise_solu'  # 濞ｅ洦绻傞悺銊╁箮濡￥鈧鎲?
    for _path in (checkpoint_dir1, checkpoint_dir2, checkpoint_dir3):
        os.makedirs(_path, exist_ok=True)
    for t in [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]:  # 閻犲鍟€规娊宕ㄩ妸锔藉焸
    #for t in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]:  # chenqingda閻犲鍟€规娊宕ㄩ妸锔藉焸
        #DCP2_pop_c1, DCP2_pop_c2 = generateDATA_DCP2(sample_number, V, min_val, max_val, t)
        #DCP3_pop_c1, DCP3_pop_c2, DCP3_pop_c3 = generateDATA_DCP3(sample_number, V, min_val, max_val, t)
        #DCP6_pop_c1, DCP6_pop_c2, DCP6_pop_c3 = generateDATA_DCP6(popu_size, V, min_val, max_val, t)
        DCP8_pop_c1, DCP8_pop_c2 = generateDATA_DCP8(sample_number, V, min_val, max_val, t)
        #DCMOP1_pop_c1, DCMOP1_pop_c2, DCMOP1_pop_c3 = generateDATA_DCMOP1(sample_number, V, min_val, max_val, t)
        #DCMOP2_pop_c1, DCMOP2_pop_c2, DCMOP2_pop_c3 = generateDATA_DCMOP2(sample_number, V, min_val, max_val, t)
        #DCMOP7_pop_c1, DCMOP7_pop_c2, DCMOP7_pop_c3 = generateDATA_DCMOP7(sample_number, V, min_val, max_val, t)
        #DCMOP8_pop_c1, DCMOP8_pop_c2, DCMOP8_pop_c3 = generateDATA_DCMOP8(sample_number, V, min_val, max_val, t)
        """###缂佹拝闄勫霉娴ｇ袟閻犱礁澧介悿?##"""
        for epoch in range(1):
            #if t in [0, 0.05, 0.45]:
            #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            if t in [0, 0.05, 0.2, 0.45]:
                # 闁告梻濮惧ù鍥╃棯閿旇姤灏? c1
                array_data_c1 = DCP8_pop_c1
                test_data = array_data_c1
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            #elif t in [3, 4, 5, 12]:
            elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                # 闁告梻濮惧ù鍥╃棯閿旇姤灏? c1
                array_data_c1 = np.array(DCP8_pop_c1)
                # 闁告梻濮惧ù鍥╃棯閿旇姤灏? c2
                array_data_c2 = np.array(DCP8_pop_c2)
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
                # 闁告梻濮惧ù鍥╃棯閿旇姤灏? c1
                array_data_c1 = np.array(DCP6_pop_c1)
                # 闁告梻濮惧ù鍥╃棯閿旇姤灏? c2
                array_data_c2 = np.array(DCP6_pop_c2)
                # 闁告梻濮惧ù鍥╃棯閿旇姤灏? c3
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
        if t > 0:  # 闂傚牏鍋ら々濠氬川閵婏附鍩傚ù锝堟硶閺併倖锛愰崟銈寸紒娑欑墱閺?
            # 闁告梻濮惧ù鍥礈瀹ュ嫮闁哄啳娉涚花鎯冮崙鐩縭eto闁告挸绉甸柈?
            prev_front_path = os.path.join(checkpoint_dir2, f't={t - 1}.npy')
            if os.path.exists(prev_front_path):
                prev_front = np.load(prev_front_path)[:, :V]  # 濞寸姴鎳庤ぐ鍥矗濮椻偓閸ｆ椽鏌堥妸銉ョ€?
                predicted_pop = predict_population(prev_front, t)
                # 閻忓繐妫濋。鈺伱圭€ｆ綒缂傚洢鍊撶粭宀冦亹閹惧啿闂佹彃娲﹂悧閬嶅极閻楀牆绁﹂柛姘墕閼?
                test_data = np.vstack((test_data, predicted_pop))
                # 闂傚懎绻戝┃鈧梺鎻掓处閻楄鲸绌卞┑鍥х槷闁轰胶澧楀畵渚€鏌岃箛鎾绘尙閻?
                if len(test_data) > sample_number:
                    indices = np.random.choice(len(test_data), sample_number, replace=False)
                    test_data = test_data[indices]
        """###閻犱緤绱曢悾濠氬冀闁垮鎷辩紒鎾呴檮濞兼交濠靛棗鍐€闁挎稑鐬奸弫鎾诲箣閹扮仴濠甸～鎺旂礃?##"""
        #if t in [0, 0.05, 0.45]:
        #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
        if t in [0, 0.05, 0.2, 0.45]:
            sample_cons = constraint_DCP8_c1(test_data, V, min_val, max_val, sample_number, t)  # array   闁告瑦锕㈤崳?cons
        #elif t in [0.1, 0.15, 0.35, 0.4]:
        elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
        #elif t in [3, 4, 5, 12]:
            # 闁哄秷瀹撲胶鐥敂鑺ュ皢闁稿﹤鍚嬬敮鎾存償韫囨梹娈诲ù锝嗘尰鐢挻鎯?闁哄秷瀹撲線寮甸埀宕ユ惔婵堥柛鎺撳▓鎴﹀磹閼规壆绠婚悶娑樿嫰瀹曞本鎯旇箛鏂跨瑩闁?
            sample_cons = constraint_DCP8_c1c2(test_data, V, min_val, max_val, sample_number, t)  # array   闁告瑦锕㈤崳?cons
        #elif t in [0.2, 0.25, 0.3]:
        elif t in [10, 11, 13, 14, 15]:
            sample_cons = constraint_DCP6_c1c2c3(test_data, V, min_val, max_val, sample_number, t)  # array   闁告瑦锕㈤崳?cons
        sorted_sample_cons = sample_cons[sample_cons[:, -1].argsort()]  # array
        # 濞达綀娉曢弫?np.count_nonzero 閻犱緤绱曢悾濠氬矗椤栨繍鏀介悷娆欑悼濞堟垿寮导鏉戞
        ini_fea_num = np.count_nonzero(sorted_sample_cons[:, -1] == 0)
        if ini_fea_num >= popu_size:  # 闁告瑯鍨甸、鎴犳喆閿濆棙娈堕梺鎻掔箰閵囧﹥寰?
            ini_fea_pop = sorted_sample_cons[:ini_fea_num, :V]  # 闁告瑯鍨甸、鎴犳喆閿濆棗绲归柛娆愮墪閸ゅ级?
            """###閻犱緤绱曢悾濠氭儎椤旂晫鍨奸柛鎴ｅГ閺嗙喖宕?##"""
            #if t in [0, 0.05, 0.45]:
            #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            if t in [0, 0.05, 0.2, 0.45]:
                popul_objec = objective_DCP8_c1(ini_fea_pop, t, M, V, ini_fea_num)
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            #elif t in [3, 4, 5, 12]:
            elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                popul_objec = objective_DCP8_c1c2(ini_fea_pop, t, M, V, ini_fea_num)
            #elif t in [0.2, 0.25, 0.3]:
            elif t in [10, 11, 13, 14, 15]:
                popul_objec = objective_DCP6_c1c2c3(ini_fea_pop, t, M, V, ini_fea_num)
            # 闂傚牏鍋為弫鏌婂鍡楃瑩閹?
            popu_sort = fast_non_dominated_sort(ini_fea_pop.tolist(), popul_objec)  # array # 闁告瑦锕㈤崳?闁烩晩鍠楅悥锝夊磹?rank+闁规灚鍎茬亸瀣崉濠靛牜鐎查柨娑樻湰鐢挻绺介挊澶岀闁?
            popu_sort = popu_sort[:popu_size, :]  # array# 闁告瑦锕㈤崳?闁烩晩鍠楅悥锝夊磹?cons+rank+闁规灚鍎茬亸瀣崉濠靛牜鐎查柨娑樻湰鐢挻绺介挊澶岀闁?
        else:  # 闁告瑯鍨甸、鎴犳喆閿濆棙娈堕梺鎻掔箣缁楀鎼?
            ini_population = sorted_sample_cons[:popu_size, :V]
            """###閻犱緤绱曢悾濠氭儎椤旂晫鍨奸柛鎴ｅГ閺嗙喖宕?##"""
            #if t in [0, 0.05, 0.45]:
            #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            if t in [0, 0.05, 0.2, 0.45]:
                popul_objec = objective_DCP8_c1(ini_population, t, M, V, popu_size)
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
            #elif t in [3, 4, 5, 12]:
                popul_objec = objective_DCP8_c1c2(ini_population, t, M, V, popu_size)
            #elif t in [0.2, 0.25, 0.3]:
            elif t in [10, 11, 13, 14, 15]:
                popul_objec = objective_DCP6_c1c2c3(ini_population, t, M, V, popu_size)
            if ini_fea_num > 0:
                # 闁告瑯鍨甸、鎴犳喆閿濆濮滈柡鈧鐐插赋闁圭儤甯掔花?
                fea_pop = fast_non_dominated_sort(ini_population[:ini_fea_num, :].tolist(),popul_objec[:ini_fea_num])  # array # 闁告瑦锕㈤崳?闁烩晩鍠楅悥锝夊磹?rank+闁规灚鍎茬亸瀣崉濠靛牜鐎?
                max_rank = fea_pop[-1, -2]
                # 濞达綀娉曢弫?np.hstack() 闁告垼濮ら弳鐔肺熼鍕€婚弶鈺冨仦鐢瓨绋夊鍛閻炴稑鐬奸～鎺旂礃閵堝懏瀚查柛蹇撳濞蹭即寮介崶褉鍋?
                infea_pop = np.hstack((ini_population[ini_fea_num:, :], np.array(popul_objec[ini_fea_num:])))
                # 濞戞挸绉磋ぐ鑼偘瀹€鍐冩帡鎯冮崜鍗唍k=max_rank+1
                # 闁革腹鏆恘fea_pop闁汇劌瀚〒鍫曞触鎼存繄闁告帗閸у﹪宕濋悩杈╅柛鎺揳x_rank+1
                infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                # 闁革腹鏆恘fea_pop闁汇劌瀚〒鍫曞触鎼存繄闁告帗閸у﹪宕濋悩杈╅柛?鐟滅増鎸荤€氥垽骞愰妶鍫㈢崺缂?
                infea_pop = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
                popu_sort = np.vstack((fea_pop, infea_pop))
            else:
                max_rank = 0
                # 濞达綀娉曢弫?np.hstack() 闁告垼濮ら弳鐔肺熼鍕€婚弶鈺冨仦鐢瓨绋夊鍛閻炴稑鐬奸～鎺旂礃閵堝懏瀚查柛蹇撳濞蹭即寮介崶褉鍋?
                infea_pop = np.hstack((ini_population[ini_fea_num:, :], np.array(popul_objec[ini_fea_num:])))
                # 濞戞挸绉磋ぐ鑼偘瀹€鍐冩帡鎯冮崜鍗唍k=max_rank+1
                # 闁革腹鏆恘fea_pop闁汇劌瀚〒鍫曞触鎼存繄闁告帗閸у﹪宕濋悩杈╅柛鎺揳x_rank+1
                infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                # 闁革腹鏆恘fea_pop闁汇劌瀚〒鍫曞触鎼存繄闁告帗閸у﹪宕濋悩杈╅柛?鐟滅増鎸荤€氥垽骞愰妶鍫㈢崺缂?
                popu_sort = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
        # 闁汇垻鍠愰崹姘扁偓鐟版湰閺嗭綁鎯冮崟鐎ù鐘冲劶閻儳?
        ini_pop_path = os.path.join(checkpoint_dir1, f't={t}.npy')
        np.save(ini_pop_path, popu_sort)

        for iter in range(gen):  # 閺夆晩鍘洪崬娼诲☉妯?
            offspring = []
            for k in range(int(nCrossover / 2)):  # 闁汇垻鍠愰崹姘舵偉閺堥潧鏁?
                p1 = tournamentsel(popu_sort, V)  # 闁告帗閵?
                p2 = tournamentsel(popu_sort, V)
                while p1 == p2:
                    p2 = tournamentsel(popu_sort, V)
                # 濞存嚎鍊曞?
                off1, off2 = Crossover(p1, p2, V, min_val, max_val)  # list
                off1_copy = copy.deepcopy(off1)
                off2_copy = copy.deepcopy(off2)
                offspring.append(off1_copy)
                offspring.append(off2_copy)
            for k in range(int(nMutation)):  # 闁告瑦锚缁?
                i = random.randint(1, popu_size)  # 1闁告帞娈孭op濞戞柨濡潡鎮介悢绋跨亣濞戞挴鍋撳☉鎿冧邯濞堛垽寮甸悜妯绘闁?
                p = popu_sort[i - 1, :V]  # 闁规儼妫勮ぐ鍥矗濡櫣纾藉☉鎿冧簷缂嶅鏁嶇仦鐐殘闁规澘绮穣thon濞戞搩鍘惧▓鎴犳閵忕姷绌垮ù?鐎靛亾濠?
                off = Mutate(p, V, min_val, max_val)
                off_copy = copy.deepcopy(off)
                offspring.append(off_copy)
            ### 闁绘粠鍨伴。銊╂焻婢跺
            # 濞达綀娉曢弫?vstack 閻忓繐妫涢崺妤佺閿濆懏瀚查悗娑欏姃閸炵棯闂堟稒鍊婚柟宄板悑鐢?
            parent_off = np.vstack((popu_sort[:, :V], np.array(offspring)))
            """###閻犱緤绱曢悾濠氬冀闁垮鎷辩紒鎾呴檮濞兼交濠靛棗鍐€###"""
            #if t in [0, 0.05, 0.45]:
            #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
            if t in [0, 0.05, 0.2, 0.45]:
                parent_off_cons = constraint_DCP8_c1(parent_off, V, min_val, max_val, len(parent_off), t)  # array   闁告瑦锕㈤崳?cons
            #elif t in [0.1, 0.15, 0.35, 0.4]:
            #elif t in [3, 4, 5, 12]:
            elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                # 闁哄秷瀹撲胶鐥敂鑺ュ皢闁稿﹤鍚嬬敮鎾存償韫囨梹娈诲ù锝嗘尰鐢挻鎯?闁哄秷瀹撲線寮甸埀宕ユ惔婵堥柛鎺撳▓鎴﹀磹閼规壆绠婚悶娑樿嫰瀹曞本鎯旇箛鏂跨瑩闁?
                parent_off_cons = constraint_DCP8_c1c2(parent_off, V, min_val, max_val, len(parent_off), t)  # array   闁告瑦锕㈤崳?cons
            #elif t in [0.2, 0.25, 0.3]:
            elif t in [10, 11, 13, 14, 15]:
                parent_off_cons = constraint_DCP6_c1c2c3(parent_off, V, min_val, max_val, len(parent_off), t)  # array   闁告瑦锕㈤崳?cons
            # 闁哄秷瀹撲胶鐥敂鑺ュ皢闁稿﹤鍚嬬敮鎾存償韫囨梹娈诲ù锝嗘尰鐢挻鎯?
            # 闁哄秷瀹撲線寮甸埀宕ユ惔婵堥柛鎺撳▓鎴﹀磹閼规壆绠婚悶娑樿嫰瀹曞本鎯旇箛鏂跨瑩闁?
            sorted_parent_off_cons = parent_off_cons[parent_off_cons[:, -1].argsort()]  # array
            # 濞达綀娉曢弫?np.count_nonzero 閻犱緤绱曢悾濠氬矗椤栨繍鏀介悷娆欑悼濞堟垿寮导鏉戞
            iter_fea_num = np.count_nonzero(sorted_parent_off_cons[:, -1] == 0)

            if iter_fea_num >= popu_size:  # 闁告瑯鍨甸、鎴犳喆閿濆棙娈堕梺鎻掔箰閵囧﹥寰?
                iter_fea_pop = sorted_parent_off_cons[:iter_fea_num, :V]  # 闁告瑯鍨甸、鎴犳喆閿濆棗绲归柛娆愮墪閸ゅ级?
                """###闁汇垻鍠愰崹姘舵儎椤旂晫鍨奸柛鎴ｅГ閺嗙喖宕?##"""
                #if t in [0, 0.05, 0.45]:
                #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
                if t in [0, 0.05, 0.2, 0.45]:
                    popul_objec = objective_DCP8_c1(iter_fea_pop, t, M, V, iter_fea_num)
                #elif t in [0.1, 0.15, 0.35, 0.4]:
                #elif t in [3, 4, 5, 12]:
                elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                    popul_objec = objective_DCP8_c1c2(iter_fea_pop, t, M, V, iter_fea_num)
                #elif t in [0.2, 0.25, 0.3]:
                elif t in [10, 11, 13, 14, 15]:
                    popul_objec = objective_DCP6_c1c2c3(iter_fea_pop, t, M, V, iter_fea_num)
                # 闂傚牏鍋為弫鏌婂鍡楃瑩閹?
                popu_sort = fast_non_dominated_sort(iter_fea_pop.tolist(), popul_objec)  # array # 闁告瑦锕㈤崳?闁烩晩鍠楅悥锝夊磹?rank+闁规灚鍎茬亸瀣崉濠靛牜鐎查柨娑樻湰鐢挻绺介挊澶岀闁?
                popu_sort = popu_sort[:popu_size, :]  # array# 闁告瑦锕㈤崳?闁烩晩鍠楅悥锝夊磹?cons+rank+闁规灚鍎茬亸瀣崉濠靛牜鐎查柨娑樻湰鐢挻绺介挊澶岀闁?200濞?
            else:
                iter_population = sorted_parent_off_cons[:popu_size, :V]
                # 閻犱緤绱曢悾濠氬礆濠靛棭娼楃紒澶婄Ф閸忋垽鎯勯鐣屽灱闁告垼濮ら弳鐔煎磹?闁告瑯鍨甸、?濞戞挸绉磋ぐ鑼偘?
                """###闁汇垻鍠愰崹姘舵儎椤旂晫鍨奸柛鎴ｅГ閺嗙喖宕?##"""
                #if t in [0, 0.05, 0.45]:
                #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
                if t in [0, 0.05, 0.2, 0.45]:
                    popul_objec = objective_DCP8_c1(iter_population, t, M, V, popu_size)
                #elif t in [0.1, 0.15, 0.35, 0.4]:
                #elif t in [3, 4, 5, 12]:
                elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                    popul_objec = objective_DCP8_c1c2(iter_population, t, M, V, popu_size)
                #elif t in [0.2, 0.25, 0.3]:
                elif t in [10, 11, 13, 14, 15]:
                    popul_objec = objective_DCP6_c1c2c3(iter_population, t, M, V, popu_size)
                if iter_fea_num > 0:
                    # 闁告瑯鍨甸、鎴犳喆閿濆濮滈柡鈧鐐插赋闁圭儤甯掔花?
                    fea_pop = fast_non_dominated_sort(iter_population[:iter_fea_num, :].tolist(),popul_objec[:iter_fea_num])  # array # 闁告瑦锕㈤崳?闁烩晩鍠楅悥锝夊磹?rank+闁规灚鍎茬亸瀣崉濠靛牜鐎?
                    max_rank = fea_pop[-1, -2]
                    # 濞达綀娉曢弫?np.hstack() 闁告垼濮ら弳鐔肺熼鍕€婚弶鈺冨仦鐢瓨绋夊鍛閻炴稑鐬奸～鎺旂礃閵堝懏瀚查柛蹇撳濞蹭即寮介崶褉鍋?
                    infea_pop = np.hstack((iter_population[iter_fea_num:, :], np.array(popul_objec[iter_fea_num:])))
                    # 濞戞挸绉磋ぐ鑼偘瀹€鍐冩帡鎯冮崜鍗唍k=max_rank+1
                    # 闁革腹鏆恘fea_pop闁汇劌瀚〒鍫曞触鎼存繄闁告帗閸у﹪宕濋悩杈╅柛鎺揳x_rank+1
                    infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                    # 闁革腹鏆恘fea_pop闁汇劌瀚〒鍫曞触鎼存繄闁告帗閸у﹪宕濋悩杈╅柛?鐟滅増鎸荤€氥垽骞愰妶鍫㈢崺缂?
                    infea_pop = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
                    popu_sort = np.vstack((fea_pop, infea_pop))
                else:
                    # 闁兼儳鍢茶ぐ鍥ㄧ▔瀹ュ懎璁查悶娑樼焷琚欏ǎ鍥ｅ墲娴?
                    infeasible_sols = sorted_parent_off_cons[iter_fea_num:]
                    infea_vars = infeasible_sols[:, :V]
                    infea_cons = infeasible_sols[:, -1]

                    # 鐎靛船瀹曟宕ュ畝鍕ㄥ亾婢跺缂佹稒鐗滈弳?
                    selected_infea = []
                    remaining = popu_size - iter_fea_num

                    # 缂佹稒鐗滈弳?闁挎稒宀搁埀鐎氥劎鐥敂鑺ュ皢閺夆晜绻傚浠嬪嫉閳т焊韫囨洘鐣遍柛?0%
                    num_primary = int(remaining * 0.5)
                    if num_primary > 0:
                        min_cons_indices = np.argpartition(infea_cons, num_primary)[:num_primary]
                        selected_infea.extend(infea_vars[min_cons_indices])

                    # 缂佹稒鐗滈弳?闁挎稒宀搁埀鐎氥劑鎯勯鐣屽灱缂佸本妞藉Λ鍧楀嫉婢跺绋婇柛鏃€绋撳▓鎴犳喆閿濆繒绀勯梻鍫㈠仦閺佹煀瀹ュ棗绗撻幖鏉戦獜缁?
                    num_secondary = remaining - num_primary
                    if num_secondary > 0:
                        # 閻犱緤绱曢悾濠氭儎椤旂晫鍨奸柛鎴ｅГ閺嗙喖宕?
                        #if t in [0, 1, 2, 6, 7, 8, 9, 16, 17, 18, 19, 20]:
                        #if t in [0, 0.05, 0.45]:
                        if t in [0, 0.05, 0.2, 0.45]:
                            popul_objec = objective_DCP8_c1(infea_vars, t, M, V, len(infea_vars))
                        #elif t in [3, 4, 5, 12]:
                        #elif t in [0.1, 0.15, 0.35, 0.4]:
                        elif t in [0.1, 0.15, 0.25, 0.3, 0.35, 0.4]:
                            popul_objec = objective_DCP8_c1c2(infea_vars, t, M, V, len(infea_vars))
                        elif t in [10, 11, 13, 14, 15]:
                        #elif t in [0.2, 0.25, 0.3]:
                            popul_objec = objective_DCP6_c1c2c3(infea_vars, t, M, V, len(infea_vars))
                        # 闂傚牏鍋為弫鏌婂鍡楃瑩閹?
                        sorted_infea = fast_non_dominated_sort(infea_vars.tolist(), popul_objec)
                        selected_infea.extend(sorted_infea[:num_secondary, :V])

                    # 闁哄瀚紓鎾诲棘閹垫綒缂?
                    new_pop = np.vstack((
                        sorted_parent_off_cons[:iter_fea_num, :V],  # 闁告瑯鍨甸、鎴犳喆?
                        np.array(selected_infea)  # 缂佺畺閳х粭澶愬矗椤栨繍鏀介悷?
                    ))
                    # 闁告艾娴烽悽缁樺緞閸曞€為柨娑樼墔缁绘岸骞愭担绋挎枾闁哄牆閳ф缁舵晬?
                    if iter_fea_num > 0:
                        # 闁告瑯鍨甸、鎴犳喆閿濆濮滈柡鈧鐐插赋闁圭儤甯掔花?
                        fea_pop = fast_non_dominated_sort(new_pop[:iter_fea_num, :].tolist(),
                                                          popul_objec[:iter_fea_num])
                        max_rank = fea_pop[-1, -2]
                        # 濞达綀娉曢弫?np.hstack() 闁告垼濮ら弳鐔肺熼鍕€婚弶鈺冨仦鐢瓨绋夊鍛閻炴稑鐬奸～鎺旂礃閵堝懏瀚查柛蹇撳濞蹭即寮介崶褉鍋?
                        infea_pop = np.hstack((new_pop[iter_fea_num:, :], np.array(popul_objec[iter_fea_num:])))
                        # 濞戞挸绉磋ぐ鑼偘瀹€鍐冩帡鎯冮崜鍗唍k=max_rank+1
                        infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                        # 闁革腹鏆恘fea_pop闁汇劌瀚〒鍫曞触鎼存繄闁告帗閸у﹪宕濋悩杈╅柛?鐟滅増鎸荤€氥垽骞愰妶鍫㈢崺缂?
                        infea_pop = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
                        popu_sort = np.vstack((fea_pop, infea_pop))
                    else:
                        max_rank = 0
                        # 濞达綀娉曢弫?np.hstack() 闁告垼濮ら弳鐔肺熼鍕€婚弶鈺冨仦鐢瓨绋夊鍛閻炴稑鐬奸～鎺旂礃閵堝懏瀚查柛蹇撳濞蹭即寮介崶褉鍋?
                        infea_pop = np.hstack((new_pop[iter_fea_num:, :], np.array(popul_objec[iter_fea_num:])))
                        # 濞戞挸绉磋ぐ鑼偘瀹€鍐冩帡鎯冮崜鍗唍k=max_rank+1
                        infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                        # 闁革腹鏆恘fea_pop闁汇劌瀚〒鍫曞触鎼存繄闁告帗閸у﹪宕濋悩杈╅柛?鐟滅増鎸荤€氥垽骞愰妶鍫㈢崺缂?
                        popu_sort = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
                    # max_rank = 0
                    # # 濞达綀娉曢弫?np.hstack() 闁告垼濮ら弳鐔肺熼鍕€婚弶鈺冨仦鐢瓨绋夊鍛閻炴稑鐬奸～鎺旂礃閵堝懏瀚查柛蹇撳濞蹭即寮介崶褉鍋?
                    # infea_pop = np.hstack((iter_population[iter_fea_num:, :], np.array(popul_objec[iter_fea_num:])))
                    # # 濞戞挸绉磋ぐ鑼偘瀹€鍐冩帡鎯冮崜鍗唍k=max_rank+1
                    # # 闁革腹鏆恘fea_pop闁汇劌瀚〒鍫曞触鎼存繄闁告帗閸у﹪宕濋悩杈╅柛鎺揳x_rank+1
                    # infea_pop = np.c_[infea_pop, (max_rank + 1) * np.ones(infea_pop.shape[0])]
                    # # 闁革腹鏆恘fea_pop闁汇劌瀚〒鍫曞触鎼存繄闁告帗閸у﹪宕濋悩杈╅柛?鐟滅増鎸荤€氥垽骞愰妶鍫㈢崺缂?
                    # popu_sort = np.c_[infea_pop, 0 * np.ones(infea_pop.shape[0])]
            if iter == gen - 1:  # 闁哄牃鍋撻柛姘凹缁斿瓨绂掗敐蹇曠閺夊牊鎸搁崵娼婚婵嗘暕闁汇劌瀚弻鐔?
                # 闁圭枃椤╋箓骞栧鍛亶rank=1闁汇劌瀚板寮ㄩ鐐插赋闂?
                min_rank = 1
                non_solus = popu_sort[popu_sort[:, -2] == min_rank]
                # 闁圭枃椤╋箓骞栧鍛亶缂佹拝闄勫绋?闁汇劌瀚ぐ鑼偘瀹€鍕闁衡偓椤栫偛甯抽梻?
                fea_non_solus = non_solus[non_solus[:, -3] == 0]  # array

                if len(fea_non_solus) > 0:  # 閻犲洣鐒﹀Σ鎴犫偓娑櫭﹢宕ｉ婵愭斀闂傚牏鍋為弫鏌婂鍩挎帡鏁?闁瑰吋绮堢粭澶愬礆閹峰睗鎺斾焊鏉堚晝娉㈤柡澶屽枍閸炴儘娓氬﹦绀夐悹鍥︾劍濡叉垹绮诲Δ浣恒€婇柛锔哄妼閹妫冮姀鈩冿骏婵炲娲橀幃鎶藉礆?
                    # 閻犱緤绱曢悾绫洪柡鍐硾閸┿垺绋夌€ｇ暠闁硅埖閵嗗鎲?
                    satisfied_degree = []
                    two_obj = fea_non_solus[:, V:V + M - 1]  # 濞戞挶鍊曢崹鎯勯鐣屽灱闁稿﹦銆嬬槐婕?闁告粌鐣?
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
                    compromise_solution = fea_non_solus[max_index, :V]  # 闁硅埖閵嗗鎲?
                    compromise_solution_obj = two_obj[max_index, :]  # 闁硅埖閵嗗鎲撮敐鍥ㄧ獥闁哄秴娲ら埀?
                    x_best = compromise_solution  # 閺夆晜绋戠€佃尙绱掗幘瀛樺皢

                    # 闁告瑯浜濆﹢浣衡偓娑櫭﹢宕ｉ婵愭斀闂傚牏鍋為弫鏌婂鍩挎帡骞嶅鍕閻庢稒锕槐婵囨媴鐠恒劍鏆?np.save 濞ｅ洦绻傞悺?NumPy 闁轰焦澹嗙划宥夊礆閻楀牊鐎ù?
                    front_pop_path = os.path.join(checkpoint_dir2, f't={t}.npy')  # 濞ｅ洦绻傞悺銊╂閻愬瓨鏆滈梺鏉跨Х琚?
                    np.save(front_pop_path, fea_non_solus)
                    compromise_indi_path = os.path.join(checkpoint_dir3, f't={t}.npy')  # 濞ｅ洦绻傞悺銊╂閻愬瓨鏆滈梺鏉跨Х琚?
                    np.save(compromise_indi_path, fea_non_solus[max_index, :])

                    # 缂備焦锚濞存﹢鏁嶇仦鑲╃閻庢稒蓱閺嗙喖骞?
                    # 闁告帗绋戠紓鎾诲棘閹电暠闁搞儲鍎抽懜浼村箣閺嵮呮憤闁?
                    #      plt.figure()
                    # 缂備焦锚閸╂寮敐鍥т化闁?
                    plt.scatter(two_obj[:, 0].tolist(), two_obj[:, 1].tolist(), marker='o', color='blue', label='optimal solutions')
                    plt.scatter(compromise_solution_obj[0], compromise_solution_obj[1], marker='o', color='red', label='compromise_solution')

                    # 婵烇綀婵偤寮介崶鈺婂姰闁告粌鏈悥锝嗭紣?
                    plt.xlabel('F1')
                    plt.ylabel('F2')
                    plt.title('DCP8')

                    # 婵烇綀婵偤宕堕崣銉т紣
                    plt.legend()
                    # 闁圭娲ら悾鐐┍濠靛棛鎽犻柣銊ュ閻儳閸曞闁哄倸娲ｅ▎銏ゅ触?
                    save_path = 'outputs/PWDCMO/PF_picture'
                    os.makedirs(save_path, exist_ok=True)  # 濞ｅ浂鍠楅弫鍏肩▔鏉炴壆绋戦悽鏈﹢婊勭┍濠靛棛鎽犻柣銊ュ閻儳?
                    filename = os.path.join(save_path, f't={t}.png')

                    # 閻忓繐妫欓惁鈥抽悩鍙夌闁绘娲ｇ换姘扁偓娑櫭肩拹鐔煎箰閸パ呮毎闁汇劌瀚惌鎯ч崟瀚查柡鍌氭矗濞嗐垽宕?
                    plt.savefig(filename)
                    plt.clf()  # 婵炴挸鎳樺▍搴ゃ亹閹惧啿闁汇劌瀚ù妯裤亹?
                    # 闁哄嫬澧介妵姘跺箥閳у嫉婢跺﹥绂堢憸?
                    # plt.show()
            print('閺夆晩鍘洪崬鈻庨埄鍐╂闁挎稒}闁挎稑ank=1闁汇劌瀚柌婊勬媴閹惧瓨娈堕柨娑檥'.format(iter+1, np.count_nonzero(popu_sort[:, -2] == 1)))
