#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
"""
import numpy as np
import tensorflow as tf
import random
import copy
import scipy.io
"""

import numpy as np

def DCP2_population(N, V, min_range, max_range, t, constraint_type):
   #初始化DCP2
   pop = [] #初始化种群
   c = 0 #初始化计数器
   G = np.sin(0.5 * np.pi * t) #计算G

   while c < N:
       x = np.zeros(V)
       for i in range(V):
           x[i] = min_range[i] + (max_range[i] - min_range[i]) * np.random.random()
       g = 1 + np.sum((x[1:] - G) ** 2 + np.sin (0.5 * np.pi * (x[1:] - G) **2))
       f1 = g * (x[0] + 0.25 * G * np.sin(np.pi * x[0]))
       f2 = g * (1 - x[0] + 0.25 * G * np.sin(np.pi * x[0]))
       c1 = (4 * f1 + f2 -1) * (0.3 * f1 + f2 - 0.3) >=0
       c2 = (1.85 - f1 - f2 - (0.3 * np.sin(3 * np.pi * (f2 - f1))) ** 2) * (f1 + f2 - 1.3) <=0
       if constraint_type == 1:
           if c1:
               pop.append(x)
               c += 1
       elif constraint_type == 2:
           if c2:
               pop.append(x)
               c += 1
       else:
           raise ValueError("Invalid constraint type. Use 1 for c1 or 2 for c2.")
   return np.array(pop)
def DCP3_population(N, V, min_range, max_range, t, constraint_type):
    """
    Generate a population for the DCP3 problem with specified constraint type.

    Parameters:
    N (int): Population size.
    V (int): Number of decision variables.
    min_range (numpy array): Minimum range for each decision variable.
    max_range (numpy array): Maximum range for each decision variable.
    t (float): Time variable affecting the range of some variables.
    constraint_type (int): The type of constraint to satisfy (1 for c1, 2 for c2, 3 for c3).

    Returns:
    numpy array: The generated population.
    """

    #初始化DCP3
    pop = []  # Initialize population list
    c = 0  # Initialize counter
    G = np.abs(np.sin(0.5 * np.pi * t))  # Compute G based on t

    while c < N:
        x = np.zeros(V)  # Initialize decision variables
        for i in range(V):
            x[i] = min_range[i] + (max_range[i] - min_range[i]) * np.random.random()     # Randomly generate each decision variable value

        # Calculate g
        g = 1 + np.sum(np.sqrt(np.abs(x[1:] - G)))

        # Calculate objective functions f1 and f2
        f1 = g * x[0] + G**2
        f2 = g * (1 - x[0]) + G**2

        # Calculate constraints c1, c2, and c3
        c1 = ((f1 - 1) ** 2 + (f2 - 0.2) ** 2 - 0.3 ** 2) * ((f1 - 0.2) ** 2 + (f2 - 1) ** 2 - 0.3 ** 2) >= 0
        c2 = (f1 ** 2 + f2 ** 2 - 4 ** 2) <= 0
        c3 = ((f1 ** 2 + f2 ** 2 - (3.1 + 0.2 * np.sin(4 * np.arctan(f2 / f1+np.finfo(float).eps)) ** 2) ** 2) * (f1 ** 2 + f2 ** 2 - 2.3 ** 2)) >= 0   #np.finfo(float).eps是 NumPy 库中的一个常量，它表示最小的正数，使得 .这被称为机器 epsilon，用于避免除以零等问题或执行稳定的数值

        # Check constraints based on constraint_type
        if constraint_type == 1:
            if c1:
                pop.append(x)
                c += 1
        elif constraint_type == 2:
            if c2:
                pop.append(x)
                c += 1
        elif constraint_type == 3:
            if c3:
                pop.append(x)
                c += 1
        else:
            raise ValueError("Invalid constraint type. Use 1 for c1, 2 for c2, or 3 for c3.")

    return np.array(pop)  # Return the generated population

def DCP6_population(N, V, min_range, max_range, t, constraint_type):
    ## 初始化DCP6
    pop = []
    c = 0
    G = np.sqrt(np.abs(np.sin(0.5 * np.pi * t)))
    while c < N:
        x = np.zeros(V)
        for i in range(V):
            x[i] = min_range[i] + (max_range[i] - min_range[i]) * np.random.random()
        g = 1 + 6 * np.sum(x[1:] ** 2)
        f1 = g * x[0]
        f2 = g * (1 - x[0])
        c1 = f1 + f2 - (4.5 + 0.08 * np.sin(2*np.pi * (f2 - f1 / 1.6))) <= 0
        c2 = (f1 * np.cos(- np.pi / 4) - f2 * np.sin(- np.pi / 4)) ** 2 / 1.1 ** 2 + (f1 * np.sin(- np.pi / 4) + f2 * np.cos(- np.pi / 4)) ** 2 / (0.1 + G) ** 2 >= (0.1 + G) ** 2
        c3 = (f1 + f2 - (3.2 - G - 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.5)))) * (f1 + f2 - (2 - 0.08 * np.sin(2 * np.pi * (f2 - f1 / 1.5)))) >=0
        if constraint_type == 1:
            if c1:
                pop.append(x)
                c += 1
        elif constraint_type == 2:
            if c2:
                pop.append(x)
                c += 1
        elif constraint_type == 3:
            if c3:
                pop.append(x)
                c += 1
        else:
            raise ValueError("Invalid constraint type. Use 1 for c1, 2 for c2, or 3 for c3.")
    return np.array(pop)

def DCP8_population(N, V, min_range, max_range, t, constraint_type):
    ## 初始化DCP6
    pop = []
    c = 0
    G = np.sin(0.5 * np.pi * t)
    while c < N:
        x = np.zeros(V)
        for i in range(V):
            x[i] = min_range[i] + (max_range[i] - min_range[i]) * np.random.random()
        g = 1 + np.sum(np.abs(x[1:] - G) ** 2 - np.cos(np.pi * (x[1:] - G)) + 1) ** 2
        f1 = g * x[0]
        f2 = g * (1 - x[0])
        c1 = (np.sqrt(f1) + np.sqrt(f2) - 0.95 - 0.5 * np.abs(G)) * (f1 ** 1.5 + f2 ** 1.5 - 1.3 ** 1.5) >= 0
        c2 = (0.8 * f1 + f2 - (2.5 + 0.08 * np.sin(2 * np.pi * (f2 - f1)))) * ((0.93 + np.abs(G) / 3) * f1 + f2 - (2.7 + 0.5 * np.abs(G) + 0.08 * np.sin(2 * np.pi * (f2 - f1)))) >= 0
        if constraint_type == 1:
            if c1:
                pop.append(x)
                c += 1
        elif constraint_type == 2:
            if c2:
                pop.append(x)
                c += 1
        else:
            raise ValueError("Invalid constraint type. Use 1 for c1, 2 for c2, or 3 for c3.")
    return np.array(pop)
def DCMOP1_population(N, V, min_range, max_range, t, constraint_type):
    ## 初始化DCP6
    pop = []
    c = 0
    s = np.max([3.5 - 0.14 * t, 0.7 + 0.14 * t])
    m = np.max([1.43 - 0.05 * t, 0.43 + 0.05 * t])
    w = 2
    while c < N:
        x = np.zeros(V)
        for i in range(V):
            x[i] = min_range[i] + (max_range[i] - min_range[i]) * np.random.random()
        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        c3 = m < 6
        if constraint_type == 1:
            if c1:
                pop.append(x)
                c += 1
        elif constraint_type == 2:
            if c2:
                pop.append(x)
                c += 1
        elif constraint_type == 3:
            if c3:
                pop.append(x)
                c += 1
        else:
            raise ValueError("Invalid constraint type. Use 1 for c1, 2 for c2, or 3 for c3.")
    return np.array(pop)

def DCMOP2_population(N, V, min_range, max_range, t, constraint_type):
    ## 初始化DCMOP2
    pop = []
    c = 0
    s = np.max([2.5 - 0.05 * t, 1.5 + 0.05 * t])
    m = np.max([1.16 - 0.075 * t, -0.34 + 0.075 * t])
    w = 2
    while c < N:
        x = np.zeros(V)
        for i in range(V):
            x[i] = min_range[i] + (max_range[i] - min_range[i]) * np.random.random()
        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        c3 = m < 6
        if constraint_type == 1:
            if c1:
                pop.append(x)
                c += 1
        elif constraint_type == 2:
            if c2:
                pop.append(x)
                c += 1
        elif constraint_type == 3:
            if c3:
                pop.append(x)
                c += 1
        else:
            raise ValueError("Invalid constraint type. Use 1 for c1, 2 for c2, or 3 for c3.")
    return np.array(pop)

def DCMOP7_population(N, V, min_range, max_range, t, constraint_type):
    ## 初始化DCMOP7
    pop = []
    c = 0
    s = np.min([2.1 + 0.14 * t, 4.9 - 0.14 * t])
    m = np.min([0.93 + 0.05 * t, 1.93 - 0.05 * t])
    w = 6 * np.sin(0.2 * np.pi * (t + 1))
    while c < N:
        x = np.zeros(V)
        for i in range(V):
            x[i] = min_range[i] + (max_range[i] - min_range[i]) * np.random.random()
        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        c3 = m < 6
        if constraint_type == 1:
            if c1:
                pop.append(x)
                c += 1
        elif constraint_type == 2:
            if c2:
                pop.append(x)
                c += 1
        elif constraint_type == 3:
            if c3:
                pop.append(x)
                c += 1
        else:
            raise ValueError("Invalid constraint type. Use 1 for c1, 2 for c2, or 3 for c3.")
    return np.array(pop)
def DCMOP8_population(N, V, min_range, max_range, t, constraint_type):
    ## 初始化DCP6
    pop = []
    c = 0
    s = np.max([2 + 0.05 * t, 3 - 0.05 * t])
    m = np.max([0.41 + 0.075 * t, 1.91 - 0.075 * t])
    w = 6 * np.sin(0.2 * np.pi * (t + 1))
    while c < N:
        x = np.zeros(V)
        for i in range(V):
            x[i] = min_range[i] + (max_range[i] - min_range[i]) * np.random.random()
        g = np.sum((x[1:] - (1 - 0.9 * np.sin(0.2 * np.pi * t))) ** 2)
        f1 = (1 + g) * (x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        f2 = (1 + g) * (s - x[0] + 0.05 * np.sin(w * np.pi * x[0]))
        c1 = np.cos(np.pi / 4) * f2 - np.sin(np.pi / 4) * f1 - m >= 0.2 * np.abs(np.sin(np.pi * (np.sin(- np.pi / 16) * (f2 - 1) + np.cos(- np.pi / 16) * f1))) ** 0.5
        c2 = f1 + f2 - 6 < 0
        c3 = m < 6
        if constraint_type == 1:
            if c1:
                pop.append(x)
                c += 1
        elif constraint_type == 2:
            if c2:
                pop.append(x)
                c += 1
        elif constraint_type == 3:
            if c3:
                pop.append(x)
                c += 1
        else:
            raise ValueError("Invalid constraint type. Use 1 for c1, 2 for c2, or 3 for c3.")
    return np.array(pop)


def generateDATA_DCP2(N, V, min_range, max_range, t):
    #初始化DCP2
    DCP2_pop_c1 = DCP2_population(N, V, min_range, max_range, t, constraint_type=1)  # Generate population satisfying c1
    DCP2_pop_c2 = DCP2_population(N, V, min_range, max_range, t, constraint_type=2)  # Generate population satisfying c2
    return np.array(DCP2_pop_c1), np.array(DCP2_pop_c2)      # Return two populations

def generateDATA_DCP3(N, V, min_range, max_range, t):
    #初始化DCP3
    DCP3_pop_c1 = DCP3_population(N, V, min_range, max_range, t, constraint_type=1)  # Generate population satisfying c1
    DCP3_pop_c2 = DCP3_population(N, V, min_range, max_range, t, constraint_type=2)  # Generate population satisfying c2
    DCP3_pop_c3 = DCP3_population(N, V, min_range, max_range, t, constraint_type=3)  # Generate population satisfying c3
    return np.array(DCP3_pop_c1), np.array(DCP3_pop_c2), np.array(DCP3_pop_c3)  # Return three populations
def generateDATA_DCP6(N, V, min_range, max_range, t):
    #初始化DCP2
    DCP6_pop_c1 = DCP6_population(N, V, min_range, max_range, t, constraint_type=1)  # Generate population satisfying c1
    DCP6_pop_c2 = DCP6_population(N, V, min_range, max_range, t, constraint_type=2)  # Generate population satisfying c2
    DCP6_pop_c3 = DCP6_population(N, V, min_range, max_range, t, constraint_type=3)  # Generate population satisfying c3
    return np.array(DCP6_pop_c1), np.array(DCP6_pop_c2), np.array(DCP6_pop_c3)      # Return three populations

def generateDATA_DCP8(N, V, min_range, max_range, t):
    #初始化DCP2
    DCP8_pop_c1 = DCP8_population(N, V, min_range, max_range, t, constraint_type=1)  # Generate population satisfying c1
    DCP8_pop_c2 = DCP8_population(N, V, min_range, max_range, t, constraint_type=2)  # Generate population satisfying c2
    return np.array(DCP8_pop_c1), np.array(DCP8_pop_c2)      # Return two populations

def generateDATA_DCMOP1(N, V, min_range, max_range, t):
    #初始化DCP2
    DCMOP1_pop_c1 = DCMOP1_population(N, V, min_range, max_range, t, constraint_type=1)  # Generate population satisfying c1
    DCMOP1_pop_c2 = DCMOP1_population(N, V, min_range, max_range, t, constraint_type=2)  # Generate population satisfying c2
    DCMOP1_pop_c3 = DCMOP1_population(N, V, min_range, max_range, t, constraint_type=3)  # Generate population satisfying c3
    return np.array(DCMOP1_pop_c1), np.array(DCMOP1_pop_c2), np.array(DCMOP1_pop_c3)      # Return three populations

def generateDATA_DCMOP2(N, V, min_range, max_range, t):
    #初始化DCP2
    DCMOP2_pop_c1 = DCMOP2_population(N, V, min_range, max_range, t, constraint_type=1)  # Generate population satisfying c1
    DCMOP2_pop_c2 = DCMOP2_population(N, V, min_range, max_range, t, constraint_type=2)  # Generate population satisfying c2
    DCMOP2_pop_c3 = DCMOP2_population(N, V, min_range, max_range, t, constraint_type=3)  # Generate population satisfying c3
    return np.array(DCMOP2_pop_c1), np.array(DCMOP2_pop_c2), np.array(DCMOP2_pop_c3)      # Return three populations
def generateDATA_DCMOP7(N, V, min_range, max_range, t):
    #初始化DCMOP7
    DCMOP7_pop_c1 = DCMOP7_population(N, V, min_range, max_range, t, constraint_type=1)  # Generate population satisfying c1
    DCMOP7_pop_c2 = DCMOP7_population(N, V, min_range, max_range, t, constraint_type=2)  # Generate population satisfying c2
    DCMOP7_pop_c3 = DCMOP7_population(N, V, min_range, max_range, t, constraint_type=3)  # Generate population satisfying c3
    return np.array(DCMOP7_pop_c1), np.array(DCMOP7_pop_c2), np.array(DCMOP7_pop_c3)      # Return three populations
def generateDATA_DCMOP8(N, V, min_range, max_range, t):
    #初始化DCP2
    DCMOP8_pop_c1 = DCMOP8_population(N, V, min_range, max_range, t, constraint_type=1)  # Generate population satisfying c1
    DCMOP8_pop_c2 = DCMOP8_population(N, V, min_range, max_range, t, constraint_type=2)  # Generate population satisfying c2
    DCMOP8_pop_c3 = DCMOP8_population(N, V, min_range, max_range, t, constraint_type=3)  # Generate population satisfying c3
    return np.array(DCMOP8_pop_c1), np.array(DCMOP8_pop_c2), np.array(DCMOP8_pop_c3)      # Return three populations

# # Example usage:
# N = 10  # Population size
# V = 10  # Number of decision variables
# min_range = [0] + [-1] * (V - 1)  # 第一个变量的最小值为0，其他变量的最小值为-1
# max_range = [1] + [1] * (V - 1)  # 第一个变量的最大值为1，其他变量的最大值为1
# t = 0.5
# DCP8_pop_c1, DCP8_pop_c2 = generateDATA_DCP8(N, V, min_range, max_range, t)
# print(DCP8_pop_c1, DCP8_pop_c2)




