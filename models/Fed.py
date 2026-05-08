#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import copy
#import torch
#from torch import nn


def FedAvg1(c1):
    # 计算权重的平均值
    average_weights = [w1 / 1.0 for w1 in c1]
    return average_weights

def FedAvg2(c1, c2):
    # 计算权重的平均值
    average_weights = [(w1+w2) / 2.0 for w1, w2 in zip(c1,c2)]
    return average_weights

def FedAvg3(c1, c2, c3):
    # 计算权重的平均值
    average_weights = [(w1 + w2 +w3 ) / 3.0 for w1, w2, w3 in
                       zip(c1, c2, c3)]
    return average_weights