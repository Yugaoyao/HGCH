import torch
import numpy as np
from sklearn.preprocessing import OneHotEncoder

def binarize_class(y):  
    label = y.reshape(len(y), -1)
    enc = OneHotEncoder(categories='auto') 
    enc.fit(label)
    label = enc.transform(label).toarray().astype(np.float32)     
    label = torch.from_numpy(label)
    return label

def partialize(y, t='binomial', p=0.5):
    new_y = y.copy()
    n, c = y.shape[0], y.shape[1]
    avgC = 0

    if t=='binomial':
        for i in range(n):
            row = new_y[i, :] 
            ori_cnt = np.sum(row)
            row[np.where(np.random.binomial(1, p, c)==1)] = 1
            while np.sum(row) == ori_cnt:
                row[np.random.randint(0, c)] = 1
            avgC += np.sum(row)
            new_y[i] = row #/ torch.sum(row) 
    avgC = avgC / n    
    return new_y, avgC