import torch 
import torch.nn.functional as F
import numpy as np

def ToPL(L, RL, sof=True, sap=False):
    if sap: L[L<0.05] = 0; L[L>0.95] = 1
    if sof: L = F.softmax(L, dim=1)
    nL = L * RL
    nL = nL / nL.sum(dim=1).repeat(nL.size(1), 1).transpose(0, 1)
    return nL

def pseudo_s(p):
    new_p = torch.zeros_like(p)
    ind = torch.argsort(p, dim=1, descending=True)
    bs = p.shape[0]
    
    for i in range(bs):
        new_p[i][ind[i][0]] = 1

    return new_p

def label_enhance(enc, features, labels, n_instance, n_label, args):
    device = args['device']
    enc.to(device)
    enc.eval()
    indices = np.arange(n_instance)

    distributions = []
    batch_data = torch.cat((features, labels),1).to(torch.float32).to(device)
    # forward
    (mu, sigma) = enc(batch_data)
    d = F.sigmoid(mu[:, -n_label:])
    distributions.extend(d.data.cpu().numpy())
    return distributions

def mapping_func(mode='convex'):
    if mode == 'convex':
        return lambda x: (6 - 5 * x) / (4 - 2 * x)
    elif mode == 'linear':
        return lambda x: -0.8 * x + 1
    elif mode == 'tanh':
        return lambda x: (np.tanh(10*(- x + 0.8)) + 1) + 0.5
    elif mode == 'static':
        return lambda x: 1

import math
def multi_mapping(x):
    return 2 / torch.sqrt(x + 2)