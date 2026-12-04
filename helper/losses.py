import torch
from torch import nn
import torch.nn.functional as F
from .utils import *

def calculate_similarity_noc(labels1, labels2, tau):
    label1[label1 < tau] = 0
    label2[label2 < tau] = 0
    s = torch.mm(labels1, labels2.T)
    s = (s > 0).float()
    return s

def calculate_similarity(labels1, labels2, cls_threshold):
    ind1 = torch.argmax(labels1, dim=1)
    ind2 = torch.argmax(labels2, dim=1)
    a = (labels1 > 0).float()
    row_sums = a.sum(dim=1, keepdim=True)
    dec_row = multi_mapping(row_sums)
    mask = (labels1 < cls_threshold * dec_row.expand_as(a)) | (labels2 < cls_threshold * dec_row.expand_as(a))
    labels1[mask] = 0
    labels2[mask] = 0
    for i in range(ind1.shape[0]): labels1[i][ind1[i]] = 1
    for i in range(ind2.shape[0]): labels2[i][ind2[i]] = 1
    s = torch.mm(labels1, labels2.T)
    s = (s > 0).float()
    return s

def similarity_loss(u, v, s):
    u = u.double()
    v = v.double()
    omega = torch.mm(u, v.T) / 2
    loss = -((s > 0).float() * omega - torch.log(1 + torch.exp(omega)))
    loss = torch.mean(loss)
    return loss

def apl_similarity_loss(u, v, s):
    u = u.double()
    v = v.double()
    omega = torch.mm(u, v.T) / 2
    loss = -((s > 0).float() * omega - torch.log(1 + torch.exp(omega))) * abs(s)
    loss = torch.mean(loss)
    return loss

def similarity_loss2(u, v, s):
    u = u.double()
    v = v.double()
    omega = torch.mm(u, v.T) / 2
    loss = (s >= 0) * (F.softplus(omega) - s * omega)
    loss = torch.mean(loss)
    return loss

def info_nce_loss(out_1, out_2, label1, label2):
    label1 = F.normalize(label1, dim=1)
    label2 = F.normalize(label2, dim=1)
    targets = torch.mm(label1, label2.T)*2-1
    out_1 = F.normalize(out_1, dim=1) 
    out_2 = F.normalize(out_2, dim=1)
    scores = torch.mm(out_1, out_2.T)
    return F.mse_loss(scores, targets)

BCELOSS = nn.BCELoss()
def bce_loss(pred, label):
    return BCELOSS(pred, label)

def mce_loss(pred, label):
    label /= torch.sum(label, dim=1, keepdim=True).expand_as(label)
    return torch.mean(torch.sum(-label * F.log_softmax(pred, -1), -1))

class BCEQuantization(nn.Module):
    def __init__(self, std):
        super(BCEQuantization, self).__init__()
        self.BCE = nn.BCELoss()
        self.std = std
    
    def normal_dist(self, x, mean, std):
        prob = torch.exp(-0.5 * ((x - mean) / std) ** 2)
        return prob
    
    def forward(self, x, y):
        x_a = self.normal_dist(x, mean=1.0, std=self.std)
        x_b = self.normal_dist(x, mean=-1.0, std=self.std)
        y = (y + 1.0) / 2.0
        l_a = self.BCE(x_a, y)
        l_b = self.BCE(x_b, 1-y) 
        return (l_a + l_b)

QUANTLOSS = BCEQuantization(std=0.5)

def quant_loss(x):
    return QUANTLOSS(x)

criterion_md = nn.CrossEntropyLoss()
def gan_loss(view1_modal_view1, view2_modal_view1, view1_modal_view2, view2_modal_view2):
    bs = view1_modal_view1.size()[0]
    img_md = torch.ones(bs, dtype=torch.long).cuda()
    txt_md = torch.zeros(bs, dtype=torch.long).cuda()
    return criterion_md(view1_modal_view1, img_md) + criterion_md(view2_modal_view1, txt_md) + \
           criterion_md(view1_modal_view2, img_md) + criterion_md(view2_modal_view2, txt_md)


def gauss_kl_loss(mu,sigma,eps = 1e-12):
    mu_square = torch.pow(mu,2)
    sigma_square = torch.pow(sigma,2)
    loss = mu_square + sigma_square - torch.log(eps+sigma_square) - 1
    loss = 0.5 * loss.mean(1)
    return loss.mean()