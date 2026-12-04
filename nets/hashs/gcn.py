import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import math

class VGAE_Encoder(nn.Module):
    def __init__(self, n_in, n_hid, n_out):
        super(VGAE_Encoder,self).__init__()
        self.n_out = n_out
        self.pc = nn.Linear(n_in, n_hid)
        self.gcn = GCN(n_hid, n_hid)
        self.fc = nn.Linear(n_hid, n_out*2)

    def forward(self, graph, latent):
        latent = self.pc(latent)
        h = self.gcn(graph, latent)
        out = self.fc(h)
        mean = out[:, :self.n_out]
        std = out[:, self.n_out:]
        #std = F.softplus(out[:,self.n_out:]) + 1e-8
        return (mean, std)

class HeGCN(nn.Module):
    def __init__(self, nin, nout):
        super(HeGCN, self).__init__()
        # self.isgcn = GraphConvolution(nin, nout)
        # self.hegcn = GraphConvolution(nin, nout)

    def forward(self, isg, heg, x):
        # hegx = self.hegcn(x, heg)
        # isgx = self.isgcn(x, isg)
        isgx = torch.mm(isg, x)
        hegx = torch.mm(heg, x)
        return torch.tanh(isgx), torch.tanh(hegx)  

class GCN(nn.Module):
    def  __init__(self, nin, nhid, nout):
        super(GCN, self).__init__()

        self.gc1 = GraphConvolution(nin, nhid)
        self.gc2 = GraphConvolution(nhid, nout)

    def forward(self, x, adj):    #x特征矩阵,agj邻接矩阵 
        x = F.relu(self.gc1(x, adj))
        x = self.gc2(x, adj)
        return x

class GraphConvolution(nn.Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output