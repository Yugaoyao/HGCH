import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np 

class VAE_Encoder(nn.Module):
    def __init__(self,n_in,n_hidden,n_out,keep_prob=1.0):
        super(VAE_Encoder,self).__init__()
        self.n_out = n_out
        self.layer1 = nn.Sequential(nn.Linear(n_in,n_hidden),
                                    nn.ELU(),
                                    nn.Dropout(1-keep_prob))
        self.layer2 = nn.Sequential(nn.Linear(n_hidden,n_hidden),
                                    nn.Tanh(),
                                    nn.Dropout(1-keep_prob))
        self.fc_out = nn.Linear(n_hidden,n_out*2)
        self._init_weight()

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data)
                m.bias.data.fill_(0.01)
    
    def forward(self,inputs,eps=1e-8):
        h0 = self.layer1(inputs)
        h1 = self.layer2(h0)
        out = self.fc_out(h1)
        mean = out[:,:self.n_out]
        std = F.softplus(out[:,self.n_out:]) + eps
        return (mean,std)

class VAE_Decoder(nn.Module):
    def __init__(self, n_in, n_hid, n_out, n_label, keep_prob=1.0):
        super(VAE_Decoder,self).__init__()
        self.n_label = n_label
        self.layer1 = nn.Sequential(nn.Linear(n_in,n_hid),
                nn.Tanh(),
                nn.Dropout(1-keep_prob))
        self.layer2 = nn.Sequential(nn.Linear(n_hid,n_hid),
                nn.ELU(),
                nn.Dropout(1-keep_prob))
        self.fc_out = nn.Linear(n_hid,n_out)
        self._init_weight()

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data)
                m.bias.data.fill_(0.01)

    def forward(self, z):
        h0 = self.layer1(z)
        h1 = self.layer2(h0)
        features_hat = self.fc_out(h1)
        labels_hat = F.sigmoid(z[:, -self.n_label:])
        return features_hat, labels_hat