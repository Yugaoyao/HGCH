import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from nets.clips.model import load_download_clip, Transformer
from nets.hashs.vae import *

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_uniform_(m.weight, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)
    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

class ResidualMLPs(nn.Module):
    """
    Residual MLPs
    ***D - ***D
    """

    def __init__(self, org_dim, dropout=0., num_layers=2, activation='relu'):
        super().__init__()
        self.num_layers = num_layers

        if activation == 'relu':
            self.activation_layer = nn.ReLU()
        elif activation == 'gelu':
            self.activation_layer = nn.GELU()
        else:
            pass

        self.mlps = nn.ModuleList(nn.Sequential(
            nn.Linear(org_dim, 4 * org_dim),
            self.activation_layer,
            nn.Dropout(p=dropout),
            nn.Linear(4 * org_dim, org_dim),
        ) for i in range(num_layers))

        self.lns = nn.ModuleList(nn.LayerNorm(org_dim) for i in range(num_layers))

    def forward(self, x):
        for i in range(self.num_layers):
            x = x + self.mlps[i](self.lns[i](x))
        return x


class PositionalEncoding(nn.Module):
    """
    Sin-cos position embedding
    LND - LND
    """

    def __init__(self, d_model, dropout=0., max_len=128):
        super(PositionalEncoding, self).__init__()

        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0).transpose(0, 1)  # [max-length, 1, d_model]
        pe = pe / (d_model ** 0.5)  #
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: LND
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class BitwiseHashing(nn.Module):
    """
    Bitwise hashing layer
    KND - NK
    """

    def __init__(self, org_dim, k_bits=32, ):
        super().__init__()
        self.k = k_bits
        self.fc_list = nn.ModuleList(nn.Linear(org_dim, 1) for _ in range(k_bits))

    def forward(self, x):
        # x: KND
        x = [self.fc_list[i](x[i, :, :]) for i in range(self.fc_list.__len__())]
        x = torch.stack(x)  # K,N,1
        x = x.permute(1, 0, 2)  # N,K,1
        x = torch.squeeze(x)  # N,K
        return torch.tanh(x)

class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)

class ModalityHash(nn.Module):
    def __init__(self, in_dim=2048, out_dim=64, n_head=8, batch_first=True, layernorm=True):
        super(ModalityHash, self).__init__()
        self.bit = out_dim
        self.atten = nn.MultiheadAttention(in_dim, num_heads=n_head, batch_first=batch_first)
        self.norm = LayerNorm(in_dim) if layernorm else nn.BatchNorm1d(in_dim)
        self.fc2 = nn.Linear(in_dim, out_dim)
        self.hash_func = nn.Tanh()
        self.in_dim = in_dim
    
    def freezen(self):
        for param in self.atten.parameters():
            param.requires_grad = False
        for param in self.fc2.parameters():
            param.requires_grad = False
        
    def quantization(self, code):
        return self.hash_func(code)
    
    def forward(self, data):
        data = data.mean(dim=0, keepdim=True)
        data = data.view(data.shape[1], 1, data.shape[2])
        embed = self.atten(data, data, data, need_weights=False)[0]
        embed = embed.squeeze()
        embed = self.norm(embed)
        embed = self.fc2(embed)
        code = self.hash_func(embed)
        return code

class HashingModel(nn.Module):
    """
    Hashing model
    """
    def __init__(self, clip_info=None, args=None):
        super().__init__()

        self.k_bits = k_bits = args.nb

        clip_embed_dim = clip_info['embed_dim']
        self.img_hash = ModalityHash(in_dim=clip_embed_dim, out_dim=k_bits, n_head=8, batch_first=True, layernorm=False)
        self.txt_hash = ModalityHash(in_dim=clip_embed_dim, out_dim=k_bits, n_head=8, batch_first=True, layernorm=True)
        self.img_cls = ClsMo(in_dim=k_bits, out_dim=args.nc)
        self.txt_cls = ClsMo(in_dim=k_bits, out_dim=args.nc)

    def forward(self, img_tokens, txt_tokens):
        output_dict = {}
        tokens_hash_i = self.img_hash(img_tokens)
        tokens_hash_t = self.txt_hash(txt_tokens)
        output_dict['img_hf'] = tokens_hash_i
        output_dict['txt_hf'] = tokens_hash_t
        img_cls = self.img_cls(tokens_hash_i)
        txt_cls = self.txt_cls(tokens_hash_t)
        output_dict['img_cls'] = img_cls
        output_dict['txt_cls'] = txt_cls

        return output_dict

class ClsMo(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(ClsMo, self).__init__()
        self.lay1 = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )
        self.lay2 = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )
        self.cls = nn.Sequential( 
            nn.Linear(1024, out_dim),
            #nn.Sigmoid()
        )
    def forward(self, x):
        x = self.lay1(x)
        x = self.lay2(x)
        x = self.cls(x)
        return x

class GAN(nn.Module):
    def __init__(self, args=None):
        super(GAN, self).__init__()
        self.args = args
        self.img2txt = TextDec(512, 512)
        self.txt2img = ImgDec(512, 512)
        self.img_md = ModalClassifier(512)
        self.txt_md = ModalClassifier(512)
    def forward(self, img, txt):
        img_vi_txt = self.img2txt(img)
        txt_vi_img = self.txt2img(txt)
        img_md_img = self.img_md(img)
        txt_md_img = self.img_md(txt_vi_img)
        txt_md_txt = self.txt_md(txt)
        img_md_txt = self.txt_md(img_vi_txt)
        out_dict = {
            'img_vi_txt': img_vi_txt,
            'txt_vi_img': txt_vi_img,
            'img_md_img': img_md_img,
            'txt_md_img': txt_md_img,
            'txt_md_txt': txt_md_txt,
            'img_md_txt': img_md_txt
        }
        return out_dict

class LabelNet(nn.Module):
    def __init__(self, args=None):
        super(LabelNet, self).__init__()
        self.fc1 = nn.Linear(args.nc, (args.nc+args.nb)//2)
        self.fc2 = nn.Linear((args.nc+args.nb)//2, args.nb)

    def forward(self, x):
        feat = F.relu(self.fc1(x))
        hid = self.fc2(feat)
        code = torch.tanh(hid)
        return code
class InfC(nn.Module):
    def __init__(self, args=None):
        super(InfC, self).__init__()
        self.args = args
        self.clip, clip_info = load_download_clip(self.args.cp)
        self.hash = HashingModel(clip_info=clip_info, args=args)

    def forward(self, image, text, key_padding_mask):
        img_tokens, _, img_cls = self.clip.encode_image(image)
        txt_tokens, _, new_key_padding_mask, txt_eos = self.clip.encode_text(text, key_padding_mask)
        output_dict = self.hash(img_tokens, txt_tokens)
        img_feat = img_tokens.mean(dim=0, keepdim=True).squeeze()
        txt_feat = txt_tokens.mean(dim=0, keepdim=True).squeeze()      
        
        return output_dict

