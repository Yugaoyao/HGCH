import argparse

parser = argparse.ArgumentParser()

parser.add_argument('-hlr',     help='hash net learning rate',      default=0.002,                                  type=float  )
parser.add_argument('-clr',     help='clip net learning rate',      default=0.00001,                                type=float  )
parser.add_argument('-glr',     help='gcn net learning rate',       default=0.05,                                   type=float  )
parser.add_argument('-wd',      help='optimizer\'s weight decay',   default=0.00001,                                type=float  )
parser.add_argument('-bs',      help='batch size',                  default=256,                                    type=int    )
parser.add_argument('-ep',      help='number of epochs',            default=100,                                    type=int    )
parser.add_argument('-se',      help='save epoch step',             default=5,                                      type=int    )
parser.add_argument('-ve',      help='valid epoch step',            default=5,                                      type=int    )
parser.add_argument('-nw',      help='number of workers',           default=4,                                      type=int    )
parser.add_argument('-dn',      help='dataset name',                default='mirflickr',                            type=str    )
parser.add_argument('-pt',      help='partial label type',          default='binomial',                             type=str    )
parser.add_argument('-nb',      help='number of bit size',          default=64,                                     type=int    )
parser.add_argument('-nc',      help='number of classes',           default=24,                                     type=int    )
parser.add_argument('-pr',      help='partial ratio' ,              default=0.1,                                    type=float  )
parser.add_argument('-p',       help='weight of node self' ,        default=0.6,                                    type=float  )
parser.add_argument('-tau',     help='threshold of disambiguation', default=0.05,                                   type=float  )
parser.add_argument('-qn',      help='query number' ,               default=2000,                                   type=int    )
parser.add_argument('-tn',      help='train number' ,               default=10000,                                  type=int    )
parser.add_argument('-sd',      help='random seed' ,                default=1,                                      type=int    )
parser.add_argument('-lg',      help='log id',                      default='',                                     type=str    )
parser.add_argument('-dp',      help='data path',                   default='', type=str    )
parser.add_argument('-cp',      help='clip path',                   default='./nets/clips/ViT-B-32.pt',             type=str    )
parser.add_argument('-sp',      help='save path',                   default='',                    type=str    )
parser.add_argument('-alpha',   help='weight HF',                   default=0.7,                                   type=float  )
parser.add_argument('-gamma',   help='weight HS',                   default=0.7,                                   type=float  )


args = parser.parse_args()

import datetime
_time = datetime.datetime.now().strftime('%Y-%m-%d_%H:%M')
if args.lg == '': args.lg = _time

import torch
import numpy as np
torch.random.manual_seed(seed=args.sd)
np.random.seed(seed=args.sd)
torch.autograd.set_detect_anomaly(True)

import warnings 
warnings.filterwarnings("ignore", category=UserWarning)

if args.dn == "nuswide":
    args.qn, args.tn, args.nc = 2100, 10500, 21
elif args.dn == "mscoco":
    args.qn, args.tn, args.nc = 5000, 10000, 80