import argparse
import os
import random
import warnings
import numpy as np
import torch
from run import Run

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='fakesv', help='fakett/fakesv')
parser.add_argument('--mode', default='train', help='train/inference_test')
parser.add_argument('--epoches', type=int, default=30)
parser.add_argument('--batch_size', type = int, default=128)
parser.add_argument('--early_stop', type=int, default=5)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--gpu', default='2')
parser.add_argument('--lr', default=1e-3, type=float)
parser.add_argument('--alpha', default=0.1,type=float)
parser.add_argument('--beta', default=2.0,type=float)
parser.add_argument('--use_framework', type=int, default=1, help='1: use EMOE framework loss, 0: use original loss')
parser.add_argument('--fw_use_balance', type=int, default=1, help='1: use balance loss, 0: ablate balance loss')
parser.add_argument('--fw_use_ud', type=int, default=1, help='1: use unimodal distillation loss, 0: ablate it')
parser.add_argument('--fw_use_uni', type=int, default=1, help='1: include unimodal task loss, 0: only multimodal loss')
parser.add_argument('--fusion_method', type=str, default='sum', choices=['sum', 'concat'], help='fusion strategy for framework (sum/concat)')
parser.add_argument('--router_temperature', type=float, default=0.1, help='temperature for router softmax')
parser.add_argument('--inference_ckp', help='input path of inference checkpoint when mode is inference')
parser.add_argument('--path_ckp', default= './checkpoints/')
parser.add_argument('--path_tb', default= './tensorboard/')
args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
os.environ['CUDA_LAUNCH_BLOCKING']='1'
seed = args.seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

print (args)

config={
    'dataset':args.dataset,
    'mode':args.mode,
    'epoches':args.epoches,
    'batch_size':args.batch_size,
    'early_stop':args.early_stop,
    'device':args.gpu,
    'lr':args.lr,
    'alpha':args.alpha,
    'beta':args.beta,
    'use_framework': bool(args.use_framework),
    'fw_use_balance': bool(args.fw_use_balance),
    'fw_use_ud': bool(args.fw_use_ud),
    'fw_use_uni': bool(args.fw_use_uni),
    'fusion_method': args.fusion_method,
    'router_temperature': args.router_temperature,
    'inference_ckp':args.inference_ckp,
    'path_ckp':args.path_ckp,
    'path_tb':args.path_tb
}

if __name__ == '__main__':
    Run(config = config
        ).main()