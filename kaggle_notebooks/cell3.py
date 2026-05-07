import os, json as _json, time, glob, re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score, confusion_matrix

device = torch.device('cpu'); gpu_name = 'cpu'
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    cap = sum(c*10**i for i,c in enumerate(reversed(torch.cuda.get_device_capability(0))))
    if cap >= 70:
        device = torch.device('cuda')
print(f'[v6] Device={device}, GPU={gpu_name}')

# locate SEN12FLOOD root by S1list.json+S2list.json sentinel
SEN12_ROOT = None
for d_path, dirs, files in os.walk('/kaggle/input', topdown=True):
    if 'S1list.json' in files and 'S2list.json' in files:
        SEN12_ROOT = d_path; break
print(f'[v6] SEN12_ROOT = {SEN12_ROOT}')
