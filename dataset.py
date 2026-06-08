#wgan
import os
import os.path
import numpy as np
import random
import h5py
import torch
import cv2
import glob
import torch.utils.data as udata
from utils import data_augmentation

def normalize(data):
    return data/255.

def Im2Patch(img, win, stride=1):
    k = 0
    endc = img.shape[0]
    endw = img.shape[1]
    endh = img.shape[2]
    patch = img[:, 0:endw-win+0+1:stride, 0:endh-win+0+1:stride]
    TotalPatNum = patch.shape[1] * patch.shape[2]
    Y = np.zeros([endc, win*win,TotalPatNum], np.float32)
    for i in range(win):
        for j in range(win):
            patch = img[:,i:endw-win+i+1:stride,j:endh-win+j+1:stride]
            Y[:,k,:] = np.array(patch[:]).reshape(endc, TotalPatNum)
            k = k + 1
    return Y.reshape([endc, win, win, TotalPatNum])

def prepare_data(data_path, patch_size, stride, aug_times=1):
    # train
    print('process training data')
    scales = [1, 0.9, 0.8, 0.7]
    files = glob.glob(os.path.join(data_path, 'train', '*.png'))
    files.sort()
    h5f = h5py.File('train.h5', 'w')
    train_num = 0
    for i in range(len(files)):
        img = cv2.imread(files[i])
        h, w, c = img.shape
        for k in range(len(scales)):
            Img = cv2.resize(img, (int(h*scales[k]), int(w*scales[k])), interpolation=cv2.INTER_CUBIC)
            Img = np.expand_dims(Img[:,:,0].copy(), 0)
            Img = np.float32(normalize(Img))
            patches = Im2Patch(Img, win=patch_size, stride=stride)
            print("file: %s scale %.1f # samples: %d" % (files[i], scales[k], patches.shape[3]*aug_times))
            for n in range(patches.shape[3]):
                data = patches[:,:,:,n].copy()
                h5f.create_dataset(str(train_num), data=data)
                train_num += 1
                for m in range(aug_times-1):
                    data_aug = data_augmentation(data, np.random.randint(1,8))
                    h5f.create_dataset(str(train_num)+"_aug_%d" % (m+1), data=data_aug)
                    train_num += 1
    h5f.close()
    # val
    print('\nprocess validation data')
    files.clear()
    files = glob.glob(os.path.join(data_path, 'Set12', '*.png'))
    files.sort()
    h5f = h5py.File('val.h5', 'w')
    val_num = 0
    for i in range(len(files)):
        print("file: %s" % files[i])
        img = cv2.imread(files[i])
        img = np.expand_dims(img[:,:,0], 0)
        img = np.float32(normalize(img))
        h5f.create_dataset(str(val_num), data=img)
        val_num += 1
    h5f.close()
    print('training set, # samples %d\n' % train_num)
    print('val set, # samples %d\n' % val_num)

class Dataset(udata.Dataset):
    def __init__(self, train=True, data_path='C:/dev/tcc/modelo-red-cnn/RED-CNN/npy_img/', test_patient='L299', patch_size=64):
        super(Dataset, self).__init__()
        self.patch_size = patch_size
        self.train = train
        all_inputs  = sorted(glob.glob(os.path.join(data_path, '*_input.npy')))
        all_targets = sorted(glob.glob(os.path.join(data_path, '*_target.npy')))
        if train:
            self.inputs  = [f for f in all_inputs  if test_patient not in f]
            self.targets = [f for f in all_targets if test_patient not in f]
        else:
            self.inputs  = [f for f in all_inputs  if test_patient in f]
            self.targets = [f for f in all_targets if test_patient in f]

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        inp = np.load(self.inputs[index]).astype(np.float32)
        tar = np.load(self.targets[index]).astype(np.float32)

        # Os .npy já foram normalizados para [0,1] pelo prep.py
        # Apenas garantir o range correto
        inp = np.clip(inp, 0., 1.)
        tar = np.clip(tar, 0., 1.)

        if self.train:
            h, w = inp.shape
            i = random.randint(0, h - self.patch_size)
            j = random.randint(0, w - self.patch_size)
            inp = inp[i:i + self.patch_size, j:j + self.patch_size]
            tar = tar[i:i + self.patch_size, j:j + self.patch_size]

        inp = np.expand_dims(inp, 0)
        tar = np.expand_dims(tar, 0)
        return torch.from_numpy(inp), torch.from_numpy(tar)