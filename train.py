"""
Treinamento WGAN-VGG para denoising de TC de baixa dose.
Baseado em: SSinyu/WGAN-VGG (https://github.com/SSinyu/WGAN-VGG)
Paper: Yang et al., IEEE TMI 2018. DOI: 10.1109/TMI.2018.2827462
"""

#wgan
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from models import Generator, Discriminator, VGGFeatureExtractor
from dataset import Dataset
from utils import batch_PSNR

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

parser = argparse.ArgumentParser(description="WGAN-VGG CT Denoising")
parser.add_argument("--batchSize",   type=int,   default=8,    help="Training batch size")
parser.add_argument("--epochs",      type=int,   default=100,    help="Number of training epochs")
parser.add_argument("--milestone",   type=int,   default=60,    help="When to decay learning rate")
parser.add_argument("--lr",          type=float, default=1e-4,  help="Initial learning rate")
parser.add_argument("--lambda_adv",  type=float, default=1e-3,  help="Adversarial loss weight")
parser.add_argument("--lambda_vgg",  type=float, default=0.1,   help="Perceptual loss weight")
parser.add_argument("--n_critic",    type=int,   default=5,     help="Discriminator steps per generator step")
parser.add_argument("--clip_value",  type=float, default=0.01,  help="WGAN weight clipping")
parser.add_argument("--outf",        type=str,   default="logs", help="Path of log files")
parser.add_argument("--patch_size",  type=int,   default=64,    help="Patch size used in Dataset")
opt = parser.parse_args()


def main():
    print('Loading dataset ...\n')
    dataset_train = Dataset(train=True)
    dataset_val   = Dataset(train=False)
    loader_train  = DataLoader(dataset=dataset_train, num_workers=6, pin_memory=True,
                               batch_size=opt.batchSize, shuffle=True)
    print("# of training samples: %d\n" % len(dataset_train))

    # Modelos
    G = nn.DataParallel(Generator(channels=1)).cuda()
    D = nn.DataParallel(Discriminator(channels=1, patch_size=opt.patch_size)).cuda()
    vgg = VGGFeatureExtractor().cuda()

    criterion_mse = nn.MSELoss(reduction='mean').cuda()

    opt_G = optim.RMSprop(G.parameters(), lr=opt.lr)
    opt_D = optim.RMSprop(D.parameters(), lr=opt.lr)

    os.makedirs(opt.outf, exist_ok=True)
    writer = SummaryWriter(opt.outf)
    step = 0

    for epoch in range(opt.epochs):
        current_lr = opt.lr if epoch < opt.milestone else opt.lr / 10.
        for pg in opt_G.param_groups: pg["lr"] = current_lr
        for pg in opt_D.param_groups: pg["lr"] = current_lr
        print('learning rate %f' % current_lr)

        for i, data in enumerate(loader_train, 0):
            imgn, img_clean = data
            imgn = imgn.cuda(non_blocking=True)
            img_clean = img_clean.cuda(non_blocking=True)

            # ── Treina Discriminador (n_critic vezes) ──────────────────────
            for _ in range(opt.n_critic):
                opt_D.zero_grad()
                fake = G(imgn).detach()
                loss_D = -torch.mean(D(img_clean)) + torch.mean(D(fake))
                loss_D.backward()
                opt_D.step()
                # Weight clipping (WGAN)
                for p in D.parameters():
                    p.data.clamp_(-opt.clip_value, opt.clip_value)

            # ── Treina Generator ───────────────────────────────────────────
            opt_G.zero_grad()
            fake = G(imgn)

            loss_mse  = criterion_mse(fake, img_clean)
            loss_adv  = -torch.mean(D(fake))
            loss_perc = criterion_mse(vgg(fake), vgg(img_clean))
            loss_G    = loss_mse + opt.lambda_adv * loss_adv + opt.lambda_vgg * loss_perc
            loss_G.backward()
            opt_G.step()

            # Métricas
            G.eval()
            with torch.no_grad():
                out_eval = torch.clamp(G(imgn), 0., 1.)
            psnr_train = batch_PSNR(out_eval, img_clean, 1.)
            G.train()

            print("[epoch %d][%d/%d] loss_G: %.4f loss_D: %.4f PSNR: %.4f" %
                  (epoch+1, i+1, len(loader_train), loss_G.item(), loss_D.item(), psnr_train))

            if step % 10 == 0:
                writer.add_scalar('loss_G',            loss_G.item(),    step)
                writer.add_scalar('loss_D',            loss_D.item(),    step)
                writer.add_scalar('PSNR on training data', psnr_train,   step)
            step += 1

        # ── Validação ──────────────────────────────────────────────────────
        G.eval()
        psnr_val = 0
        for k in range(len(dataset_val)):
            imgn_val, img_val = dataset_val[k]
            imgn_val = torch.unsqueeze(imgn_val, 0).cuda()
            img_val  = torch.unsqueeze(img_val,  0).cuda()
            with torch.no_grad():
                out_val = torch.clamp(G(imgn_val), 0., 1.)
            psnr_val += batch_PSNR(out_val, img_val, 1.)
        psnr_val /= len(dataset_val)
        print("\n[epoch %d] PSNR_val: %.4f\n" % (epoch+1, psnr_val))
        writer.add_scalar('PSNR on validation data', psnr_val, epoch)

        # Salva apenas o Generator (usado no teste)
        torch.save(G.state_dict(), os.path.join(opt.outf, 'net.pth'))


if __name__ == "__main__":
    main()
