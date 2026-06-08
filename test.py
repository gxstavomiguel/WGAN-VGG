import os
import time
import argparse
import glob
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from models import Generator

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

parser = argparse.ArgumentParser(description="WGAN-VGG_Test")
parser.add_argument("--logdir",        type=str,   default="logs")
parser.add_argument("--data_path",     type=str,   default='C:/dev/tcc/modelo-red-cnn/RED-CNN/npy_img/')
parser.add_argument("--test_patient",  type=str,   default='L299')
parser.add_argument("--output_dir",    type=str,   default='results')
# Parâmetros de normalização/truncamento — idênticos ao prep.py e ao RED-CNN
parser.add_argument("--norm_range_min", type=float, default=-1024.0)
parser.add_argument("--norm_range_max", type=float, default=3072.0)
parser.add_argument("--trunc_min",      type=float, default=-160.0)
parser.add_argument("--trunc_max",      type=float, default=240.0)
opt = parser.parse_args()

NORM_MIN  = opt.norm_range_min
NORM_MAX  = opt.norm_range_max
TRUNC_MIN = opt.trunc_min
TRUNC_MAX = opt.trunc_max

def denormalize(image):
    """Reverte a normalização do prep.py: [0,1] → HU"""
    return image * (NORM_MAX - NORM_MIN) + NORM_MIN

def trunc(mat):
    """Trunca para a janela clínica de tecidos moles, igual ao RED-CNN"""
    return np.clip(mat, TRUNC_MIN, TRUNC_MAX)

def main():
    os.makedirs(opt.output_dir, exist_ok=True)

    print('Loading model ...\n')
    net = Generator(channels=1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = nn.DataParallel(net, device_ids=[0]).to(device)
    model.load_state_dict(torch.load(os.path.join(opt.logdir, 'net.pth'), map_location=device))
    model.eval()

    all_inputs  = sorted(glob.glob(os.path.join(opt.data_path, '*_input.npy')))
    all_targets = sorted(glob.glob(os.path.join(opt.data_path, '*_target.npy')))
    test_inputs  = [f for f in all_inputs  if opt.test_patient in f]
    test_targets = [f for f in all_targets if opt.test_patient in f]
    print(f'Found {len(test_inputs)} test slices for patient {opt.test_patient}\n')

    psnr_input_list  = []
    psnr_output_list = []
    ssim_input_list  = []
    ssim_output_list = []
    rmse_input_list  = []
    rmse_output_list = []

    # data_range no espaço HU truncado — igual ao RED-CNN (400.0)
    data_range = TRUNC_MAX - TRUNC_MIN

    total_start = time.time()

    for i, (inp_path, tar_path) in enumerate(zip(test_inputs, test_targets)):
        slice_start = time.time()

        inp = np.load(inp_path).astype(np.float32)
        tar = np.load(tar_path).astype(np.float32)

        inp_norm = np.clip(inp, 0., 1.)
        tar_norm = np.clip(tar, 0., 1.)

        inp_tensor = torch.from_numpy(inp_norm).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            out_tensor = torch.clamp(model(inp_tensor), 0., 1.)

        out_norm = out_tensor.squeeze().cpu().numpy()

        # Desnormaliza e trunca para espaço HU — igual ao RED-CNN
        inp_hu  = trunc(denormalize(inp_norm))
        tar_hu  = trunc(denormalize(tar_norm))
        out_hu  = trunc(denormalize(out_norm))

        psnr_in  = compare_psnr(tar_hu, inp_hu, data_range=data_range)
        psnr_out = compare_psnr(tar_hu, out_hu,  data_range=data_range)
        ssim_in  = compare_ssim(tar_hu, inp_hu,  data_range=data_range)
        ssim_out = compare_ssim(tar_hu, out_hu,  data_range=data_range)
        rmse_in  = np.sqrt(np.mean((tar_hu - inp_hu) ** 2))
        rmse_out = np.sqrt(np.mean((tar_hu - out_hu) ** 2))

        psnr_input_list.append(psnr_in)
        psnr_output_list.append(psnr_out)
        ssim_input_list.append(ssim_in)
        ssim_output_list.append(ssim_out)
        rmse_input_list.append(rmse_in)
        rmse_output_list.append(rmse_out)

        slice_time = time.time() - slice_start
        print(f"Slice {i+1:03d}/{len(test_inputs)} | "
              f"PSNR in: {psnr_in:.4f} out: {psnr_out:.4f} | "
              f"SSIM in: {ssim_in:.4f} out: {ssim_out:.4f} | "
              f"RMSE in: {rmse_in:.4f} out: {rmse_out:.4f} | "
              f"Time: {slice_time:.2f}s")

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(inp_hu, cmap='gray', vmin=TRUNC_MIN, vmax=TRUNC_MAX)
        axes[0].set_title(f'Low Dose (Input)\nPSNR: {psnr_in:.4f} | SSIM: {ssim_in:.4f}\nRMSE: {rmse_in:.4f}')
        axes[0].axis('off')
        axes[1].imshow(out_hu, cmap='gray', vmin=TRUNC_MIN, vmax=TRUNC_MAX)
        axes[1].set_title(f'Reconstructed (WGAN-VGG)\nPSNR: {psnr_out:.4f} | SSIM: {ssim_out:.4f}\nRMSE: {rmse_out:.4f}')
        axes[1].axis('off')
        axes[2].imshow(tar_hu, cmap='gray', vmin=TRUNC_MIN, vmax=TRUNC_MAX)
        axes[2].set_title('Full Dose (Target)')
        axes[2].axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(opt.output_dir, f'slice_{i+1:03d}.png'), dpi=150)
        plt.close()

    total_time = time.time() - total_start

    print(f'\n=== Results for patient {opt.test_patient} ===')
    print(f'Average PSNR  | Input: {np.mean(psnr_input_list):.4f}  Reconstructed: {np.mean(psnr_output_list):.4f}')
    print(f'Average SSIM  | Input: {np.mean(ssim_input_list):.4f}  Reconstructed: {np.mean(ssim_output_list):.4f}')
    print(f'Average RMSE  | Input: {np.mean(rmse_input_list):.4f}  Reconstructed: {np.mean(rmse_output_list):.4f}')
    print(f'\nTotal processing time : {total_time:.2f}s')
    print(f'Average time per slice: {total_time/len(test_inputs):.2f}s')
    print(f'Images saved to: {opt.output_dir}/')

if __name__ == "__main__":
    main()