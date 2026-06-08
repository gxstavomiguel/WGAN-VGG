# WGAN-VGG CT Denoising

Implementação da arquitetura WGAN-VGG para denoising de imagens de tomografia computadorizada (TC) de baixa dose, baseada no paper *Yang et al., IEEE TMI 2018* ([DOI: 10.1109/TMI.2018.2827462](https://doi.org/10.1109/TMI.2018.2827462)).

O modelo utiliza uma **WGAN** (Wasserstein GAN) com **perda perceptual VGG** para remover ruído de imagens TC de baixa dose, reconstruindo imagens com qualidade próxima à de dose total.

## Requisitos

- Python 3.8+
- PyTorch (com CUDA)
- torchvision
- numpy, h5py, opencv-python, scikit-image, matplotlib, tensorboardX

Instale com:

```bash
pip install torch torchvision numpy h5py opencv-python scikit-image matplotlib tensorboardX
```

## Treinamento

```bash
python train.py --batchSize 8 --epochs 100 --lr 1e-4
```

Principais argumentos:

| Argumento | Padrão | Descrição |
|-----------|--------|-----------|
| `--batchSize` | 8 | Tamanho do batch |
| `--epochs` | 100 | Número de épocas |
| `--lr` | 1e-4 | Taxa de aprendizado inicial |
| `--milestone` | 60 | Quando reduzir a learning rate |
| `--lambda_adv` | 1e-3 | Peso da perda adversarial |
| `--lambda_vgg` | 0.1 | Peso da perda perceptual VGG |
| `--patch_size` | 64 | Tamanho dos patches de treino |

O dataset de treino deve estar em `C:/dev/tcc/modelo-red-cnn/RED-CNN/npy_img/` no formato `*_input.npy` (baixa dose) e `*_target.npy` (dose total). O paciente `L299` é reservado para validação; os demais são usados para treino.

## Teste

```bash
python test.py --logdir logs --test_patient L299
```

Principais argumentos:

| Argumento | Padrão | Descrição |
|-----------|--------|-----------|
| `--logdir` | logs | Diretório com o checkpoint `net.pth` |
| `--test_patient` | L299 | Paciente a ser testado |
| `--output_dir` | results | Diretório de saída das imagens |
| `--data_path` | (vide código) | Caminho dos dados .npy |

O script gera figuras comparativas (baixa dose / reconstruído / dose total) e exibe métricas PSNR, SSIM e RMSE.
