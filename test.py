"""
@describe:
@fileName: test.py
@time    : 2025/8/14 16:33
@author  : duke
"""
import argparse
import glob
import os
from tqdm import tqdm
import config
import matplotlib.pyplot as plt
import re
from torch.utils.data import DataLoader
import torch
from utils import IterDatasetFlat, IterDatasetOpcode, collate_fn, score, TOKEN_MAX

_ACC_PATTERN = re.compile(r'Acc: (\d+.\d+)')
_LOSS_PATTERN = re.compile(r'Loss: (\d+.\d+)')
_CONF_PATTERN = re.compile(r'Conf: (\d+.\d+)')
_F1_PATTERN = re.compile(r'F1: (\d+.\d+)')
_EPOCH_PATTERN = re.compile(r'Epoch (\d+)')

# mix of conda and pip
os.environ["KMP_DUPLICATE_LIB_OK"] = 'TRUE'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', '-d', type=str, required=True)
    parser.add_argument('--label_path', '-l', type=str, required=True)
    parser.add_argument('--model_dir', '-m', type=str, required=True)
    parser.add_argument('--batch_size', '-b', type=int, default=8)
    parser.add_argument('--num_workers', '-n', type=int, default=1)
    parser.add_argument('--epoch', '-e', type=int, default=100)

    args = parser.parse_args()

    with open(os.path.join(args.model_dir, 'train.log'), 'r') as f:
        for line in f:
            line = line.strip()
            if line == '':
                break

            name, val = line.split(': ')
            try:
                val = int(val)
            except ValueError:
                val = float(val)
            except Exception:
                raise

            setattr(config, name, val)

        acc_list = []
        loss_list = []
        for line in f:
            line = line.strip()
            if line == '':
                break

            match = re.search(_ACC_PATTERN, line)
            acc_list.append(float(match.group(1)))
            match = re.search(_LOSS_PATTERN, line)
            loss_list.append(float(match.group(1)))

        acc_list = acc_list[:args.epoch]
        loss_list = loss_list[:args.epoch]
        labels = range(1, len(loss_list) + 1)

        plt.figure(figsize=(16, 9))
        plt.plot(labels, loss_list)
        plt.xlim(0, labels[-1])
        plt.ylim(0, max(loss_list))
        plt.xticks(labels[::-5][::-1])
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.savefig(os.path.join(args.model_dir, 'loss.png'))
        plt.close()

        plt.figure(figsize=(16, 9))
        plt.plot(labels, acc_list)
        plt.xlim(0, labels[-1])
        plt.ylim(0, 1.0)
        plt.xticks(labels[::-5][::-1])
        plt.xlabel('Epoch')
        plt.ylabel('Acc')
        plt.get_current_fig_manager().window.showMaximized()
        plt.savefig(os.path.join(args.model_dir, 'train_acc.png'))
        plt.close()

    log_path = os.path.join(args.model_dir, 'test.log')
    acc_list = []
    conf_list = []
    f1_list = []
    epochs = []

    if os.path.exists(log_path):
        with open(log_path, 'r') as f:
            for line in f:
                acc_list.append(float(re.search(_ACC_PATTERN, line).group(1)))
                conf_list.append(float(re.search(_CONF_PATTERN, line).group(1)))
                f1_list.append(float(re.search(_F1_PATTERN, line).group(1)))
                epochs.append(int(re.search(_EPOCH_PATTERN, line).group(1)))

    else:
        # config already reloaded
        from model import MainNet

        opcode_only, pool, emb_dim, name = os.path.basename(args.model_dir).split('_')
        opcode_only = opcode_only == 'opcode'
        emb_dim = int(emb_dim[3:])

        dataset = IterDatasetOpcode(args.data_dir, args.label_path) \
            if opcode_only else IterDatasetFlat(args.data_dir, args.label_path)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_fn, num_workers=args.num_workers)
        total = len(os.listdir(args.data_dir))

        num_vocabs = TOKEN_MAX + 2
        model = MainNet(emb_dim, num_vocabs, pool=pool)
        model.to(device)
        model.eval()

        check_points = glob.glob(os.path.join(args.model_dir, '*.pth'))
        check_points.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))

        for check_point in check_points:
            check_point = torch.load(check_point, weights_only=True)
            epoch = check_point['epoch']
            model.load_state_dict(check_point['model_state_dict'])

            bar_1 = tqdm(dataloader, desc=f'Epoch {epoch}', total=total // args.batch_size + 1)
            total_logits = []
            total_labels = []
            with torch.no_grad():
                for data, attn_mask_func, attn_mask_insn, labels in bar_1:
                    data = data.to(device)
                    attn_mask_func = attn_mask_func.to(device)
                    attn_mask_insn = attn_mask_insn.to(device)
                    labels = labels.to(device)

                    logits = model(data, attn_mask_func, attn_mask_insn)  # [batch, num_classes]

                    total_logits.append(logits)
                    total_labels.append(labels)

            total_logits = torch.cat(total_logits, dim=0)
            total_labels = torch.cat(total_labels, dim=0)
            acc, conf, f1 = score(total_logits, total_labels)

            epochs.append(epoch)
            acc_list.append(acc)
            conf_list.append(conf)
            f1_list.append(f1)

            with open(log_path, 'a') as f:
                f.write(f'Epoch {epoch} | Acc: {acc:.4f} | Conf: {conf:.4f} | F1: {f1:.4f} \n')

            # bar_0.set_postfix(last_acc=acc, last_conf=conf, last_f1=f1)
            tqdm.write(f'Epoch {epoch} | Acc: {acc:.4f} | Conf: {conf:.4f} | F1: {f1:.4f}')

            if epoch == args.epoch:
                break

    plt.figure(figsize=(16, 9))
    plt.plot(epochs, acc_list, label='Acc')
    plt.plot(epochs, conf_list, label='Conf')
    plt.plot(epochs, f1_list, label='F1')
    plt.xlim(0, max(epochs))
    plt.ylim(0, 1.0)
    plt.xticks(range(0, max(epochs) + 1, 5))
    plt.xlabel('Epoch')
    # plt.ylabel('Acc, Conf, F1')
    plt.legend()
    plt.savefig(os.path.join(args.model_dir, 'acc_conf_f1.png'))
    plt.close()
