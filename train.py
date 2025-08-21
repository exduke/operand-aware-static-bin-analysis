"""
@describe:
@fileName: train.py
@time    : 2025/7/15 17:38
@author  : duke
"""
import argparse
import os
import time

from gensim.models import Word2Vec
from torch.utils.data import DataLoader
from model import MainNet
from utils import IterDatasetFlat, IterDatasetOpcode, TOKEN_MAX, get_latest_file_by_name, score, collate_fn
import torch
from torch import nn, optim
from torch.optim import lr_scheduler
from tqdm import tqdm
from config import *
import config
import hashlib

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', '-d', type=str, required=True)
    parser.add_argument('--label_path', '-l', type=str, required=True)
    parser.add_argument('--output_dir', '-o', type=str, required=True)
    parser.add_argument('--w2v_path', '-w', type=str, required=True)
    parser.add_argument('--batch_size', '-b', type=int, default=8)
    parser.add_argument('--num_workers', '-n', type=int, default=1)
    parser.add_argument('--epoch', '-e', type=int, default=100)
    parser.add_argument('--opcode_only', action='store_true')
    parser.add_argument('--pool', '-p', type=str, default='attn')
    # parser.add_argument('--detailed_bar', action='store_true')
    parser.add_argument('--test', '-t', action='store_true')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = 'cpu'

    data_dir_train = os.path.join(args.data_dir, 'train')
    dataset_train = IterDatasetOpcode(data_dir_train, args.label_path) \
        if args.opcode_only else IterDatasetFlat(data_dir_train, args.label_path)
    dataloader_train = DataLoader(dataset_train, batch_size=args.batch_size, collate_fn=collate_fn,
                                  num_workers=args.num_workers)
    total_train = len(os.listdir(data_dir_train))

    if args.test:
        data_dir_test = os.path.join(args.data_dir, 'test')
        dataset_test = IterDatasetOpcode(data_dir_test, args.label_path) \
            if args.opcode_only else IterDatasetFlat(data_dir_test, args.label_path)
        dataloader_test = DataLoader(dataset_test, batch_size=args.batch_size, collate_fn=collate_fn,
                                     num_workers=args.num_workers)
        total_test = len(os.listdir(data_dir_test))

    w2v = Word2Vec.load(args.w2v_path)
    emb_dim = w2v.vector_size
    num_vocabs = TOKEN_MAX + 2  # 0-TOKEN_MAX+1

    output_dir = ''.join([str(getattr(config, name)) for name in dir(config) if not name.startswith('__')])
    output_dir = hashlib.md5(output_dir.encode('utf-8')).hexdigest()[:8]
    output_dir = os.path.join(args.output_dir,
                              f'{'opcode' if args.opcode_only else 'insn'}_{args.pool}_emb{emb_dim}_{output_dir}')
    os.makedirs(output_dir, exist_ok=True)

    # log
    log_path_train = os.path.join(output_dir, 'train.log')
    if not os.path.exists(log_path_train):
        with open(log_path_train, 'w') as f:
            for name in dir(config):
                if name.startswith('__'):
                    continue
                f.write(f'{name}: {getattr(config, name)}\n')
            f.write('\n')
    if args.test:
        log_path_test = os.path.join(output_dir, 'test.log')

    # model
    check_point = get_latest_file_by_name(output_dir, pattern='*.pth')
    if check_point:
        check_point = torch.load(check_point, weights_only=True)
        epoch = check_point['epoch']
        model = MainNet(emb_dim, num_vocabs, pool=args.pool)
        model.load_state_dict(check_point['model_state_dict'])
    else:
        epoch = 0
        wv = w2v.wv
        w2v = torch.zeros(num_vocabs, emb_dim)
        keys = wv.index_to_key
        for key in keys:
            w2v[int(key)] = torch.from_numpy(wv[key].copy())
        model = MainNet(emb_dim, num_vocabs, pretrained_w2v=w2v, pool=args.pool)

    model = model.to(device)

    # criterion & optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=OPTIMIZER_LR)
    scheduler = lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=OPTIMIZER_SCHEDULER_FACTOR,
        patience=OPTIMIZER_SCHEDULER_PATIENCE,
    )
    if check_point is not None:
        optimizer.load_state_dict(check_point['optimizer_state_dict'])
        scheduler.load_state_dict(check_point['scheduler_state_dict'])

    # Debug
    # torch.autograd.set_detect_anomaly(True)

    for _ in range(args.epoch):
        model.train()

        epoch += 1
        total_loss = []
        total_logits = []
        total_labels = []

        bar = tqdm(dataloader_train, desc=f'Epoch {epoch} Train', total=total_train // args.batch_size + 1)
        for data, attn_mask_func, attn_mask_insn, labels in bar:
            data = data.to(device)
            attn_mask_func = attn_mask_func.to(device)
            attn_mask_insn = attn_mask_insn.to(device)
            labels = labels.to(device)

            # === forward ===
            logits = model(data, attn_mask_func, attn_mask_insn)  # [batch, num_classes]
            loss = criterion(logits, labels)

            # === backward ===
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # === log ===
            total_loss.append(loss.item())
            total_logits.append(logits)
            total_labels.append(labels)

            # if args.detailed_bar:  # bad IF-JUDGMENT, causing waste
            #     loss = sum(total_loss) / len(total_loss)
            #     acc, conf, f1 = score(torch.cat(total_logits, dim=0), torch.cat(total_labels, dim=0))
            #     bar.set_postfix(loss=loss, acc=acc, conf=conf, f1=f1)

        total_logits = torch.cat(total_logits, dim=0)
        total_labels = torch.cat(total_labels, dim=0)
        acc, conf, f1 = score(total_logits, total_labels)
        loss = sum(total_loss) / len(total_loss)

        scheduler.step(acc)
        # lr = scheduler.get_last_lr()
        lr = optimizer.param_groups[0]['lr']

        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'epoch': epoch,
        }, os.path.join(output_dir, f"{epoch}.pth"))

        with open(log_path_train, 'a') as f:
            f.write(
                f'Epoch {epoch} | Loss: {loss:.4f} | Acc: {acc:.4f} | Conf: {conf:.4f} | F1: {f1:.4f} | Lr: {lr:.2e} \n')

        tqdm.write(
            f'Epoch {epoch} | Loss: {loss:.4f} | Acc: {acc:.4f} | Conf: {conf:.4f} | F1: {f1:.4f} | Lr: {lr:.2e}')

        time.sleep(1)

        if args.test:
            model.eval()
            bar = tqdm(dataloader_test, desc=f'Epoch {epoch} Test', total=total_test // args.batch_size + 1)
            with torch.no_grad():
                total_logits = []
                total_labels = []
                for data, attn_mask_func, attn_mask_insn, labels in bar:
                    data = data.to(device)
                    attn_mask_func = attn_mask_func.to(device)
                    attn_mask_insn = attn_mask_insn.to(device)
                    labels = labels.to(device)

                    # === forward ===
                    logits = model(data, attn_mask_func, attn_mask_insn)  # [batch, num_classes]

                    # === log ===
                    total_logits.append(logits)
                    total_labels.append(labels)

                total_logits = torch.cat(total_logits, dim=0)
                total_labels = torch.cat(total_labels, dim=0)
                acc, conf, f1 = score(total_logits, total_labels)
                with open(log_path_test, 'a') as f:
                    f.write(
                        f'Epoch {epoch} | Acc: {acc:.4f} | Conf: {conf:.4f} | F1: {f1:.4f} \n')

                tqdm.write(
                    f'Epoch {epoch} | Acc: {acc:.4f} | Conf: {conf:.4f} | F1: {f1:.4f} ')

                time.sleep(1)

