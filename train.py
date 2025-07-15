"""
@describe:
@fileName: train.py
@time    : 2025/7/15 17:38
@author  : duke
"""
import argparse
import os
from gensim.models import Word2Vec
from torch.utils.data import DataLoader
from model import Classifier
from utils import clip_pad_mask, IterDatasetFlat, TOKEN_MAX, get_latest_file_by_name
import torch
from torch import nn, optim
from tqdm import tqdm


def collate_fn(batch):
    data = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    padded_data, attn_mask_func, attn_mask_insn = clip_pad_mask(data)
    labels = torch.tensor(labels, dtype=torch.long)
    return padded_data, attn_mask_func, attn_mask_insn, labels


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', '-d', type=str, required=True)
    parser.add_argument('--label_path', '-l', type=str, required=True)
    parser.add_argument('--output_dir', '-o', type=str, required=True)
    parser.add_argument('--w2v_path', '-w', type=str, required=True)
    parser.add_argument('--batch_size', '-b', type=int, default=8)
    parser.add_argument('--num_workers', '-n', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--epoch', '-e', type=int, default=10)

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = 'cpu'

    dataset = IterDatasetFlat(args.data_dir, args.label_path)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_fn, num_workers=args.num_workers)

    w2v = Word2Vec.load('model/word2vec_64/10')
    emb_dim = w2v.vector_size
    wv = w2v.wv
    w2v = torch.zeros(TOKEN_MAX + 2, emb_dim)  # 0-TOKEN_MAX+1

    os.makedirs(args.output_dir, exist_ok=True)
    weight = get_latest_file_by_name(args.output_dir, pattern='*.pth')
    if weight:
        epoch = int(os.path.basename(weight).split('.')[0])
        model = Classifier(w2v=w2v, emb_dim=emb_dim)
        model.load_state_dict(torch.load(weight))
    else:
        epoch = 0
        keys = wv.index_to_key
        for key in keys:
            w2v[int(key)] = torch.from_numpy(wv[key].copy())
        model = Classifier(w2v=w2v, emb_dim=emb_dim)

    model = model.to(device)
    # model.train()

    # criterion & optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    for _ in range(args.epoch):
        model.train()

        epoch += 1
        total_loss = []
        total_acc = []

        bar = tqdm(dataloader, desc=f'Epoch {epoch}')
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
            acc = (torch.argmax(logits, dim=-1) == labels).float()
            total_acc.append(acc)
            bar.set_postfix(loss=loss.item(), acc=acc.mean().item())

        torch.save(model.state_dict(), os.path.join(args.output_dir, f"{epoch}.pth"))
        total_acc = torch.cat(total_acc, dim=0)
        with open('train.log', 'a') as f:
            f.write(
                f'Epoch {epoch} | Loss: {sum(total_loss) / len(total_loss):.4f} | Acc: {total_acc.mean().item():.4f}\n')
