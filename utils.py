"""
@describe:
@fileName: utils.py
@time    : 2025/6/30 3:03
@author  : duke
"""
import os
import pickle
import random
import signal
from capstone import x86_const
import glob
import torch
from torch.utils.data import IterableDataset
import csv
from config import *

'''
X86_INS_: 0-1524, X86_OP_: 0-3, X86_OP_INVALID: 0, X86_OP_IMM: 2, X86_OP_MEM: 3
x86_REG_: 0-246, X86_REG_INVALID: 0

op token offset 1524, reg token offset 1524+3=1527
'''
# TOKEN_OFFSET_OP = sum(1 for x in dir(x86_const) if x.startswith('X86_INS_'))
TOKEN_OFFSET_OP = max(getattr(x86_const, name) for name in dir(x86_const) if name.startswith('X86_INS_'))
TOKEN_OFFSET_REG = TOKEN_OFFSET_OP + max(
    getattr(x86_const, name) for name in dir(x86_const) if name.startswith('X86_OP_'))
TOKEN_MAX = TOKEN_OFFSET_REG + max(getattr(x86_const, name) for name in dir(x86_const) if name.startswith('X86_REG_'))


# class DelayKeyboardInterrupt:
#     def __init__(self):
#         self.interrupted = False
#         self.signal_received = None
#         self.old_handler = None
#
#     def _handler(self, sig, frame):
#         self.interrupted = True
#         self.signal_received = (sig, frame)
#
#     def __enter__(self):
#         self.interrupted = False
#         self.signal_received = None
#         self.old_handler = signal.getsignal(signal.SIGINT)
#         signal.signal(signal.SIGINT, self._handler)
#         return self
#
#     def __exit__(self, exc_type, exc_value, traceback):
#         signal.signal(signal.SIGINT, self.old_handler)
#         if self.interrupted:
#             self.old_handler(*self.signal_received)


class DelayKeyboardInterrupt:
    def __init__(self):
        signal.signal(signal.SIGINT, self._handler)
        self.interrupted = False

    def _handler(self, sig, frame):
        self.interrupted = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback_):
        if self.interrupted:
            exit(130)


class IterSentence:
    def __init__(self, data_path):
        self.data_path = data_path

    # multi-threads unsafe
    def __iter__(self):
        with os.scandir(self.data_path) as dir_entries:
            for dir_entry in dir_entries:
                with os.scandir(dir_entry.path) as file_entries:
                    for file_entry in file_entries:
                        with open(file_entry.path, 'rb') as f:
                            sentence = pickle.load(f)
                        yield sentence


class IterSentenceFlat:
    def __init__(self, iterable):
        self.iterable = iterable

    def __iter__(self):
        for sentence in self.iterable:
            flat_sentence = []
            for insn in sentence:
                flat_sentence.extend(insn)
                flat_sentence.append(0)
            yield flat_sentence


class IterSentenceStr:
    def __init__(self, iterable):
        self.iterable = iterable

    def __iter__(self):
        for sentence in self.iterable:
            yield list(map(str, sentence))
            # yield [str(word) for word in sentence]


class IterSentenceOpcode:
    def __init__(self, iterable):
        self.iterable = iterable

    def __iter__(self):
        for sentence in self.iterable:
            yield [insn[0] for insn in sentence]


class IterSentencePickleable:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.dir_list = os.listdir(self.data_path)
        self.file_list = []
        self.current_dir = ''
        self.current_file = ''

    def __iter__(self):
        return self

    def __next__(self):
        self._next_file()
        with open(self.current_file, 'rb') as f:
            sentence = pickle.load(f)
        return sentence

    def _next_dir(self):
        try:
            self.current_dir = os.path.join(self.data_path, self.dir_list.pop())
        except IndexError:
            raise StopIteration from None
        except Exception:
            raise
        self.file_list = os.listdir(self.current_dir)

    def _next_file(self):
        try:
            self.current_file = os.path.join(self.current_dir, self.file_list.pop())
        except IndexError:
            self._next_dir()
            self._next_file()
        except Exception:
            raise


def x86_const_num2name(num: int, group: str):
    """
    :param group: INS, REG, OP excepted
    """
    for name in dir(x86_const):
        if name.startswith(f'X86_{group.upper()}_'):
            if getattr(x86_const, name) == num:
                return name
    return None


def x86_token_id2name(id):
    id = int(id)
    if id == 0:
        return 'TOKEN_NOP'
    if id <= TOKEN_OFFSET_OP:
        return x86_const_num2name(id, 'INS')
    if id <= TOKEN_OFFSET_REG:
        return x86_const_num2name(id - TOKEN_OFFSET_OP, 'OP')
    if id <= TOKEN_MAX:
        return x86_const_num2name(id - TOKEN_OFFSET_REG, 'REG')
    return None


def get_latest_file_by_time(dir_path, pattern='*'):
    files = glob.glob(os.path.join(dir_path, pattern))
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def get_latest_file_by_name(dir_path, pattern='*'):
    """
    :return:
        str: full path
    """
    files = glob.glob(os.path.join(dir_path, pattern))
    if not files:
        return None
    return max(files, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))


def clip_pad_mask(batch_data, pad_token=-1):
    """
    batch_data: list of batch samples
        [[[insn_id,...], [...]], [[...], ...], ...]

    :return:
        padded_insn_tensor: [batch_size, max_func_num, max_insn_len]
        attn_mask_func: [batch_size, max_func_num]，0 for padding, 1 for valid
        attn_mask_insn: [batch_size, max_func_num, max_insn_len]，0 for padding, 1 for valid
    """
    batch_size = len(batch_data)
    func_nums = [len(func_list) for func_list in batch_data]
    max_func_num = max(func_nums)
    max_func_num = min(max_func_num, MAX_SEQ_LEN_PROG)

    max_func_len = 0
    for sample in batch_data:
        for func in sample:
            max_func_len = max(max_func_len, len(func))
    max_func_len = min(max_func_len, MAX_SEQ_LEN_FUNC)

    padded_insn_tensor = torch.full(
        (batch_size, max_func_num, max_func_len), pad_token, dtype=torch.long
    )

    attn_mask_insn = torch.zeros((batch_size, max_func_num, max_func_len), dtype=torch.bool)
    attn_mask_func = torch.zeros((batch_size, max_func_num), dtype=torch.bool)

    for i, sample in enumerate(batch_data):
        sample.sort(key=len, reverse=True)
        for j, func in enumerate(sample[:max_func_num]):
            length = len(func)
            length = min(length, max_func_len)
            padded_insn_tensor[i, j, :length] = torch.tensor(func[:length], dtype=torch.long)
            attn_mask_insn[i, j, :length] = True
            attn_mask_func[i, j] = True

    return padded_insn_tensor, attn_mask_func, attn_mask_insn


class IterDataset(IterableDataset):
    def __init__(self, data_path, label_path, shuffle=True):
        self.data_path = data_path
        self.shuffle = shuffle
        self.label_dict = {}
        with open(label_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            reader = iter(reader)
            next(reader)
            for row in reader:
                self.label_dict[row[0]] = int(row[1]) - 1  # 0-8

    def __iter__(self):
        dir_names = os.listdir(self.data_path)
        if self.shuffle:
            random.shuffle(dir_names)

        for dir_name in dir_names:
            label = self.label_dict[dir_name]

            sentences = []
            dir_path = os.path.join(self.data_path, dir_name)
            file_names = os.listdir(dir_path)
            for file_name in file_names:
                file_path = os.path.join(dir_path, file_name)
                with open(file_path, 'rb') as f:
                    sentence = pickle.load(f)
                    sentences.append(sentence)
            yield sentences, label


class IterDatasetFlat(IterDataset):
    def __init__(self, data_path, label_path, shuffle=True):
        super().__init__(data_path, label_path, shuffle=shuffle)

    def __iter__(self):
        for sentences, label in super().__iter__():
            flat_sentences = []
            for sentence in sentences:
                flat_sentence = []
                for insn in sentence:
                    flat_sentence.extend(insn)
                    flat_sentence.append(0)
                flat_sentences.append(flat_sentence)
            yield flat_sentences, label


class IterDatasetOpcode(IterDataset):
    def __init__(self, data_path, label_path, shuffle=True):
        super().__init__(data_path, label_path, shuffle=shuffle)

    def __iter__(self):
        for sentences, label in super().__iter__():
            yield [[insn[0] for insn in sentence] for sentence in sentences], label


def score(logits, labels, num_classes=NUM_CLASSES):
    # ---------- Acc Conf ----------
    if num_classes is None:
        num_classes = logits.size(1)

    probs = torch.softmax(logits, dim=1)
    true_prob = probs.gather(1, labels.unsqueeze(1)).squeeze(1)

    probs_clone = probs.clone()
    probs_clone[range(len(labels)), labels] = 0.0
    max_others_prob = probs_clone.max(dim=1).values

    preds = torch.argmax(logits, dim=1)
    correct = preds == labels

    conf = torch.where(correct,
                       true_prob / (true_prob + max_others_prob),
                       -max_others_prob / (true_prob + max_others_prob)
                       ).mean().item()

    acc = correct.float().mean().item()

    # ---------- F1 ----------
    f1_per_class = []
    for c in range(num_classes):
        tp = ((preds == c) & (labels == c)).sum().item()
        fp = ((preds == c) & (labels != c)).sum().item()
        fn = ((preds != c) & (labels == c)).sum().item()

        if tp + fp == 0:
            precision = 0.0
        else:
            precision = tp / (tp + fp)

        if tp + fn == 0:
            recall = 0.0
        else:
            recall = tp / (tp + fn)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        f1_per_class.append(f1)

    f1_macro = sum(f1_per_class) / num_classes

    return acc, conf, f1_macro


def collate_fn(batch):
    """
    defined for dataloader
    """
    data = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    padded_data, attn_mask_func, attn_mask_insn = clip_pad_mask(data, pad_token=TOKEN_MAX + 1)
    labels = torch.tensor(labels, dtype=torch.long)
    return padded_data, attn_mask_func, attn_mask_insn, labels
