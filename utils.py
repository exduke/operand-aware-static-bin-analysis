"""
@describe:
@fileName: utils.py
@time    : 2025/6/30 3:03
@author  : duke
"""
import os
import pickle
import signal
from capstone import x86_const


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


class IterSentences:
    def __init__(self, data_path):
        self.data_path = data_path

    def __iter__(self):
        with os.scandir(self.data_path) as dir_entries:
            for dir_entry in dir_entries:
                with os.scandir(dir_entry.path) as file_entries:
                    for file_entry in file_entries:
                        with open(file_entry.path, 'rb') as f:
                            sentence = pickle.load(f)
                        yield sentence


class IterSentencesFlat:
    def __init__(self, iterable):
        self.iterable = iterable

    def __iter__(self):
        for sentence in self.iterable:
            flat_sentence = []
            for insn in sentence:
                flat_sentence.extend(insn)
                flat_sentence.append(0)
            yield flat_sentence


class IterSentencesStr:
    def __init__(self, iterable):
        self.iterable = iterable

    def __iter__(self):
        for sentence in self.iterable:
            yield list(map(str, sentence))
            # yield [str(word) for word in sentence]


class IterSentencesOpcode:
    def __init__(self, iterable):
        self.iterable = iterable

    def __iter__(self):
        for sentence in self.iterable:
            yield [insn[0] for insn in sentence]


class IterSentencesPickleable:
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
