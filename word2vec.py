"""
@describe: dictionary generation
@fileName: word2vec.py
@time    : 2025/7/6 14:47
@author  : duke
"""
import argparse
from tqdm import tqdm
import os
from utils import IterSentences, IterSentencesFlat, IterSentencesStr
from gensim.models import Word2Vec
from itertools import chain

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='dictionary generation')
    parser.add_argument('--input_dir', '-i', type=str, required=True,
                        help='input dir path, same with the output dir path in data_preprocess.py')
    parser.add_argument('--output_path', '-o', type=str, required=True,
                        help='output path of generated dictionary')
    parser.add_argument('--dimension', '-d', type=int, default=64,
                        help='word2vec model dimension')
    parser.add_argument('--window', '-w', type=int, default=5,
                        help='word2vec model window size')
    parser.add_argument('--threshold', '-t', type=int, default=10,
                        help='word2vec model min_count')
    parser.add_argument('--epochs', '-e', type=int, default=5)
    args = parser.parse_args()

    iterable = chain(IterSentencesStr(IterSentencesFlat(IterSentences(os.path.join(args.input_dir, 'train')))),
                     IterSentencesStr(IterSentencesFlat(IterSentences(os.path.join(args.input_dir, 'test')))))
    iterable = tqdm(iterable)
    model = Word2Vec(iterable, vector_size=args.dimension, window=args.window, min_count=args.threshold,
                     epochs=args.epochs, sg=1)  # sg=1: skip-gram
    model.save(args.output_path)
