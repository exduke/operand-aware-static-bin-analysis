"""
@describe: dictionary generation
@fileName: word2vec.py
@time    : 2025/7/6 14:47
@author  : duke
"""
import argparse
from tqdm import tqdm
import os
from utils import IterSentences, IterSentencesFlat, IterSentencesStr, get_latest_file_by_name, TOKEN_OFFSET_OP, x86_token_id2name
from gensim.models import Word2Vec
from itertools import chain
from sklearn.decomposition import PCA
from matplotlib import pyplot as plt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='dictionary generation')
    parser.add_argument('--input_dir', '-i', type=str, required=True,
                        help='input dir path, same with the output dir path in data_preprocess.py')
    parser.add_argument('--output_dir', '-o', type=str, required=True,
                        help='output dir path of generated dictionary')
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

    os.makedirs(args.output_dir, exist_ok=True)
    model = get_latest_file_by_name(args.output_dir)
    save_path = int(os.path.basename(model)) if model else 0
    save_path = str(save_path + args.epochs)
    save_path = os.path.join(args.output_dir, save_path)

    if model:
        model = Word2Vec.load(model)
        iterable = tqdm(iterable, total=model.corpus_count)
        model.train(iterable, total_examples=model.corpus_count, epochs=args.epochs)
    else:
        iterable = tqdm(iterable)
        model = Word2Vec(iterable, vector_size=args.dimension, window=args.window, min_count=args.threshold,
                         epochs=args.epochs, sg=1)  # sg=1: skip-gram
    model.save(save_path)

    keys = model.wv.index_to_key
    vectors = model.wv[keys].copy()
    pca = PCA(n_components=2)
    reduced_vectors = pca.fit_transform(vectors)
    plt.figure(figsize=(16, 10))
    for i in range(len(keys)):
        plt.scatter(reduced_vectors[i, 0], reduced_vectors[i, 1], c=f'C{int(keys[i]) // TOKEN_OFFSET_OP}')
        # plt.text(reduced_vectors[i, 0], reduced_vectors[i, 1], x86_token_id2name(keys[i]).split('_')[-1], fontsize=8)
    plt.savefig(os.path.basename(save_path) + '.png')
