"""
@describe: word frequency count and flat sentence length count of preprocessed data
@fileName: data_statistic.py
@time    : 2025/6/30 2:56
@author  : duke
"""
import argparse
import os
import pickle
from collections import Counter
from utils import IterSentence, IterSentenceFlat
from tqdm import tqdm
import matplotlib.pyplot as plt

FILE_NAME_WORD_COUNT = 'word_count.pickle'
FILE_NAME_SENTENCE_LEN_COUNT = 'sentence_length_count.pickle'

# mix of conda and pip
os.environ["KMP_DUPLICATE_LIB_OK"] = 'TRUE'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='word frequency count and flat sentence length count of preprocessed data.')
    parser.add_argument('--input_dir', '-i', type=str, required=True,
                        help='input dir path, same with the output dir path in data_preprocess.py')
    parser.add_argument('--output_dir', '-o', type=str, required=True,
                        help='output dir path of statistic data')

    args = parser.parse_args()

    word_count_path = os.path.join(args.output_dir, FILE_NAME_WORD_COUNT)
    sentence_length_count_path = os.path.join(args.output_dir, FILE_NAME_SENTENCE_LEN_COUNT)

    if os.path.exists(word_count_path) and os.path.exists(sentence_length_count_path):
        with open(word_count_path, 'rb') as f:
            counter_word = pickle.load(f)
        with open(sentence_length_count_path, 'rb') as f:
            counter_sentence_length = pickle.load(f)
    else:
        counter_word = Counter()
        counter_sentence_length = Counter()

        sentences = IterSentence(os.path.join(args.input_dir, 'train'))
        sentences = IterSentenceFlat(sentences)
        for sentence in tqdm(sentences, desc='train'):
            counter_word.update(sentence)
            counter_sentence_length[len(sentence)] += 1

        sentences = IterSentence(os.path.join(args.input_dir, 'test'))
        sentences = IterSentenceFlat(sentences)
        for sentence in tqdm(sentences, desc='test'):
            counter_word.update(sentence)
            counter_sentence_length[len(sentence)] += 1

        os.makedirs(args.output_dir, exist_ok=True)

        with open(word_count_path, 'wb') as f:
            pickle.dump(counter_word, f)

        with open(sentence_length_count_path, 'wb') as f:
            pickle.dump(counter_sentence_length, f)

    # ==================== plt ====================

    # fig1-1
    counter_word_le1524 = {k: v for k, v in counter_word.items() if 0 < k <= 1524}
    labels, vals = zip(*counter_word_le1524.items())
    plt.bar(labels, vals)
    plt.tight_layout()
    # plt.title('Word ID Distribution (OpCode)')
    plt.xlabel('Token ID')
    plt.ylabel('Token Count')
    plt.get_current_fig_manager().window.showMaximized()
    plt.show()

    # fig1-2
    items = counter_word_le1524.items()
    items = sorted(items, key=lambda x: x[1], reverse=True)
    _, vals = zip(*items)
    total = sum(vals)
    vals = list(vals)
    for i in range(len(vals) - 1):
        vals[i + 1] = vals[i + 1] + vals[i]
    percentages = [(val / total) * 100 for val in vals]
    labels = list(range(1, len(percentages) + 1))
    plt.plot(labels, percentages)
    plt.xlim(labels[0], labels[-1])
    plt.ylim(0, 100)
    plt.xticks(list(range(0, labels[-1], 15)) + labels[-1:], rotation=45)
    # plt.title('Top-X Words Coverage (OpCode)')
    plt.xlabel('x')
    plt.ylabel("Top-X Tokens' Coverage (%)")
    plt.get_current_fig_manager().window.showMaximized()
    plt.show()

    # fig1-3
    _, labels = zip(*counter_word_le1524.items())
    labels = list(labels)
    labels.sort()
    vals = [sum(1 for label_ in labels if label_ >= label) for label in labels]
    plt.plot(labels, vals)
    # plt.title('Frequency Threshold vs. Number of Valid Words (OpCode)')
    plt.xlabel('Frequency Threshold')
    plt.ylabel('Number of Valid Tokens')
    plt.get_current_fig_manager().window.showMaximized()
    plt.show()

    # fig2-1
    counter_word_gt1527 = {k: v for k, v in counter_word.items() if k > 1527}
    labels, vals = zip(*counter_word_gt1527.items())
    plt.bar(labels, vals)
    plt.tight_layout()
    # plt.title('Word ID Distribution (Reg)')
    plt.xlabel('Token ID')
    plt.ylabel('Token Count')
    plt.get_current_fig_manager().window.showMaximized()
    plt.show()

    # fig2-2
    items = counter_word_gt1527.items()
    items = sorted(items, key=lambda x: x[1], reverse=True)
    _, vals = zip(*items)
    total = sum(vals)
    vals = list(vals)
    for i in range(len(vals) - 1):
        vals[i + 1] = vals[i + 1] + vals[i]
    percentages = [(val / total) * 100 for val in vals]
    labels = list(range(1, len(percentages) + 1))
    plt.plot(labels, percentages)
    plt.xlim(labels[0], labels[-1])
    plt.ylim(0, 100)
    plt.xticks(list(range(0, labels[-1], 10)) + labels[-1:], rotation=45)
    # plt.title('Top-X Words Coverage (Reg)')
    plt.xlabel('x')
    plt.ylabel("Top-X Tokens' Coverage (%)")
    plt.get_current_fig_manager().window.showMaximized()
    plt.show()

    # fig2-3
    _, labels = zip(*counter_word_gt1527.items())
    labels = list(labels)
    labels.sort()
    vals = [sum(1 for label_ in labels if label_ >= label) for label in labels]
    plt.plot(labels, vals)
    # plt.title('Frequency Threshold vs. Number of Valid Words (Reg)')
    plt.xlabel('Frequency Threshold')
    plt.ylabel('Number of Valid Tokens')
    plt.get_current_fig_manager().window.showMaximized()
    plt.show()

    # fig3-1
    bin_delta = 8
    bin_counter = Counter()
    for labels, vals in counter_sentence_length.items():
        bin_counter[labels // bin_delta] += vals
    labels, vals = zip(*bin_counter.items())
    plt.bar(labels, vals)
    plt.tight_layout()
    x_ticks = [x for x in labels if not x % 4]
    plt.xticks(ticks=x_ticks, labels=map(lambda x: x * bin_delta, x_ticks), rotation=45)
    plt.xlim(0, 1280 // bin_delta)
    # plt.title('Sentence Length Distribution (Histogram)')
    plt.xlabel(f'Function Length (Bin Delta: {bin_delta})')
    plt.ylabel('Function Count')
    plt.get_current_fig_manager().window.showMaximized()
    plt.show()

    # fig3-2
    items = counter_sentence_length.items()
    items = sorted(items, key=lambda x: x[0])
    labels, vals = zip(*items)
    total = sum(vals)
    vals = list(vals)
    for i in range(len(vals) - 1):
        vals[i + 1] = vals[i + 1] + vals[i]
    percentages = [(1 - val / total) * 100 for val in vals]
    plt.plot(labels, percentages)
    plt.xlim(0, 1280)
    plt.ylim(0, 100)
    plt.xticks(range(0, 1300, 64), rotation=45)
    # plt.title('Lost Sentences vs. Max Sentence Length')
    plt.xlabel('Max Function Length')
    plt.ylabel('Percentage of Function Lost (%)')
    plt.get_current_fig_manager().window.showMaximized()
    plt.show()
