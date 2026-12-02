import itertools
import re
from functools import partial

import lime
from lime.lime_text import IndexedString, TextDomainMapper
import numpy as np
import scipy as sp
import sklearn
import nltk
from nltk.corpus import wordnet
from nltk import WordNetLemmatizer, word_tokenize
from sklearn.utils import check_random_state
from sklearn.feature_extraction.text import CountVectorizer


def get_wordnet_pos(word):
    """Map POS tag to first character lemmatize() accepts"""
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ,
                "N": wordnet.NOUN,
                "V": wordnet.VERB,
                "R": wordnet.ADV}

    return tag_dict.get(tag, wordnet.NOUN)


class LemmaTokenizer(object):
    def __init__(self, split_expression, stop_words):
        self.wnl = WordNetLemmatizer()
        self.splitter = re.compile(r'(%s)|$' % split_expression)
        self.stop_words = stop_words

    def __call__(self, articles, stop_words=[]):
        result = []
        for r in articles:
            tmp = [self.wnl.lemmatize(t.lower(), get_wordnet_pos(t.lower())) for t in self.splitter.split(r)
                           if t and (t.lower() not in self.stop_words) and (not self.splitter.match(t))]
            result.append(' '.join(tmp))
        return result


class NeigborhoodIndexedStrings(IndexedString):
    def __init__(self, raw_strings, split_expression=r'\W+', bow=True,
                 mask_string=None):
        """Initializer.
        Args:
            raw_string: string with raw text in it
            split_expression: Regex string or callable. If regex string, will be used with re.split.
                If callable, the function should return a list of tokens.
            bow: if True, a word is the same everywhere in the text - i.e. we
                 will index multiple occurrences of the same word. If False,
                 order matters, so that the same word will have different ids
                 according to position.
            mask_string: If not None, replace words with this if bow=False
                if None, default value is UNKWORDZ
        """
        super(NeigborhoodIndexedStrings, self).__init__(raw_strings[0].lower(), split_expression=split_expression,
                                                        bow=bow, mask_string=mask_string)
        self.raw = raw_strings
        self.mask_string = 'UNKWORDZ' if mask_string is None else mask_string
        self.split_expression = split_expression

        if callable(split_expression):
            tokens = split_expression(self.raw)
            self.as_list = self._segment_with_tokens(self.raw, tokens)
            tokens = set(tokens)

            def non_word(string):
                return string not in tokens

        else:
            splitter = re.compile(r'(%s)|$' % split_expression)
            non_word = splitter.match
            for i in range(1, len(self.raw)):
                # with the split_expression as a non-capturing group (?:), we don't need to filter out
                # the separator character from the split results.
                self.as_list.extend([s for s in splitter.split(self.raw[i].lower()) if s])

        self.as_np = np.array(self.as_list)
        self.string_start = np.hstack(
            ([0], np.cumsum([len(x) for x in self.as_np[:-1]])))
        self.vocab = {}
        self.inverse_vocab = []
        self.positions = []
        self.bow = bow
        non_vocab = set()
        for i, word in enumerate(self.as_np):
            if word in non_vocab:
                continue
            if non_word(word):
                non_vocab.add(word)
                continue
            if bow:
                if word not in self.vocab:
                    self.vocab[word] = len(self.vocab)
                    self.inverse_vocab.append(word)
                    self.positions.append([])
                idx_word = self.vocab[word]
                self.positions[idx_word].append(i)
            else:
                self.inverse_vocab.append(word)
                self.positions.append(i)
        if not bow:
            self.positions = np.array(self.positions)

    def raw_string(self):
        """Returns the original raw string"""
        return self.raw[0]