import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

"""配置类:封装所有模型相关超参数"""
class Config(object):

    def __init__(self, dataset, embedding):
        self.model_name ='FastText'
        self.train_path = dataset + '/data/train.txt'
        self.dev_path = dataset + '/data/dev.txt'
        self.test_path = dataset + '/data/test.txt'

        self.class_list = [x.strip() for x in open(
            dataset + '/data/class.txt', encoding='utf-8').readline()]          # 加载类别
        self.vocab_path = dataset + '/data/vovab.pkl'                           # 词表
        self.save_path = dataset + '/save_dict/' + self.model_name + '.ckpt'    # 保存模型权重
        self.log_path = dataset + '/log/' +self.model_name
        self.embedding_pretrained = torch.tensor(
            np.load(dataset + '/data/' + embedding)["embeddings"].astype('float32')) \
        if embedding != 'random' else None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.dropout = 0.5
        self.require_improvement = 1000
        self.num_classes = len(self.class_list)
        self.n_vocab = 0                                                         # 词表大小
        self.num_epochs = 20
        self.batch_size = 128
        self.pad_size = 32                                                       # 每句话的长度
        self.learning_rate = 1e-3
        self.embed = self.embedding_pretrained.size(1)\
            if self.embedding_pretrained is not None else 300                     # 字向量维度
        self.hidden_size = 256                                                    # 隐藏层大小
        self.n_gram_vocab = 250499                                                # n-gram 词表大小


    """"Bag of Tricks for Efficient Text Classification"""
class Model(nn.Module):
    def __init__(self, config):
        super().__init__(Model, self).__init__()
        """嵌入层(Embedding Layers)"""
        if config.embedding_pretrained is not None:
            self.embedding = nn.Embedding.from_pretrained(config.embedding_pretrained, freeze=False)
        else:
            self.embedding = nn.Embedding(config.n_vocab, config.embed, padding_idx=config.n_vocab - 1)
        self.embedding_ngram2 = nn.Embedding(config.n_gram_vocab, config.embed)
        self.embedding_ngram3 = nn.Embedding(config.n_gram_vocab, config.embed)
        self.dropout = nn.Dropout(config.dropout)

        self.fc1 = nn.Linear(config.embed * 3, config.hidden_size)
        self.fc2 = nn.Linear(config.hidden_size, config.num_classes)

    def forward(self, x):
        out_word = self.embedding(x[0])
        out_bigram = self.embedding_ngram2(x[2])
        out_trigram = self.embedding_ngram3(x[3])
        out = torch.cat((out_word, out_bigram, out_trigram), -1)

        out = out.mean(dim=1)
        out = self.dropout(out)
        out = self.fc1(out)
        out = F.relu(out)
        out = self.fc2(out)
        return out
