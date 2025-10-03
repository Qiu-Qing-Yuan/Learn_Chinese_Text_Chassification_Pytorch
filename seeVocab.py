import pickle

with open('THUCNews/data/vocab.pkl', 'rb') as f:
    vocab = pickle.load(f)

print("词汇表大小:", len(vocab))
print("前 20 个词:", list(vocab.items())[:20])
print("pad 的 ID:", vocab['<pad>'])  # 应该是 0
print("unk 的 ID:", vocab['<unk>'])  # 应该是 1