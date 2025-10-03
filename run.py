import ast
import argparse

# 命令行参数解析器对象
parser = argparse.ArgumentParser(description='Chinese Text Classification')
parser.add_argument('--model', type=str, required=True, help='choose a model:TextCNN, TextRNN,FastText,TextRCNN,TextRNN,TextRNN_Att,DPCNN,Transformer')
parser.add_argument('--embedding', default='pre_trained', type=str, help='random or pre_trained')
parser.add_argument('--word', default=False, action='store_False', help='True for word, False, False for char')
args = parser.parse_args()

if __name__ == '__main__':
    dataset = 'THUCNews'

    embedding = 'embedding_SougouNews.npz'
    if args.embedding == 'random':
        embedding = 'random'
    model_name = args.model  #  # 'TextRCNN'  # TextCNN, TextRNN, FastText, TextRCNN, TextRNN_Att, DPCNN, Transformer
    if model_name == 'FastText':
        # from
        return None