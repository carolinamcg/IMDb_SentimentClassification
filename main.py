import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import torch
from torch import nn
#from transformers import DistilBertTokenizerFast

from NLP_transformer import *
from NLP_train_eval import *
from utils import *

#torch.manual_seed(42)
np.random.seed(42)

#import os
#os.environ["TOKENIZERS_PARALLELISM"] = "false"

class IMDbDataset(torch.utils.data.Dataset):
    def __init__(self, input_ids, attn_masks, labels):
        self.input_ids = input_ids
        self.attn_masks = attn_masks
        self.labels = labels
        self.indexes = np.arange(len(self.labels))
    ## Missing shuffle
    def __getitem__(self, idx):
        #item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        #1st key: input_ids; 2nd: attention_mask
        #idx fetchs the sequence we want to retrieve
        ids = torch.tensor(self.input_ids[idx])
        mask = torch.tensor(self.attn_masks[idx])
        #item['labels'] = torch.tensor(self.labels[idx])
        return ids, mask, torch.tensor(self.labels[idx]) #dict with keys: [input_ids, attention_mask, labels]
    def __len__(self):
        return len(self.labels)


base_dir = '/home/carolina/Anansi/Transformers/NLP/'
data_dir = base_dir + "data/Imdb/"
model_name = "ImdB"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nn_Softargmax = nn.Softmax  # fix wrong name


if __name__ == "__main__":
    '''
    #create validation set from train_texts
    train_texts, train_labels = load_data("train_texts", base_path=data_dir), load_data("train_labels", base_path=data_dir)
    train_texts, val_texts, train_labels, val_labels = train_test_split(train_texts, train_labels, test_size=0.2, random_state=0, stratify=train_labels)
    save_data(val_labels, "val_labels", base_path=data_dir)
    save_data(val_texts, "val_texts", base_path=data_dir)
    save_data(train_texts, "train_texts_aftersplit", base_path=data_dir)
    save_data(train_labels, "train_labels_aftersplit", base_path=data_dir)
    

    #initialize tokenizer
    tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
    vocab = tokenizer.get_vocab() #returns the complete dict of token ids (values) and the corresponding subwords (keys)
    #tokenizer.save_vocabulary("./models/tokenizer/")
    save_data(vocab, "vocabulary", base_path=data_dir)

    #tokenizing the datasets
    train_encodings = tokenizer(train_texts, max_length=512, padding='max_length', truncation=True)
    val_encodings = tokenizer(val_texts, max_length=512, padding='max_length', truncation=True)
    for tokens, name in zip([train_encodings, val_encodings], ["train_", "val_"]):
        save_data(tokens.input_ids, name + "input_ids", base_path=data_dir)
        save_data(tokens.attention_mask, name + "input_attn_masks", base_path=data_dir)
    '''
    train_input_ids, train_labels = load_data("train_input_ids", base_path=data_dir), load_data("train_labels_aftersplit", base_path=data_dir)
    train_input_attn_masks = load_data("train_input_attn_masks", base_path=data_dir)
    val_input_ids, val_labels = load_data("val_input_ids", base_path=data_dir), load_data("val_labels", base_path=data_dir)
    val_input_attn_masks = load_data("val_input_attn_masks", base_path=data_dir)
    #test_texts, test_labels = load_data("test_texts", base_path=data_dir), load_data("test_labels", base_path=data_dir)
    #create datasets of tokens
    train_dataset = IMDbDataset(train_input_ids, train_input_attn_masks, train_labels)
    val_dataset = IMDbDataset(val_input_ids, val_input_attn_masks, val_labels)

    params = {'batch_size': 16,
        'shuffle': True,
        'num_workers': 1}

    training_generator = torch.utils.data.DataLoader(train_dataset, **params)
    validation_generator = torch.utils.data.DataLoader(val_dataset, **params)


    # params: https://github.com/TalSchuster/pytorch-transformers/blob/64fff2a53977ac1caac32c960d2b01f16b7eb913/pytorch_transformers/configuration_distilbert.py
    model = TransformerClassifier(num_layers=6, d_model=768, num_heads=12, conv_hidden_dim=4*768,
                num_answers=2, vocab_size=30522, max_position_embeddings=512, 
                att_dropout_rate=0.1, dropout_rate=0.1, seq_classif_dropout_rate=0.2, classif_hidden=768,
                weight_init=True, initializer_range=0.02)
    model.to(device)

    #train
    epochs = 25
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.001)
    train_eval = Training(model, epochs, model_name, optimizer=optimizer, criterion=F.cross_entropy, base_path=base_dir)
    train_eval.print_parameters()

    train_eval.train(training_generator, validation_generator, checkpoint_metric='val_Loss')
    plot_history(train_eval.history, epochs)