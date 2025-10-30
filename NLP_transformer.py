#https://github.com/TalSchuster/pytorch-transformers/blob/master/pytorch_transformers/modeling_distilbert.py
import torch 
from torch import nn
import torch.nn.functional as F
import numpy as np 

import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nn_Softargmax = nn.Softmax  # fix wrong name

'''
Missing:
- Label smoothing
- Pre-training with Masked Model
- Save txt with model settings/input arguments
- Generalize metrics, self.history during training (not only loss and acc)
- GridSearch function
- Cross Validation function
- Plot training nad val times during training steps
'''


#MHA
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, att_dropout_rate=0, d_input=None, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model #q, k, v dim * num_heads = d_k * num_heads
        if d_input is None:
            d_xq = d_xk = d_xv = d_model
        else:
            d_xq, d_xk, d_xv = d_input #input embeddings dimensions
            
        # Make sure that the embedding dimension of model is a multiple of number of heads
        assert d_model % self.num_heads == 0

        self.d_k = d_model // self.num_heads #dimension of each q, k, and v corresponds to d_model/num_heads
        # = input_emb_dimension / num_heads. So, if d_input=d_model=4 and num_heads=2, W_q = (d_xq, d_model) = (input_embeddings_dim, d_k * num_heads) = (4, 2*2)
        # each sequence element will have 2 queries of dimension 2 (Q = (bs, num_heads, seq_length, d_k) = (bs, 2, n, 2))
        
        # These are still of dimension d_model. They will be split into number of heads 
        self.W_q = nn.Linear(d_xq, d_model, bias=qkv_bias)
        self.W_k = nn.Linear(d_xk, d_model, bias=qkv_bias)

        self.att_dropout = nn.Dropout(p=att_dropout_rate)
        #self.proj_dropout = nn.Dropout(p=dropout_rate)

        self.W_v = nn.Linear(d_xv, d_model, bias=qkv_bias) #(d_input, d_model)=(d_input, d_k*num_heads)
        
        # Outputs of all sub-layers need to be of dimension d_model
        self.W_h = nn.Linear(d_model, d_model)
        
    def scaled_dot_product_attention(self, Q, K, V, mask):
        #bs, _, _, _ = Q.size() #(bs, n_heads, q_length, dim_per_head)
        bs, seq_length = mask.size(0), mask.size(1) #bs, q_length/k_length

        assert 2 <= mask.dim() <= 3
        mask_reshp = (bs, 1, 1, seq_length)
        
        # Scaling by d_k so that the soft(arg)max doesnt saturate
        Q = Q / np.sqrt(self.d_k)                         # (bs, n_heads, q_length, dim_per_head)
        scores = torch.matmul(Q, K.transpose(2,3))          # (bs, n_heads, q_length, k_length)
        mask = (mask==0).view(mask_reshp).expand_as(scores) # (bs, n_heads, q_length, k_length)
        scores.masked_fill_(mask, -float('inf'))            # (bs, n_heads, q_length, k_length)
        #this masks is setting the attention over the pad tokens to -inf

        #if mask is not None:
        #  scores = scores.masked_fill(mask == 0, -1e9)
        
        A = nn_Softargmax(dim=-1)(scores)   # (bs, n_heads, q_length, k_length)

        A = self.att_dropout(A)
        
        # Get the weighted average of the values
        H = torch.matmul(A, V)     # (bs, n_head1= datasetss, q_length, dim_per_head)

        return H, A 

        
    def split_heads(self, x, batch_size):
        """
        Split the last dimension into (heads X depth)
        Return after transpose to put in shape (batch_size X num_heads X seq_length X d_k)
        """
        return x.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

    def group_heads(self, x, batch_size):
        """
        Combine the heads again to get (batch_size X seq_length X (num_heads times d_k))
        """
        return x.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
    

    def forward(self, X_q, X_k, X_v, mask):
        batch_size, _, _ = X_q.size()

        #print("Queries ", X_q.size())
        # After transforming, split into num_heads 
        Q = self.split_heads(self.W_q(X_q), batch_size)  # (bs, n_heads, q_length, dim_per_head), dim_per_head = d_k
        #print(Q.size())
        K = self.split_heads(self.W_k(X_k), batch_size)  # (bs, n_heads, k_length, dim_per_head)
        V = self.split_heads(self.W_v(X_v), batch_size)  # (bs, n_heads, v_length, dim_per_head)
        
        # Calculate the attention weights for each of the heads
        H_cat, A = self.scaled_dot_product_attention(Q, K, V, mask) #(bs, n_heads, q_length, d_k), (bs, n_heads, q_length, k_length)
        #print(A.size(), H_cat.size())
        # Put all the heads back together by concat
        H_cat = self.group_heads(H_cat, batch_size) #(bs, q_length, n_heads*d_k)=(bs, q_length, d_model)
        #print(H_cat.size())
        # Final linear layer  
        H = self.W_h(H_cat)          # (bs, q_length, d_model)
        #H = self.proj_dropout(H)
        
        return H, A



#FEED-FOWARD

class CNN(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout_rate):
        super().__init__()
        self.k1convL1 = nn.Linear(d_model,    hidden_dim)
        self.activation = nn.GELU() #completly differentiable form of ReLU
        #self.dropout1 = nn.Dropout(p=dropout_rate)

        self.k1convL2 = nn.Linear(hidden_dim, d_model)
        self.dropout2 = nn.Dropout(p=dropout_rate)

    def forward(self, x):
        x = self.k1convL1(x)
        x = self.activation(x)
        x = self.k1convL2(x)
        x = self.dropout2(x)
        return x

#EMBEDDINGS
class Embeddings(nn.Module):
    def __init__(self, d_model, vocab_size, max_position_embeddings, dropout_rate=0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.word_embeddings = nn.Embedding(vocab_size, d_model, padding_idx=1)
        self.position_embeddings = nn.Embedding(max_position_embeddings, d_model)
        self.create_sinusoidal_embeddings(
            n_pos=max_position_embeddings,
            dim=d_model,
            out=self.position_embeddings.weight
        )

        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)

    def create_sinusoidal_embeddings(self, n_pos, dim, out):
        out.requires_grad = False
        position_enc = np.array([
            [pos / np.power(10000, 2 * (j // 2) / dim) for j in range(dim)] #minimum freq= 1/10000; when j=0 -> highest frequency; j=dim -> minimum freq
            for pos in range(n_pos)
        ])
        out[:, 0::2] = torch.LongTensor(np.sin(position_enc[:, 0::2]))
        out[:, 1::2] = torch.LongTensor(np.cos(position_enc[:, 1::2]))
        out.detach_()

    ''' 
    def create_sinusoidal_embeddings(self, nb_p, dim, E):
        E.requires_grad = False
        position = torch.arange(0, nb_p, dtype=torch.long).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) *
                            -(math.log(10000.0) / dim))
        E[:, 0::2] = torch.sin(position * div_term)
        E[:, 1::2] = torch.cos(position * div_term)
        E = E.unsqueeze(0)
        E = E.to(device)

    def create_sinusoidal_embeddings(nb_p, dim, E):
        theta = np.array([
            [p / np.power(10000, 2 * (j // 2) / dim) for j in range(dim)]
            for p in range(nb_p)
        ])
        E[:, 0::2] = torch.FloatTensor(np.sin(theta[:, 0::2]))
        E[:, 1::2] = torch.FloatTensor(np.cos(theta[:, 1::2]))
        E.requires_grad = False
        E = E.to(device)
    '''

    def forward(self, input_ids):
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device) # (max_seq_length)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)                      # (bs, max_seq_length)
        #print('POS  ', position_ids.type())
        
        # Get word embeddings for each input id
        word_embeddings = self.word_embeddings(input_ids.to(torch.long))                   # (bs, max_seq_length, dim)
        
        # Get position embeddings for each position id 
        position_embeddings = self.position_embeddings(position_ids)        # (bs, max_seq_length, dim)
        #print('POS  ', position_ids.type())
        # Add them both 
        embeddings = word_embeddings + position_embeddings  # (bs, max_seq_length, dim)
        
        # Layer norm 
        embeddings = self.LayerNorm(embeddings)             # (bs, max_seq_length, dim)
        embeddings = self.dropout(embeddings)               # (bs, max_seq_length, dim)
        return embeddings




##ENCODERLAYER

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, conv_hidden_dim, att_dropout_rate=0, dropout_rate=0):
        super().__init__()

        self.layernorm1 = nn.LayerNorm(normalized_shape=d_model, eps=1e-6)
        self.mha = MultiHeadAttention(d_model, num_heads, att_dropout_rate=att_dropout_rate, qkv_bias=True) #bias in distilBert is true
        self.activation1 = nn.GELU()
        self.dropout1 = nn.Dropout(p=dropout_rate)

        self.layernorm2 = nn.LayerNorm(normalized_shape=d_model, eps=1e-6)
        self.cnn = CNN(d_model, conv_hidden_dim, dropout_rate)
        self.activation2 = nn.GELU()
    
    def forward(self, x, attn_masks):
        assert x.ndim == 3, f'Expected (batch, seq, hidden) got {x.shape}'
        assert attn_masks.ndim == 2, f'Expected (batch, seq_len) got {attn_masks.shape}'

        # Layer norm before MHA -> GATED and VISION Transformers
        x_norm1 = self.layernorm1(x)  # (batch_size, input_seq_len, d_model)
        # Multi-head attention 
        attn_output, attn_weights = self.mha(x_norm1, x_norm1, x_norm1, attn_masks)  # (batch_size, input_seq_len, d_model), (bs, n_heads, q_length, k_length)
        #x_DO = self.dropout1(attn_output) #NEEDED???????????
        x1 = self.activation1(attn_output) + x # RELU -> GATED TRANSFORMER
        
        # Layer norm after adding the residual connection 
        x_norm2 = self.layernorm2(x1)  # (batch_size, input_seq_len, d_model)
        # Feed forward 
        cnn_output = self.cnn(x_norm2)  # (batch_size, input_seq_len, d_model)
        #Final residual connection 
        x2 = self.activation1(cnn_output) + x1 # (batch_size, input_seq_len, d_model)

        return x2, attn_weights



##ENCODER BLOCK

class TransformerBlock(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, conv_hidden_dim,
                vocab_size, max_position_embeddings, att_dropout_rate=0, dropout_rate=0,
                weight_init=True):
        super().__init__()

        # ENCODER SETTINGS
        self.d_model = d_model
        self.num_layers = num_layers

        self.embedding = Embeddings(d_model, vocab_size, max_position_embeddings, 
                                dropout_rate=dropout_rate)

        self.enc_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.enc_layers.append(EncoderLayer(d_model, num_heads, conv_hidden_dim, 
                    att_dropout_rate=att_dropout_rate, dropout_rate=dropout_rate))

        self.attn_weights_dict = {} #saves the attention scores for each encoder layer/block and each head
        
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)       
        
    def forward(self, x, attn_masks):
        #x, attn_masks = input_dict['input_ids'], input_dict['attention_mask']
        #print('Emb ', x.size(), x.type())
        x = self.embedding(x) # Transform to (batch_size, input_seq_length, d_model)
        #print(x.size(), x.type())

        for i in range(self.num_layers):
            x, A = self.enc_layers[i](x, attn_masks)
            self.attn_weights_dict[f"layer_{i}"] = A

        x = self.LayerNorm(x)
        return x, self.attn_weights_dict # (batch_size, input_seq_len, d_model)



##ENCODER

class TransformerClassifier(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, conv_hidden_dim,
                 num_answers, vocab_size, max_position_embeddings, 
                 att_dropout_rate=0, dropout_rate=0, seq_classif_dropout_rate=0, 
                 classif_hidden=None, weight_init=True, initializer_range=0.02):
        super().__init__()

        # ENCODER SETTINGS
        self.encoder = TransformerBlock(num_layers, d_model, num_heads, conv_hidden_dim,
                vocab_size, max_position_embeddings, att_dropout_rate=att_dropout_rate, dropout_rate=dropout_rate,
                weight_init=True)

        if classif_hidden is None:
            self.classifier = nn.Linear(d_model, num_answers) if num_answers > 0 else nn.Identity()
            #if classif_hidden is None, we just want a linear layer as classifier head or no head
            #when num_answers are not given
        else:
            #when classif_head is no None, is the dimension on the MLP classifier head
            #when this parameter is given, it is because num_answers > 0
            assert num_answers > 0, "Number of classes need to be > 0 to have an MLP head with hidden size = classif_hidden"
            self.classifier = nn.Sequential(nn.Linear(d_model, classif_hidden),
                                        nn.GELU(),
                                        nn.Dropout(p=seq_classif_dropout_rate),
                                        nn.Linear(classif_hidden, num_answers)
                                        )

        self.initializer_range = initializer_range
        if weight_init: # != 'skip':
            self.apply(self._init_weights)
            
    def _init_weights(self, module):
        """ Initialize the weights.
        """
        if isinstance(module, nn.Embedding):
            if module.weight.requires_grad:
                module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()


    def forward(self, x, attn_masks):
        x, A = self.encoder(x, attn_masks)
        logits = self.classifier(x[:, 0, :])
        return logits, A