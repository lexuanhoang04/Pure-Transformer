from torch import nn
import torch 

from torch.nn.functional import softmax
import math 
import torch.nn.functional as F

class LayerNorm(nn.Module):
    def __init__(self, dims, eps):
        super().__init__()
        self.eps = eps 
        self.gamma = nn.Parameter(torch.ones(dims))
        self.beta = nn.Parameter(torch.zeros(dims))


    def forward(self, x):
        mean_x = torch.mean(x, dim=-1, keepdim=True)
        var_x = torch.var(x, dim=-1, keepdim=True, unbiased = False)

        y = (x - mean_x) / torch.sqrt(var_x + self.eps) * self.gamma + self.beta 
        return y

    
class PositionalEncoding(nn.Module):
    def __init__(self):
        super().__init__()

    
    def forward(self, x):
        B, T, D = x.shape 

        assert D % 2 == 0, f"Dimension must be even"
        
        # create row index array for i shape (T, 1)
        device = x.device
        dtype = x.dtype

        i = torch.arange(T, device=device, dtype=dtype).unsqueeze(1)
        j = torch.arange(D, device=device, dtype=dtype).unsqueeze(0)
        PE = torch.zeros((T, D), device=device, dtype=dtype)

        # building the inside of sin/cos: i * 1/10000**(j/d)
        inside = i * 1/(10000**(2*(j//2)/D)) # (T, D)


        # create the output
        PE = torch.zeros((T,D))


        # index map 

        PE[:,0::2] = torch.sin(inside[:,0::2])
        PE[:,1::2] = torch.cos(inside[:,1::2])


        return x + PE # automatically broadcast to (B, T, D)

# class Attention(nn.Module):
#     def __init__(self):
#         super().__init__()

#     def forward(self, Q, K, V, mask=None):
#         Dk = Q.size(-1)
#         scores = (Q @ K.transpose(-2, -1)) / math.sqrt(Dk)

#         if mask is not None:
#             scores = scores.masked_fill(mask == 0, float("-inf"))

#         attn = F.softmax(scores, dim=-1)
#         out = attn @ V
#         return out, attn
    
class MultiHeadAttentionLoop(nn.Module):
    """
    For loop version of multihead attention

    Allow model to jointly attend to information from different representation subspaces.
    """
    def __init__(self, d_model, nhead, bias):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead 
        self.Wq = nn.Linear(d_model, d_model, bias=bias)
        self.Wk = nn.Linear(d_model, d_model, bias=bias)
        self.Wv = nn.Linear(d_model, d_model, bias=bias)
        self.Wo = nn.Linear(d_model, d_model, bias=bias)

#        self.attn = Attention()

    def forward(self, query, key, value, attn_mask=None, key_pad_mask=None):
        """
        query: shape (B, T, D)
        key: shape (B, S, D)
        value: shape (B, S, D)

        attn_mask: shape (T, S): mask to indicate which entries of attention matrix should be disabled (1 is disabled)
        key_pad_mask: shape (B, S): mask to indicate where is padding --> disabled (1 is where <pad> is)
        Note:
            B is batch size
            T is target sequence size
            S is source sequence size
            D is d_model
            Boolean and float of attn_mask and key_pad_mask are supported
            if both attn_mask and key_pad_mask are provided, they should have the same type
        """
        Q = self.Wq(query) #(B, T, D)
        K = self.Wk(key) #(B, S, D)
        V = self.Wv(value)  #(B, S, D)

        B, T, D = Q.shape
        
        B, S, D = K.shape 

        dh = D // self.nhead
        # break Q K V into h parts for h heads
        Q_h = Q.reshape(B, T, self.nhead, dh)       # (B, T, h, dh)
        K_h = K.reshape(B, S, self.nhead, dh)       # (B, S, h, dh)
        V_h = V.reshape(B, S, self.nhead, dh)       # (B, S, h, dh)

        attn_outputs = []
        attn_weights = []
        
        # for loop first 
        for i in range(self.nhead):
            Q_h_i = Q_h[:,:,i,:]                                 #(B, T, dh)
            K_h_i = K_h[:,:,i,:]                                 #(B, S, dh)
            V_h_i = V_h[:,:,i,:]                                 #(B, S, dh)

            attn_i = torch.bmm(Q_h_i, K_h_i.transpose(1,2)) / torch.sqrt(torch.tensor(dh)) #(B, T, S)

            # apply attn mask 
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn_i.masked_fill_(attn_mask, float("-inf"))
                else:
                    attn_i += attn_mask

            # apply key_pad_mask
            if key_pad_mask is not None:
                # broad cast to shape (B, T, S)
                key_pad_mask_bc = key_pad_mask.unsqueeze(1).expand(B, T, S) # (B, T, S)

                if key_pad_mask_bc.dtype == torch.bool:
                    attn_i.masked_fill_(key_pad_mask_bc, float("-inf"))
                else:
                    attn_i += key_pad_mask_bc 
                
            attn_i_weight = F.softmax(attn_i, dim=-1) # (B, T, S)

            attn_i_output = torch.bmm(attn_i_weight, V_h_i) # (B, T, dh) 

            attn_outputs.append(attn_i_output)
            attn_weights.append(attn_i_weight.unsqueeze(1))

        attn_outputs = torch.cat(attn_outputs, dim = -1) #(B, T, D)
        attn_weights = torch.cat(attn_weights, dim = 1) # (B, nhead, T, S)
        
        #out, attn = self.attn(Q_h, K_h, V_h, mask) # (B, h, T, d_k)

        out = self.Wo(attn_outputs) #(B, T, D)
        return out, attn_weights

class MultiHeadAttention(nn.Module):
    """
    For loop version of multihead attention

    Allow model to jointly attend to information from different representation subspaces.
    """
    def __init__(self, d_model, nhead, bias):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead 
        self.Wq = nn.Linear(d_model, d_model, bias=bias)
        self.Wk = nn.Linear(d_model, d_model, bias=bias)
        self.Wv = nn.Linear(d_model, d_model, bias=bias)
        self.Wo = nn.Linear(d_model, d_model, bias=bias)

#        self.attn = Attention()

    def forward(self, query, key, value, attn_mask=None, key_pad_mask=None):
        """
        query: shape (B, T, D)
        key: shape (B, S, D)
        value: shape (B, S, D)

        attn_mask: shape (T, S): mask to indicate which entries of attention matrix should be disabled (1 is disabled)
        key_pad_mask: shape (B, S): mask to indicate where is padding --> disabled (1 is where <pad> is)

        return:
            out: (B, T, D)
            attn_weight: (B, h, T, D)
        Note:
            B is batch size
            T is target sequence size
            S is source sequence size
            D is d_model
            Boolean and float of attn_mask and key_pad_mask are supported
            if both attn_mask and key_pad_mask are provided, they should have the same type
        """
        Q = self.Wq(query) #(B, T, D)
        K = self.Wk(key) #(B, S, D)
        V = self.Wv(value)  #(B, S, D)

        B, T, D = Q.shape
        
        B, S, D = K.shape 

        assert D % self.nhead == 0

        dh = D // self.nhead
        # break Q K V into h parts for h heads
        Q_h = Q.reshape(B, T, self.nhead, dh)       # (B, T, h, dh)
        K_h = K.reshape(B, S, self.nhead, dh)       # (B, S, h, dh)
        V_h = V.reshape(B, S, self.nhead, dh)       # (B, S, h, dh)

        # reshape to put batch and h to the left
        Q_h = Q_h.transpose(2,1)                    # (B, h, T, dh)
        K_h = K_h.transpose(2,1)                    # (B, h, S, dh)
        V_h = V_h.transpose(2,1)                    # (B, h, S, dh)

        # perform the attention and multiply with value
        attn = (Q_h @ K_h.transpose(-2,-1)) / torch.sqrt(torch.tensor(dh)) # (B, h, T, S)
        # apply attn mask 
        if attn_mask is not None:
            # broadcat to shape (B, h, T, S)
            attn_mask_bc = attn.unsqueeze(0).unsqueeze(0).expand(B, h, T, S)

            if attn_mask.dtype == torch.bool:
                attn.masked_fill_(attn_mask_bc, float("-inf"))
            else:
                attn_i += attn_mask_bc

        # apply key_pad_mask
        if key_pad_mask is not None:
            # broad cast to shape (B, h, T, S)
            key_pad_mask_bc = key_pad_mask.unsqueeze(1).unsqueeze(1).expand(B, h, T, S) # (B, T, S)

            if key_pad_mask_bc.dtype == torch.bool:
                attn_i.masked_fill_(key_pad_mask_bc, float("-inf"))
            else:
                attn_i += key_pad_mask_bc 
            
        attn_weights = F.softmax(attn, dim=-1) # (B, h, T, S)

        out = attn_weights @ V_h # (B, h, T, dh)
        
        out = out.transpose(1,2) # (B, T, h, dh)
        attn_outputs = out.reshape(B, T, dh * self.nhead) #(B, T, D)

        # attn_outputs = []
        # attn_weights = []
        
        # # for loop first 
        # for i in range(self.nhead):
        #     Q_h_i = Q_h[:,:,i,:]                                 #(B, T, dh)
        #     K_h_i = K_h[:,:,i,:]                                 #(B, S, dh)
        #     V_h_i = V_h[:,:,i,:]                                 #(B, S, dh)

        #     attn_i = torch.bmm(Q_h_i, K_h_i.transpose(1,2)) / torch.sqrt(torch.tensor(dh)) #(B, T, S)

        #     # apply attn mask 
        #     if attn_mask is not None:
        #         if attn_mask.dtype == torch.bool:
        #             attn_i.masked_fill_(attn_mask, float("-inf"))
        #         else:
        #             attn_i += attn_mask

        #     # apply key_pad_mask
        #     if key_pad_mask is not None:
        #         # broad cast to shape (B, T, S)
        #         key_pad_mask_bc = key_pad_mask.unsqueeze(1).expand(B, T, S) # (B, T, S)

        #         if key_pad_mask_bc.dtype == torch.bool:
        #             attn_i.masked_fill_(key_pad_mask_bc, float("-inf"))
        #         else:
        #             attn_i += key_pad_mask_bc 
                
        #     attn_i_weight = F.softmax(attn_i, dim=-1) # (B, T, S)

        #     attn_i_output = torch.bmm(attn_i_weight, V_h_i) # (B, T, dh) 

        #     attn_outputs.append(attn_i_output)
        #     attn_weights.append(attn_i_weight.unsqueeze(1))

        # attn_outputs = torch.cat(attn_outputs, dim = -1) #(B, T, D)
        # attn_weights = torch.cat(attn_weights, dim = 1) # (B, nhead, T, S)
        
        #out, attn = self.attn(Q_h, K_h, V_h, mask) # (B, h, T, d_k)

        out = self.Wo(attn_outputs) #(B, T, D)
        return out, attn_weights


class EncoderBlock(nn.Module):
    def __init__(self, d_model, nhead, eps, dim_feedforward, bias):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead

        self.mha = MultiHeadAttention(d_model, nhead)
        self.ln1 = LayerNorm(d_model, eps)
        self.ln2 = LayerNorm(d_model, eps)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, bias),
            nn.ReLU(),
            nn.Linear(dim_feedforward, d_model, bias)
        )

    def forward(self, src, mask=None):
        a, attn = self.mha(src, mask)
        x1 = self.ln1(src + a)

        f = self.ffn(x1)
        x2 = self.ln2(x1 + f)

        return x2, attn

# class DecoderBlock(nn.Module);
#     def __init__(self, d_model, nhead, eps, )

class MyGPT2(nn.Module):
    def __init__(self, d_model, h, eps, block_number):
        super().__init__()
        self.blocks = []
        for i in range(block_number):
            block = EncoderBlock(d_model, h, eps)
            blocks.append(block)
    
    def forward(self, X, mask=None):
        for block in self.blocks:
            X, attn = block(X, mask)
        
        return X