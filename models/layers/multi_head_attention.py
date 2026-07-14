"""Multi-head attention modules (loop and batched variants)."""
import torch
from torch import nn
import torch.nn.functional as F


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

        out = self.Wo(attn_outputs) #(B, T, D)
        return out, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Batched multihead attention.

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

    def forward(self, query, key, value, attn_mask=None, key_pad_mask=None):
        """
        query: shape (B, T, D)
        key: shape (B, S, D)
        value: shape (B, S, D)

        attn_mask: shape (T, S): additive mask, 0=keep -inf=blocked
        key_pad_mask: shape (B, S): additive mask, 0=keep -inf=blocked

        return:
            out: (B, T, D)
            attn_weight: (B, h, T, S)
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

        # apply attn mask — attn_mask broadcasts against (B, h, T, S)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn.masked_fill_(attn_mask, float("-inf"))
            else:
                attn = attn + attn_mask

        # apply key_pad_mask: (B, S) -> (B, 1, 1, S)
        if key_pad_mask is not None:
            key_pad_mask_bc = key_pad_mask.unsqueeze(1).unsqueeze(2)
            if key_pad_mask_bc.dtype == torch.bool:
                attn.masked_fill_(key_pad_mask_bc, float("-inf"))
            else:
                attn = attn + key_pad_mask_bc

        attn_weights = F.softmax(attn, dim=-1) # (B, h, T, S)

        out = attn_weights @ V_h # (B, h, T, dh)

        out = out.transpose(1,2) # (B, T, h, dh)
        attn_outputs = out.reshape(B, T, dh * self.nhead) #(B, T, D)

        out = self.Wo(attn_outputs) #(B, T, D)
        return out, attn_weights
