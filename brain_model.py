import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (Batch, Seq_Len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return x

class BrainTransformer(nn.Module):
    def __init__(self, input_dim=21, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1):
        super(BrainTransformer, self).__init__()
        
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, 
                                                   dim_feedforward=dim_feedforward, 
                                                   dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.decoder = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, src, src_key_padding_mask=None):
        # src: (Batch, Seq_Len, Input_Dim)
        # src_key_padding_mask: (Batch, Seq_Len) - True where padding is present
        
        x = self.embedding(src) # (Batch, Seq_Len, d_model)
        x = self.pos_encoder(x)
        
        # Transformer expects mask where True is padding to be IGNORED
        # We need to invert our mask if we pass it (usually mask is 1 for valid, 0 for pad)
        # But nn.TransformerEncoderLayer expects src_key_padding_mask as (Batch, Seq_Len)
        # where True indicates elements to ignore.
        
        output = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)
        output = self.decoder(output) # (Batch, Seq_Len, 1)
        return self.sigmoid(output)

if __name__ == "__main__":
    # Test the model
    model = BrainTransformer()
    dummy_input = torch.randn(4, 50, 21) # Batch=4, Seq=50, Feat=21
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")