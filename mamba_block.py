import torch.nn.functional as F
import torch
from torch import nn
from mamba_ssm import Mamba


# mamba_block.py
class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand):
        super(MambaBlock, self).__init__()
        self.d_model = d_model

        # Mamba layers
        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

        # Gating mechanisms
        self.input_gate = nn.Linear(d_model, d_model)
        self.output_gate = nn.Linear(d_model, d_model)

        # Normalization
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, seq_lens=None):
        """
        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]
            seq_lens: Optional sequence lengths for masking
        Returns:
            Output tensor of same shape as input
        """
        batch_size, seq_len, _ = x.shape

        # Input gating
        gate_input = torch.sigmoid(self.input_gate(x))
        gated_input = x * gate_input

        # Process through Mamba
        mamba_output = self.mamba(gated_input)

        # Output gating
        gate_output = torch.sigmoid(self.output_gate(mamba_output))
        output = mamba_output * gate_output

        # Residual connection and normalization
        output = self.norm(x + self.dropout(output))

        # Apply masking if sequence lengths are provided
        if seq_lens is not None:
            mask = torch.arange(seq_len, device=x.device).expand(batch_size, seq_len) >= seq_lens.unsqueeze(1)
            output = output.masked_fill(mask.unsqueeze(-1), 0.0)

        return output


